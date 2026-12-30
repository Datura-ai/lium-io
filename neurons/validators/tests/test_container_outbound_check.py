"""Every cycle, the rental probe's egress probe runs in a container on the node's docker networks; a node whose
containers reach none of the targets fails under NO_OUTBOUND_INTERNET once the next reading on the same network confirms
it."""

from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from core.docker_utils import ALPINE_HELPER_IMAGE
from services.task.checks import container_outbound as module
from services.task.checks.container_outbound import (
    ContainerOutboundCheck,
    outbound_command,
    read_networks,
    verdict_of,
)
from services.task.checks.outbound_internet import (
    EGRESS_PROBE_SCRIPT,
    EGRESS_PROBE_TARGETS,
    egress_probe_script,
    parse_egress_probe,
)
from services.task.availability import availability_errors
from services.task.messages import ContainerOutboundMessages as Msg
from services.task.messages import OutboundInternetMessages
from services.task.runner import SSHCommandResult
from tests.helpers import build_services, build_state, default_executor, make_context

EXECUTOR = default_executor()
pytestmark = pytest.mark.asyncio
NO_OUTBOUND_INTERNET = OutboundInternetMessages.NO_OUTBOUND_INTERNET.reason


def network(i: int, name: str, **codes: str) -> str:
    """What the shared egress probe prints for one network, after the check's network marker."""
    lines = [f"lium_net i={i} name={name}"]
    for ep in ("pypi", "hf", "cf"):
        code = codes.get(ep, "200")
        if code == "dns":
            lines.append(f"lium_egress ep={ep} dns=fail")
        else:
            lines += [f"lium_egress ep={ep} dns=ok", f"lium_egress ep={ep} tool=wget http={code}"]
    return "\n".join(lines) + "\n"


UP = network(0, "lium-rentals")
# what F-2121's pod saw: DNS and TCP 443 both timed out
DOWN = network(0, "lium-rentals", pypi="dns", hf="000", cf="000")
# one CDN down is the CDN's, not the node's
ONE_TARGET_DOWN = network(0, "lium-rentals", pypi="000")


def result(stdout: str = "", *, error_type: str | None = None) -> SSHCommandResult:
    now = datetime.now(UTC)
    return SSHCommandResult(
        command="",
        command_id="c",
        exit_code=0,
        stdout=stdout,
        stderr="",
        duration_ms=10,
        started_at=now,
        finished_at=now,
        success=error_type is None,
        error_type=error_type,
        error_message="timed out" if error_type else None,
    )


class FakeRunner:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.commands: list[str] = []

    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):
        self.commands.append(cmd)
        answer = self.answers.pop(0) if self.answers else UP
        return answer if isinstance(answer, SSHCommandResult) else result(answer)


@pytest.fixture(autouse=True)
def _no_unsaved_readings():
    module._UNSAVED.clear()
    yield
    module._UNSAVED.clear()


class FleetRedis:
    """Redis with the fleet window, preloaded with `bad` failing nodes out of `total` other providers' nodes."""

    def __init__(self, bad: int = 0, total: int = 30):
        self.store: dict[str, str] = {}
        # a renter's create running now (RentedMidCycleCheck's mark)
        self.pending: list[dict] = []
        # the other nodes keep reading every cycle: always inside the window, however far a test moves the clock
        self.fleet = [
            (float("inf"), json.dumps([f"5Other{i}", f"node-{i}", Clock.now, int(i < bad)])) for i in range(total)
        ]

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        self.store[key] = value
        return True

    async def get_pending_pods(self, miner_hotkey, executor_uuid):
        return self.pending

    async def record_endpoint_speed(self, endpoint, member, now, window_seconds):
        assert endpoint == module.FLEET_KEY
        self.fleet.append((now, member))

    async def endpoint_speeds_since(self, endpoint, since):
        return [m for t, m in self.fleet if t >= since]


class Clock:
    now = 1_790_000_000.0

    def time(self) -> float:
        return self.now


@contextmanager
def flags(*, reachable=True):
    clock = Clock()

    async def reaches(url):
        return reachable

    with (
        patch.object(module, "settings", SimpleNamespace(NO_OUTBOUND_INTERNET_CHECK_ENABLED=True)),
        patch.object(module, "time", clock),
        patch.object(module, "validator_reaches", reaches),
        patch.object(module, "task_seconds_left", lambda ctx: 10_000),
    ):
        yield clock


def rented(*pods: RentedPod) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            EXECUTOR.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=EXECUTOR.address,
                executor_ip_port=str(EXECUTOR.port),
                pods=list(pods),
            )
        }
    )


def make_ctx(runner, redis, rented_data=None):
    return make_context(
        state=build_state(rented_data=rented_data, sysbox_runtime=True),
        runner=runner,
        services=build_services(redis=redis),
    )


async def cycles(clock, ctx, n: int):
    results = []
    for _ in range(n):
        results.append(await ContainerOutboundCheck().run(ctx))
        clock.now += 900
    return results


def test_command_uses_the_helper_image_bounds_and_removes_each_probe():
    cmd = outbound_command(True, ["lium-rentals-pod_a", "lium-rentals-pod_b"])
    # the helper image the nodes already have: no extra pull, no pull time in the cycle budget
    assert f"--entrypoint /bin/sh {ALPINE_HELPER_IMAGE} -c " in cmd and "docker pull" not in cmd
    assert module.command_timeout_seconds(2) == 2 * (module.PROBE_TIMEOUT_SECONDS + 10) + 15
    for i in (0, 1):
        assert f"timeout -k 5 {module.PROBE_TIMEOUT_SECONDS} /usr/bin/docker run --rm --name lium-outbound-$$-{i} " in cmd
        # removed by name after the run, whatever its exit (`;`, never `&&`)
        assert f"; /usr/bin/docker rm -f lium-outbound-$$-{i} >/dev/null 2>&1" in cmd
    assert "--network \"$net\" --runtime=sysbox-runc " in cmd and "--runtime" not in outbound_command(False, ["x"])
    # a pod's own bridge, else the rentals bridge, else the default bridge; never `docker exec` into the customer's
    assert "net=bridge; for n in lium-rentals-pod_a lium-rentals; do " in cmd and "docker exec" not in cmd
    assert all(url in cmd for _, _, url in module.OUTBOUND_TARGETS)


def verdict(stdout: str, count: int) -> str:
    return verdict_of([reading["verdict"] for _, reading in read_networks(stdout, count)])


def test_parse_needs_every_target_to_fail_on_a_network():
    assert verdict(UP, 1) == "ok"
    assert verdict(DOWN, 1) == "no_egress"
    assert verdict(ONE_TARGET_DOWN, 1) == "ok"
    # any HTTP status is outbound working
    assert verdict(network(0, "n", pypi="403", hf="000", cf="000"), 1) == "ok"
    # a network with no output, or a probe that died before every target, is no reading
    assert verdict("", 1) == "unmeasured"
    assert verdict("\n".join(DOWN.splitlines()[:3]), 1) == "unmeasured"
    # one of two pod networks down fails the node
    two = UP + network(1, "lium-rentals-pod_b", pypi="dns", hf="dns", cf="dns")
    assert verdict(two, 2) == "no_egress"
    assert dict(read_networks(two, 2))["lium-rentals-pod_b"]["reason"] == "dns_failed"


def test_the_shared_script_runs_in_a_real_shell_and_names_each_target(tmp_path):
    # stand-ins: huggingface.co does not resolve, curl answers only pypi
    (tmp_path / "getent").write_text('#!/bin/sh\n[ "$2" != huggingface.co ]\n')
    (tmp_path / "curl").write_text(
        '#!/bin/sh\nfor a; do u=$a; done\ncase $u in *pypi*) printf 200;; *) printf 000; exit 28;; esac\n'
    )
    for f in ("getent", "curl"):
        (tmp_path / f).chmod(0o755)
    out = subprocess.run(
        ["/bin/sh", "-c", module._PROBE_SCRIPT],
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    ).stdout
    assert "lium_egress ep=hf dns=fail" in out and "lium_egress ep=pypi tool=curl http=200" in out
    assert "lium_egress ep=cf tool=curl http=000" in out
    assert parse_egress_probe(out, 3).verdict == "ok"
    assert verdict("lium_net i=0 name=n\n" + out.replace("http=200", "http=000"), 1) == "no_egress"


@pytest.mark.parametrize(
    ("existing", "probed"),
    [
        ("", "bridge"),  # idle node before its first rental: no lium-rentals yet, the default bridge is read
        ("lium-rentals", "lium-rentals"),
        ("lium-rentals lium-rentals-pod_a", "lium-rentals-pod_a"),
    ],
)
def test_the_probe_runs_on_a_network_docker_has(tmp_path, existing, probed):
    # stand-in docker: `network inspect` knows only `existing`; `run` prints the network it was given
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\ncase "$1 $2" in\n"network inspect") for n in ' + (existing or "_none_") + '; do '
        '[ "$n" = "$3" ] && exit 0; done; exit 1;;\nrun*) while [ "$1" != --network ]; do shift; done; '
        'echo "ran on $2";;\nesac\n'
    )
    docker.chmod(0o755)
    cmd = outbound_command(False, ["lium-rentals-pod_a"]).replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=30).stdout
    assert f"lium_net i=0 name={probed}\n" in out and f"ran on {probed}\n" in out


@pytest.mark.parametrize(
    ("create_ok", "template"),
    [(True, "present"), (False, "present"), (True, "made"), (True, "uncreatable")],
)
def test_an_idle_node_is_read_on_a_fresh_bridge_made_like_a_new_rentals(tmp_path, create_ok, template):
    # a broken lium-rentals template carries no rental, so an idle node is read on what its next rental gets: a new
    # bridge with the rental options and the template's MTU, removed after; one that cannot be made judges nothing.
    # With no template yet it is made first, as the rental path does, so the probe bridge takes a rental's subnet;
    # a template that still is not there judges nothing, as the probe bridge could take its subnet
    log = tmp_path / "log"
    state = tmp_path / "template"
    if template == "present":
        state.touch()
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$*" >> {log}\ncase "$1 $2" in\n'
        '"network ls") echo stale-probe-net;;\n'
        f'"network inspect") [ -e {state} ] || exit 1; echo 1450;;\n'
        f'"network create") case "$*" in *outbound-probe*) exit {0 if create_ok else 1};; '
        f'*) {"exit 1" if template == "uncreatable" else f"touch {state}"};; esac;;\n'
        'run*) while [ "$1" != --network ]; do shift; done; echo "ran on $2";;\nesac\n'
    )
    docker.chmod(0o755)
    cmd = outbound_command(False, ["lium-rentals"]).replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=30).stdout
    calls = log.read_text().splitlines()
    assert "network rm stale-probe-net" in calls  # a dropped session's leftover is removed first
    creates = [line for line in calls if line.startswith("network create")]
    made_template = [line for line in creates if line.endswith(" lium-rentals")]
    if template == "present":
        assert not made_template
    else:  # the template first, exactly as the rental path makes it
        assert made_template == [
            "network create --driver bridge -o com.docker.network.bridge.enable_icc=false "
            "--label io.lium.purpose=rental-isolation lium-rentals"
        ]
        assert creates.index(made_template[0]) == 0
    if template == "uncreatable":  # no probe bridge beside a missing template: nothing is judged
        assert creates == made_template
        assert "ran on bridge\n" in out and "lium_net i=0 name=bridge\n" in out
        return
    create = creates[-1]
    assert "-o com.docker.network.bridge.enable_icc=false" in create
    assert "-o com.docker.network.driver.mtu=1450" in create
    assert "--label io.lium.purpose=outbound-probe" in create
    pnet = create.split()[-1]
    assert pnet.startswith("lium-outbound-net-") and "ran on lium-rentals\n" not in out
    if create_ok:
        assert f"ran on {pnet}\n" in out and "lium_net i=0 name=lium-rentals\n" in out
        assert f"network rm {pnet}" in calls
    else:
        assert "ran on bridge\n" in out and "lium_net i=0 name=bridge\n" in out


def test_the_rental_probe_keeps_its_one_target_reading():
    # the shared script still probes only pypi for the rental probe, and its one-target readings are unchanged
    assert [name for name, _, _ in EGRESS_PROBE_TARGETS] == ["pypi"]
    assert EGRESS_PROBE_SCRIPT == egress_probe_script(EGRESS_PROBE_TARGETS)
    assert parse_egress_probe("lium_egress ep=pypi dns=fail").reason == "dns_failed"
    assert parse_egress_probe("lium_egress ep=pypi dns=ok\nlium_egress ep=pypi tool=curl http=000").verdict == "no_egress"
    assert parse_egress_probe("lium_egress ep=pypi tool=curl http=200").verdict == "ok"
    assert parse_egress_probe("lium_egress ep=pypi tool=none http=000").verdict == "unmeasured"


async def test_idle_outage_fails_the_cycle_only_when_the_next_reading_confirms_it():
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN), FleetRedis())
        first, second = await cycles(clock, ctx, 2)
    assert first.passed and first.event.reason_code == Msg.NO_OUTBOUND_ONCE.reason
    assert not second.passed and second.event.reason_code == NO_OUTBOUND_INTERNET
    assert second.fatal is True  # idle: the cycle fails, so no score and no new rental
    assert [e.reason_code for e in availability_errors([first.event, second.event])] == [NO_OUTBOUND_INTERNET]


async def test_a_renters_create_during_an_idle_probe_is_no_verdict_and_keeps_the_streak():
    # the node was idle at cycle start; a renter's create that started since then gets its own bridge, so the idle
    # reading says nothing about it: no fatal verdict, and the stored streak stays as it was
    from services.redis_service import PENDING_RENTER_CREATE

    redis = FleetRedis()
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN, DOWN), redis)
        (first,) = await cycles(clock, ctx, 1)
        redis.pending = [{"pod_id": "p-new", PENDING_RENTER_CREATE: True}]
        (during,) = await cycles(clock, ctx, 1)
        redis.pending = []
        (after,) = await cycles(clock, ctx, 1)
    assert first.event.reason_code == Msg.NO_OUTBOUND_ONCE.reason
    assert during.passed and during.fatal is not True
    assert during.event.reason_code == Msg.UNMEASURED.reason
    assert "p-new" in during.event.what_we_saw["no_verdict"]
    assert not after.passed and after.fatal is True  # the streak of one was kept, so the next reading confirms it


@pytest.mark.parametrize("status", ["PENDING", "REBOOT_PENDING", "STOPPED"])
async def test_a_rental_whose_pods_run_on_no_network_yet_is_never_probed_or_judged(status):
    # listed before this cycle's read but still being created (or stopped): no pod network exists to probe, and the
    # idle bridge is not the renter's, so no probe, no verdict and the stored streak kept
    redis = FleetRedis()
    with flags() as clock:
        runner = FakeRunner(DOWN, DOWN)
        (first,) = await cycles(clock, make_ctx(runner, redis), 1)
        pod = RentedPod(pod_id="p-pending", container_name="pod_p-pending", status=status)
        (during,) = await cycles(clock, make_ctx(runner, redis, rented_data=rented(pod)), 1)
        (after,) = await cycles(clock, make_ctx(runner, redis), 1)
    assert first.event.reason_code == Msg.NO_OUTBOUND_ONCE.reason
    assert during.passed and during.fatal is not True and "rented_throughput_passed" not in (during.updates or {})
    assert during.event.reason_code == Msg.UNMEASURED.reason
    assert "p-pending" in during.event.what_we_saw["no_verdict"]
    assert len(runner.commands) == 2  # the idle cycles only
    assert not after.passed and after.fatal is True  # the streak of one was kept


async def test_a_renters_create_that_starts_after_the_probe_is_still_no_verdict():
    # the recheck runs last: a create that starts while the validator reads its own control targets still counts
    redis = FleetRedis()

    async def reaches_while_a_create_starts(url):
        from services.redis_service import PENDING_RENTER_CREATE

        redis.pending = [{"pod_id": "p-late", PENDING_RENTER_CREATE: True}]
        return True

    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN), redis)
        (first,) = await cycles(clock, ctx, 1)
        redis.pending = []
        with patch.object(module, "validator_reaches", reaches_while_a_create_starts):
            (second,) = await cycles(clock, ctx, 1)
    assert first.event.reason_code == Msg.NO_OUTBOUND_ONCE.reason
    assert second.passed and second.event.reason_code == Msg.UNMEASURED.reason
    assert "p-late" in second.event.what_we_saw["no_verdict"]


async def test_recovery_passes_and_clears_the_streak():
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN, UP, DOWN), FleetRedis())
        results = await cycles(clock, ctx, 4)
    assert [r.passed for r in results] == [True, False, True, True]
    assert results[2].event.reason_code == Msg.OK.reason
    # the streak restarted: one failure after the recovery is not a verdict
    assert results[3].event.reason_code == Msg.NO_OUTBOUND_ONCE.reason


async def test_a_lasting_outage_fails_every_cycle():
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN, DOWN, DOWN), FleetRedis())
        results = await cycles(clock, ctx, 4)
    assert [r.passed for r in results] == [True, False, False, False]


async def test_rented_outage_zeroes_the_score_like_rented_throughput_and_never_stops_the_rental():
    pod = RentedPod(pod_id="p1", container_name="pod_p1", status="RUNNING")
    with flags() as clock:
        down_on_own = network(0, "lium-rentals-pod_p1", pypi="dns", hf="000", cf="000")
        runner = FakeRunner(down_on_own, down_on_own)
        ctx = make_ctx(runner, FleetRedis(), rented_data=rented(pod))
        _, second = await cycles(clock, ctx, 2)
    assert "for n in lium-rentals-pod_p1 lium-rentals;" in runner.commands[0]  # the pod's own network, in our container
    assert not second.passed and second.fatal is None and not ContainerOutboundCheck.fatal
    assert second.event.reason_code == NO_OUTBOUND_INTERNET
    assert second.updates["rented_throughput_passed"] is False
    assert second.updates["rented_outbound_failed"]
    # hidden from new rentals too, while the running rental is kept
    errors = availability_errors([second.event])
    assert [(e.reason_code, e.reach_target) for e in errors] == [(NO_OUTBOUND_INTERNET, "internet")]


_A_DOWN = network(0, "lium-rentals-pod_a", pypi="dns", hf="000", cf="000") + network(1, "lium-rentals-pod_b")
_B_DOWN = network(0, "lium-rentals-pod_a") + network(1, "lium-rentals-pod_b", pypi="dns", hf="000", cf="000")
_A_UNREAD_B_DOWN = "lium_net i=0 name=lium-rentals-pod_a\n" + network(
    1, "lium-rentals-pod_b", pypi="dns", hf="000", cf="000"
)
_A_UP_B_UNREAD = network(0, "lium-rentals-pod_a") + "lium_net i=1 name=lium-rentals-pod_b\n"
_OK, _ONCE, _FAIL = Msg.OK.reason, Msg.NO_OUTBOUND_ONCE.reason, NO_OUTBOUND_INTERNET


@pytest.mark.parametrize(
    "answers, expected",
    [
        # each network failed once, then pod b's twice in a row: only then is it a verdict
        ([_A_DOWN, _B_DOWN, _B_DOWN], [_ONCE, _ONCE, _FAIL]),
        # pod b's readings never keep pod a's old single failure alive past the gap
        ([_A_DOWN, *[_A_UNREAD_B_DOWN] * 5, _A_DOWN], [_ONCE, _ONCE, _FAIL, _FAIL, _FAIL, _FAIL, _ONCE]),
        # pod a's own pass counts even when pod b gave no reading that cycle
        ([_A_DOWN, _A_UP_B_UNREAD, _A_DOWN], [_ONCE, Msg.UNMEASURED.reason, _ONCE]),
    ],
)
async def test_two_pods_each_failing_once_are_not_two_failures_in_a_row(answers, expected):
    pods = [RentedPod(pod_id=p, container_name=f"pod_{p}", status="RUNNING") for p in ("a", "b")]
    with flags() as clock:
        ctx = make_ctx(FakeRunner(*answers), FleetRedis(), rented_data=rented(*pods))
        results = await cycles(clock, ctx, len(answers))
    assert [r.event.reason_code for r in results] == expected


_DOWN_ON = {name: network(0, name, pypi="dns", hf="000", cf="000") for name in ("lium-rentals", "bridge")}


@pytest.mark.parametrize(
    "pod_ids, ran_on",
    [
        ("a", "lium-rentals"),  # the pod's own bridge is gone: the probe ran on the rentals template
        ("a", "bridge"),
        ("", "bridge"),  # an idle node without lium-rentals: a new rental gets its own bridge, never this one
    ],
    ids=["rented-on-rentals-template", "rented-on-default-bridge", "idle-on-default-bridge"],
)
async def test_a_probe_on_another_network_than_asked_judges_nothing(pod_ids, ran_on):
    pods = [RentedPod(pod_id=p, container_name=f"pod_{p}", status="RUNNING") for p in pod_ids]
    with flags() as clock:
        ctx = make_ctx(FakeRunner(*[_DOWN_ON[ran_on]] * 3), FleetRedis(), rented_data=rented(*pods))
        results = await cycles(clock, ctx, 3)
    assert [r.event.reason_code for r in results] == [Msg.UNMEASURED.reason] * 3
    assert all(r.passed for r in results)


_C_DOWN = network(0, "lium-rentals-pod_a") + network(1, "lium-rentals-pod_c", pypi="dns", hf="000", cf="000")
_IDLE_DOWN = _DOWN_ON["lium-rentals"]
_A_ONLY_DOWN = network(0, "lium-rentals-pod_a", pypi="dns", hf="000", cf="000")


@pytest.mark.parametrize(
    "steps, expected",
    [
        # pod a failed, passed while pod b's failure was not judged (the validator reached none of the targets
        # either), then failed: one failure in a row, not two
        ([(_A_DOWN, "ab", True), (_B_DOWN, "ab", False), (_A_DOWN, "ab", True)], [_ONCE, Msg.UNMEASURED.reason, _ONCE]),
        # pod c is gone; its stored count stays, but only pod a was read: the check answers, with no verdict
        ([(_C_DOWN, "ac", True), (_C_DOWN, "ac", True), (_A_ONLY_DOWN, "a", True)], [_ONCE, _FAIL, _ONCE]),
    ],
    ids=["pass-clears-own-network-when-another-is-not-judged", "stored-count-of-an-unread-network-is-no-verdict"],
)
async def test_each_network_is_judged_on_its_own_reading_this_cycle(steps, expected):
    redis, reachable = FleetRedis(), [reaches for _, _, reaches in steps]

    async def reaches(url):
        return reachable[0]

    results = []
    with flags() as clock, patch.object(module, "validator_reaches", reaches):
        for answer, pod_ids, _ in steps:
            pods = [RentedPod(pod_id=p, container_name=f"pod_{p}", status="RUNNING") for p in pod_ids]
            results += await cycles(clock, make_ctx(FakeRunner(answer), redis, rented_data=rented(*pods)), 1)
            reachable.pop(0)
    assert [r.event.reason_code for r in results] == expected
    assert results[-1].passed


@pytest.mark.parametrize(
    "steps, expected",
    [
        ([(_IDLE_DOWN, ""), (_A_ONLY_DOWN, "a")], [_ONCE, _FAIL]),
        ([(_IDLE_DOWN, ""), (network(0, "lium-rentals-pod_a"), "a"), (_A_ONLY_DOWN, "a")], [_ONCE, _OK, _ONCE]),
        ([(_IDLE_DOWN, ""), (_A_DOWN, "ab")], [_ONCE, _ONCE]),
    ],
    ids=["second-in-a-row", "a-pass-in-between", "another-pod-passes"],
)
async def test_a_pods_network_goes_on_from_the_idle_bridges_count(steps, expected):
    redis, results = FleetRedis(), []
    with flags() as clock:
        for answer, pod_ids in steps:
            pods = [RentedPod(pod_id=p, container_name=f"pod_{p}", status="RUNNING") for p in pod_ids]
            data = {"rented_data": rented(*pods)} if pods else {}
            results += await cycles(clock, make_ctx(FakeRunner(answer), redis, **data), 1)
    assert [r.event.reason_code for r in results] == expected


async def test_a_pod_does_not_inherit_a_confirmed_idle_outage_past_the_gap():
    redis = FleetRedis()
    pod = RentedPod(pod_id="a", container_name="pod_a", status="RUNNING")
    with flags() as clock:
        idle = make_ctx(FakeRunner(DOWN, DOWN, ""), redis)
        await cycles(clock, idle, 1)
        last_failure = clock.now
        confirmed, _ = await cycles(clock, idle, 2)  # the empty cycle updates "at" but leaves "seen" alone
        clock.now = last_failure + module.STREAK_GAP_SECONDS + 1
        (first,) = await cycles(clock, make_ctx(FakeRunner(_A_ONLY_DOWN), redis, rented_data=rented(pod)), 1)
    assert confirmed.event.reason_code == _FAIL
    assert first.passed and first.event.reason_code == _ONCE


async def test_a_pods_pass_clears_the_idle_count_even_when_redis_refuses_the_write():
    redis = FleetRedis()
    pod = RentedPod(pod_id="a", container_name="pod_a", status="RUNNING")
    with flags() as clock, patch.dict(module._UNSAVED, clear=True):
        await cycles(clock, make_ctx(FakeRunner(DOWN), redis), 1)
        runner = FakeRunner(network(0, "lium-rentals-pod_a"), _A_ONLY_DOWN, _A_ONLY_DOWN)
        ctx = make_ctx(runner, redis, rented_data=rented(pod))
        with patch.object(redis, "set", side_effect=ConnectionError("READONLY")):
            (passed,) = await cycles(clock, ctx, 1)
        first, second = await cycles(clock, ctx, 2)
        assert not module._UNSAVED
    assert [r.event.reason_code for r in (passed, first, second)] == [_OK, _ONCE, _FAIL]


@pytest.mark.parametrize(
    "dropped",
    [
        "lium_net i=0 name=lium-rentals\n",  # the session closed before the probe printed
        result(error_type="ssh_channel_closed"),
    ],
)
async def test_a_cycle_with_no_probe_output_judges_nothing_even_inside_a_streak(dropped):
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN, dropped, DOWN), FleetRedis())
        results = await cycles(clock, ctx, 4)
    # the dropped cycle is no reading: no verdict from the stored streak, and the streak survives it
    assert results[2].event.reason_code == Msg.UNMEASURED.reason
    assert [r.passed for r in results] == [True, False, True, False]


async def test_a_fleet_wide_failure_penalises_nobody_and_alerts(caplog):
    with flags() as clock, caplog.at_level("ERROR"):
        ctx = make_ctx(FakeRunner(DOWN, DOWN, DOWN), FleetRedis(bad=20, total=30))
        results = await cycles(clock, ctx, 3)
    assert all(r.passed and r.event.reason_code == Msg.UNMEASURED.reason for r in results)
    assert any("CONTAINER_OUTBOUND_FLEET_WIDE" in r.getMessage() for r in caplog.records)


async def test_targets_the_validator_cannot_reach_either_are_no_verdict():
    with flags(reachable=False) as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN), FleetRedis())
        results = await cycles(clock, ctx, 2)
    assert all(r.passed and r.event.reason_code == Msg.UNMEASURED.reason for r in results)


@pytest.mark.parametrize(
    "unstarted",
    [
        "lium_net i=0 name=lium-rentals\n",  # docker busy: the container never printed
        result(error_type="timeout"),  # the whole command timed out
    ],
)
async def test_a_probe_that_cannot_start_is_no_reading_never_a_fail(unstarted):
    with flags() as clock:
        # a failure, then a probe that cannot start, then a failure: still only one reading in a row each time
        ctx = make_ctx(FakeRunner(DOWN, unstarted, unstarted), FleetRedis())
        results = await cycles(clock, ctx, 3)
    assert [r.event.reason_code for r in results] == [
        Msg.NO_OUTBOUND_ONCE.reason,
        Msg.UNMEASURED.reason,
        Msg.UNMEASURED.reason,
    ]
    assert all(r.passed for r in results)


async def test_a_lone_old_failure_starts_no_streak():
    with flags() as clock:
        ctx = make_ctx(FakeRunner(DOWN, DOWN), FleetRedis())
        first = await ContainerOutboundCheck().run(ctx)
        clock.now += module.STREAK_GAP_SECONDS + 1
        second = await ContainerOutboundCheck().run(ctx)
    assert first.passed and second.passed and second.event.reason_code == Msg.NO_OUTBOUND_ONCE.reason


async def test_off_switch_runs_nothing():
    runner = FakeRunner()
    with patch.object(module, "settings", SimpleNamespace(NO_OUTBOUND_INTERNET_CHECK_ENABLED=False)):
        res = await ContainerOutboundCheck().run(make_ctx(runner, FleetRedis()))
    assert res.passed and res.event.reason_code == Msg.SKIPPED.reason and not runner.commands


async def test_unreadable_after_outage_keeps_only_the_listing_hold_until_own_pass():
    from services.task.availability import run_availability_errors

    pods = [RentedPod(pod_id=p, container_name=f"pod_{p}", status="RUNNING") for p in ("a", "b")]
    unread = "lium_net i=0 name=lium-rentals-pod_a\n" + network(1, "lium-rentals-pod_b")
    with flags() as clock:
        ctx = make_ctx(FakeRunner(_A_DOWN, _A_DOWN, unread, _A_UP_B_UNREAD), FleetRedis(), rented_data=rented(*pods))
        _, down, unknown, recovered = await cycles(clock, ctx, 4)
    assert not down.passed and down.updates["rented_outbound_failed"]
    assert unknown.passed and not unknown.fatal and not unknown.updates
    held = run_availability_errors(True, [*unknown.extra_events, unknown.event])
    assert [error["reason_code"] for error in held] == [NO_OUTBOUND_INTERNET]
    assert run_availability_errors(True, [*recovered.extra_events, recovered.event]) == []


async def test_a_stopped_pod_keeps_its_confirmed_hold_until_its_own_network_passes():
    from services.task.availability import run_availability_errors

    def pod(status):
        return rented(RentedPod(pod_id="p1", container_name="pod_p1", status=status))

    down = network(0, "lium-rentals-pod_p1", pypi="dns", hf="000", cf="000")
    unread = "lium_net i=0 name=lium-rentals-pod_p1\n"
    redis = FleetRedis()
    with flags() as clock:
        runner = FakeRunner(down, down, unread, network(0, "lium-rentals-pod_p1"))
        await cycles(clock, make_ctx(runner, redis, rented_data=pod("RUNNING")), 2)  # the outage is confirmed
        stopped = await cycles(clock, make_ctx(runner, redis, rented_data=pod("STOPPED")), 2)
        unknown, passed = await cycles(clock, make_ctx(runner, redis, rented_data=pod("RUNNING")), 2)
    for result in (*stopped, unknown):
        held = run_availability_errors(True, [*result.extra_events, result.event])
        assert [error["reason_code"] for error in held] == [NO_OUTBOUND_INTERNET]
    assert run_availability_errors(True, [*passed.extra_events, passed.event]) == []
    assert len(runner.commands) == 4  # the stopped cycles probe nothing


# None: a backend that predates the status field; DELETING: the renter can still cancel, so its rental is open
@pytest.mark.parametrize("status", ["STOPPED", "RUNNING", "BROKEN", "DELETING", None])
async def test_an_open_rental_missing_from_the_rented_list_keeps_its_hold_beside_the_idle_reading(status):
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.availability import run_availability_errors

    # the rented list leaves these pods out (RUNNING: started again after the list was read), so the node looks idle;
    # only the stored outage and the backend's record of the pod's rental know about it
    pod_id = "9b49c020-6d25-43bf-8b08-c8d23ec74b4a"
    own = f"lium-rentals-pod_{pod_id}"
    redis, runner = FleetRedis(), FakeRunner(DOWN)
    with flags() as clock:
        ctx = make_ctx(runner, redis)
        key = f"container_outbound:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        before = {own: 2, "lium-rentals": 1}
        stored = {"at": clock.now, "networks": before, "seen": dict.fromkeys(before, clock.now)}
        redis.store[key] = json.dumps(stored)
        ctx.services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
            active=status != "DELETING", status=status, executor_id=str(ctx.executor.uuid)
        )
        result = await ContainerOutboundCheck().run(ctx)
    errors = run_availability_errors(False, [*result.extra_events, result.event])
    assert not result.passed and result.fatal and len(runner.commands) == 1
    assert [error["reason_code"] for error in errors] == [NO_OUTBOUND_INTERNET]
    assert json.loads(redis.store[key])["networks"] == {own: 2, "lium-rentals": 2}


_STOPPED_ID = "9b49c020-6d25-43bf-8b08-c8d23ec74b4a"
_STOPPED_NET = f"lium-rentals-pod_{_STOPPED_ID}"


async def run_with_a_stored_outage(redis, runner, *, lookup, pods=(), spare=10_000.0, down=(_STOPPED_NET,)):
    """One cycle on a node whose stopped pod, missing from the rented list, has a confirmed outage stored.
    Returns the result and the availability errors the run sends."""
    import asyncio

    from services.task.availability import run_availability_errors

    budget = module.command_timeout_seconds(max(1, len(pods))) + module._RESERVE_SECONDS + spare
    with flags() as clock, patch.object(module, "task_seconds_left", lambda ctx: budget):
        ctx = make_ctx(runner, redis, rented(*pods) if pods else None)
        key = f"container_outbound:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        stored = {"at": clock.now, "networks": dict.fromkeys(down, 2), "seen": dict.fromkeys(down, clock.now)}
        redis.store.setdefault(key, json.dumps(stored))
        ctx.services.backend.get_pod_rental_active.side_effect = lookup
        result = await asyncio.wait_for(ContainerOutboundCheck().run(ctx), timeout=5)
    errors = run_availability_errors(True, [*result.extra_events, result.event])
    return result, [error["reason_code"] for error in errors], json.loads(redis.store[key])["networks"]


async def _slow_lookup(pod_id):
    import asyncio

    await asyncio.sleep(30)


async def _failed_lookup(pod_id):
    raise ConnectionError("backend down")


async def _unanswered_lookup(pod_id):  # what the client returns for any failed request
    return None


async def _stopped_lookup(pod_id):
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse

    return PodRentalActiveResponse(active=True, status="STOPPED")


async def _closed_lookup(pod_id):
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse

    return PodRentalActiveResponse(active=False, rental_closed_at=datetime.now(UTC))


@pytest.mark.parametrize(
    "lookup, spare",
    [(_slow_lookup, 0.2), (_failed_lookup, 0.2), (_unanswered_lookup, 0.2), (_stopped_lookup, -1.0)],
    ids=["slow", "error", "no-answer", "no-time-to-ask"],
)
async def test_a_rental_lookup_without_an_answer_keeps_the_stored_hold(lookup, spare):
    runner = FakeRunner(UP)
    result, errors, networks = await run_with_a_stored_outage(FleetRedis(), runner, lookup=lookup, spare=spare)
    # a pass on the idle bridge says nothing about the pod's own network
    assert result.passed and not result.fatal and len(runner.commands) == (spare > 0)
    assert errors == [NO_OUTBOUND_INTERNET] and networks == {_STOPPED_NET: 2}


async def test_a_hold_carried_without_a_probe_is_saved_again():
    saved = []

    class Redis(FleetRedis):
        async def set(self, key, value, ex=None):
            saved.append((json.loads(value)["networks"], ex))
            return await super().set(key, value, ex)

    pod = RentedPod(pod_id=_STOPPED_ID, container_name=f"pod_{_STOPPED_ID}", status="REBOOT_FAILED")
    runner = FakeRunner(UP)
    _, errors, _ = await run_with_a_stored_outage(Redis(), runner, lookup=_stopped_lookup, pods=(pod,))
    assert errors == [NO_OUTBOUND_INTERNET] and runner.commands == []
    assert saved == [({_STOPPED_NET: 2}, module._REDIS_TTL_SECONDS)]


@pytest.mark.parametrize("lookup", [_stopped_lookup, _unanswered_lookup])
async def test_a_stopped_pods_hold_outlives_a_pass_of_the_pod_running_beside_it(lookup):
    runner = FakeRunner(network(0, "lium-rentals-pod_b"))
    running = RentedPod(pod_id="b", container_name="pod_b", status="RUNNING")
    result, errors, networks = await run_with_a_stored_outage(FleetRedis(), runner, lookup=lookup, pods=(running,))
    # pod b is still read, and its score is not touched
    assert result.passed and not result.updates and len(runner.commands) == 1
    assert errors == [NO_OUTBOUND_INTERNET] and networks == {_STOPPED_NET: 2}


async def _deleted_lookup(pod_id):  # neither a pod nor a rental record is left
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse

    return PodRentalActiveResponse(active=False)


async def _moved_lookup(pod_id):
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse

    return PodRentalActiveResponse(active=True, status="STOPPED", executor_id="another-node")


_REBOOTING = RentedPod(pod_id="b", container_name="pod_b", status="REBOOT_PENDING")


# fleet-wide and unprobed cycles judge nobody and save no reading, and the count must go all the same
@pytest.mark.parametrize(
    "bad, idle, pods, probes",
    [(0, UP, (), 2), (30, DOWN, (), 2), (0, UP, (_REBOOTING,), 0)],
    ids=["passing", "fleet-wide", "unprobed"],
)
@pytest.mark.parametrize("lookup", [_closed_lookup, _deleted_lookup, _moved_lookup])
async def test_a_rental_no_longer_on_the_node_loses_its_outage_for_good(lookup, bad, idle, pods, probes):
    redis, runner = FleetRedis(bad=bad), FakeRunner(idle, UP)
    _, errors, networks = await run_with_a_stored_outage(redis, runner, lookup=lookup, pods=pods)
    assert errors == [] and networks == {}
    # with the count gone, a cycle whose lookup would give no answer has nothing to hold
    _, errors, _ = await run_with_a_stored_outage(redis, runner, lookup=_unanswered_lookup, pods=pods)
    assert errors == [] and len(runner.commands) == probes


async def test_an_ended_rentals_count_stays_gone_when_the_cycle_is_cancelled_during_the_probe():
    import asyncio

    class CancelledRunner(FakeRunner):
        async def run(self, cmd, **kwargs):
            raise asyncio.CancelledError

    redis = FleetRedis()
    with pytest.raises(asyncio.CancelledError):
        await run_with_a_stored_outage(redis, CancelledRunner(), lookup=_closed_lookup)
    module._UNSAVED.clear()  # the validator restarted
    result, errors, networks = await run_with_a_stored_outage(redis, FakeRunner(UP), lookup=_unanswered_lookup)
    assert result.event.reason_code == _OK and errors == [] and networks == {}


async def test_a_slow_lookup_never_discards_another_rentals_answer():
    other_id = "5d1f3c1e-0f0b-4c55-9f7a-2f6f0f6f7a11"
    other = f"lium-rentals-pod_{other_id}"
    redis, runner = FleetRedis(), FakeRunner(UP)

    async def first(pod_id):
        return await (_closed_lookup if pod_id == _STOPPED_ID else _slow_lookup)(pod_id)

    async def then(pod_id):
        return await (_closed_lookup if pod_id == other_id else _unanswered_lookup)(pod_id)

    nets = (_STOPPED_NET, other)
    result, errors, networks = await run_with_a_stored_outage(redis, runner, lookup=first, spare=0.2, down=nets)
    assert errors == [NO_OUTBOUND_INTERNET] and networks == {other: 2}
    assert result.extra_events[0].what_we_saw["held_networks"] == [other]
    _, errors, networks = await run_with_a_stored_outage(redis, runner, lookup=then, spare=0.2, down=nets)
    assert errors == [] and networks == {}


async def test_a_pass_whose_save_failed_still_ends_the_failure_streak():
    class Redis(FleetRedis):
        down = False

        async def set(self, key, value, ex=None):
            if self.down:
                raise ConnectionError("redis down")
            return await super().set(key, value, ex)

    redis = Redis()
    with flags():
        async def cycle(reading):
            return await ContainerOutboundCheck().run(make_ctx(FakeRunner(reading), redis))

        await cycle(DOWN)
        assert not (await cycle(DOWN)).passed
        redis.down = True
        assert (await cycle(UP)).passed
        redis.down = False
        assert (await cycle(DOWN)).passed  # the first failure after the pass, never the third in a row
        assert module._UNSAVED == {}
        assert not (await cycle(DOWN)).passed


async def test_a_slow_redis_takes_no_time_from_the_probe_of_a_count_held_in_memory():
    left = [module.command_timeout_seconds(1) + module._RESERVE_SECONDS + 3.0]

    class SlowRedis(FleetRedis):
        async def get(self, key):
            left[0] -= 5
            raise TimeoutError

        async def set(self, key, value, ex=None):
            left[0] -= 5
            raise TimeoutError

    runner = FakeRunner(UP)
    with flags() as clock, patch.object(module, "task_seconds_left", lambda ctx: left[0]):
        ctx = make_ctx(runner, SlowRedis())
        key = f"container_outbound:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        module._UNSAVED[key] = {"at": clock.now, "networks": {"lium-rentals": 2}, "seen": {"lium-rentals": clock.now}}
        result = await ContainerOutboundCheck().run(ctx)
        assert module._UNSAVED[key]["networks"] == {}
    assert result.event.reason_code == _OK and not result.extra_events and len(runner.commands) == 1


async def test_a_stalled_save_of_a_dropped_count_never_runs_past_the_task_budget():
    import asyncio

    class StalledRedis(FleetRedis):
        async def set(self, key, value, ex=None):
            await asyncio.sleep(30)

    left = [10_000.0]

    async def closed_after_a_long_wait(pod_id):
        left[0] = module._RESERVE_SECONDS / 2 + 0.2
        return await _closed_lookup(pod_id)

    redis, runner = StalledRedis(), FakeRunner(UP)
    with flags() as clock, patch.object(module, "task_seconds_left", lambda ctx: left[0]):
        ctx = make_ctx(runner, redis)
        stored = {"at": clock.now, "networks": {_STOPPED_NET: 2}, "seen": {_STOPPED_NET: clock.now}}
        redis.store[f"container_outbound:{ctx.miner_hotkey}:{ctx.executor.uuid}"] = json.dumps(stored)
        ctx.services.backend.get_pod_rental_active.side_effect = closed_after_a_long_wait
        result = await asyncio.wait_for(ContainerOutboundCheck().run(ctx), timeout=5)
    assert result.passed and runner.commands == []  # too little time is left to probe


@pytest.mark.parametrize("unread", ["slow", "error"])
@pytest.mark.parametrize("stopped_in_list", [True, False])
async def test_a_state_read_that_gives_nothing_keeps_the_stored_hold(unread, stopped_in_list):
    import asyncio

    from services.task.availability import run_availability_errors

    pod_id = "9b49c020-6d25-43bf-8b08-c8d23ec74b4a"
    own = f"lium-rentals-pod_{pod_id}"

    class UnreadRedis(FleetRedis):
        async def get(self, key):
            if unread == "slow":
                await asyncio.sleep(30)
            raise ConnectionError("redis down")

    redis, runner = UnreadRedis(), FakeRunner(UP)
    pod = RentedPod(pod_id=pod_id, container_name=f"pod_{pod_id}", status="STOPPED")
    with flags() as clock, patch.object(module, "task_seconds_left", lambda ctx: module._RESERVE_SECONDS + 0.2):
        ctx = make_ctx(runner, redis, rented(pod) if stopped_in_list else None)
        key = f"container_outbound:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        stored = json.dumps({"at": clock.now, "networks": {own: 2}, "seen": {own: clock.now}})
        redis.store[key] = stored
        result = await asyncio.wait_for(ContainerOutboundCheck().run(ctx), timeout=5)
    # no state known: nothing probed or written, and the run sends no list, so the backend keeps the stored hold
    assert result.passed and not result.fatal and runner.commands == []
    assert redis.store[key] == stored
    assert run_availability_errors(True, [*result.extra_events, result.event]) is None
    ctx.services.backend.get_pod_rental_active.assert_not_called()
