"""REGISTRY_PULL_FAILED: an idle node whose Docker daemon cannot pull a Docker Hub image through its own registry path.

ticket-0361 root cause (reported 23 Sep 18:46Z): a node failed 16 rents in 24 h, every one of
them a template image the node did not have cached. Its dockerd pulls through the registry mirror
docker.m.daocloud.io, whose DNS lookup times out; cached templates started fine. No check pulled anything, so the
node passed every one.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from tests.helpers import FakeRedis, build_services
from services.task import check_runner
from services.task.check_runner import CheckRunner
from services.task.check_schedule import SnapshotStore
from services.task.checks import registry_pull as module
from services.task.failure_streak import FailureStreak
from services.task.messages import CheckScheduleMessages
from services.task.runner import SSHCommandResult

# Docker 29.1.3 (containerd image store) with that mirror configured and its DNS answers dropped: the 2.4 KB
# pull took 51 s on one run and over 60 s on another, and the 30 s bound ended it on both runs after; with the resolver refusing, the pull failed at once
# Docker 29.8.1, 23 Sep 2026, a REJECT rule in OUTPUT for every address of registry-1.docker.io (or the daemon's
# proxy), the committed hello-world digest pulled; the text is the daemon's own, verbatim


def test_defaults_bounded():
    """Regression: the check is on with no enforcement switch and a clean pull stands for 6 h."""
    fields = type(module.settings).model_fields
    assert fields["REGISTRY_PULL_CHECK_ENABLED"].default is True
    assert "REGISTRY_PULL_ENFORCEMENT_ENABLED" not in fields
    assert module.RegistryPullCheck.schedule.interval == timedelta(hours=6)
    assert not [name for name in fields if name.startswith("REGISTRY_PULL_FLEET")]


# ------------------------------------------------------------------ the script under sh, docker stubbed


def test_ghcr_pull_gets_45_seconds_and_docker_hub_30():
    """A node that serves renters needed 28.7 s for the 2.6 MB ghcr.io image."""
    for image, seconds in ((module.REGISTRY_PULL_IMAGE, 30), (module.GHCR_PULL_IMAGE, 45)):
        script = module.registry_pull_script(image)
        assert f"bounded {seconds} $d pull" in script
        bounds = [int(bound) for bound in re.findall(r"bounded (\d+) \$d", script)]
        assert sum(bound + 5 for bound in bounds) < module.REGISTRY_PULL_COMMAND_TIMEOUT_SECONDS


# ------------------------------------------------------------------ the check


# ------------------------------------------------------------------ the Docker Hub control


# ------------------------------------------------------------------ fleets over many cycles




@pytest.mark.asyncio
async def test_a_node_copying_the_uuid_keeps_its_own_pull_state(context_factory):
    redis = FakeRedis()
    owner = context_factory(services=build_services(redis=redis))
    copycat = context_factory(services=build_services(redis=redis), miner_hotkey="copycat-hotkey")
    check = module.RegistryPullCheck()

    streaks = check.failure_streaks[module.REGISTRY_PULL_IMAGE]

    await streaks.write(copycat, FailureStreak(first_failed_at=1.0))

    assert owner.executor.uuid == copycat.executor.uuid
    assert await streaks.read(owner) == FailureStreak()


# the classic store's wording of a Docker Hub connection the node's path resets mid-request (documentation addresses)
RESET_TEXT = (
    'Error response from daemon: Head "https://registry-1.docker.io/v2/library/hello-world/manifests/latest": '
    "read tcp [2001:db8::5]:51234->[2001:db8::10]:443: read: connection reset by peer"
)
RESET_PULL = (
    "lium_pull driver=overlay2 mirrors=[]\nlium_pull cached=no cache=removed\nlium_pull exit=1 seconds=1\n"
    f"{RESET_TEXT}\n"
)


def _ssh_result(stdout: str) -> SSHCommandResult:
    now = datetime.now(UTC)
    return SSHCommandResult(
        command="", command_id="c", exit_code=0, stdout=stdout, stderr="", duration_ms=10,
        started_at=now, finished_at=now, success=True,
    )


class _Runner:
    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):
        return _ssh_result(RESET_PULL)


@pytest.mark.parametrize(
    "text",
    [
        RESET_TEXT,
        "dial tcp 192.0.2.10:443: connect: connection reset by peer",
        "proxyconnect tcp: write tcp 192.0.2.5:40000->192.0.2.10:3128: write: connection reset by peer",
    ],
)
def test_a_connection_reset_on_the_way_to_docker_hub_is_unreachable_and_fails(text):
    """Regression: a node whose path to Docker Hub reset every pull read `other`, no verdict, and kept failing rents."""
    assert module.classify_pull_error(1, text) == "unreachable"
    assert "unreachable" in module.FAILING_OUTCOMES


# dockerd's own text when the host's DNS or proxy answers ghcr.io with another site's certificate (example names)
TLS_TEXT = (
    'Error response from daemon: Get "https://ghcr.io/v2/": tls: failed to verify certificate: '
    "x509: certificate is valid for *.example.net, example.net, not ghcr.io"
)


def _pull_output(text: str = "") -> str:
    exit_code = 1 if text else 0
    return (
        "lium_pull driver=overlayfs mirrors=[]\nlium_pull cached=no cache=removed\n"
        f"lium_pull exit={exit_code} seconds=1\n{text}\n"
    )


class _PerImageRunner:
    """Answers each image's pull with its own output; records which images were pulled."""

    def __init__(self, outputs: dict[str, str]):
        self.outputs = outputs
        self.pulled: list[str] = []

    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):
        image = next(image for image in self.outputs if image in cmd)
        self.pulled.append(image)
        return _ssh_result(self.outputs[image])


def test_a_certificate_for_another_host_is_a_tls_error_that_fails():
    """Regression: an intercepted registry read `other`, no verdict, and the node kept failing renters' logins and pulls."""
    assert module.classify_pull_error(1, TLS_TEXT) == "tls_error"
    assert module.classify_pull_error(1, "x509: certificate signed by unknown authority") == "tls_error"
    assert "tls_error" in module.FAILING_OUTCOMES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ghcr_output", "registry_up", "expect_fail"),
    [
        (_pull_output(TLS_TEXT), True, True),  # intercepted ghcr.io: fails on the second reading
        (_pull_output("received unexpected HTTP status: 503 Service Unavailable"), True, False),  # the registry's 5xx
        (_pull_output(TLS_TEXT), False, False),  # the validator cannot reach ghcr.io either: no verdict
        (_pull_output(), True, False),  # both registries pull
    ],
    ids=["intercepted", "registry-5xx", "registry-down", "ok"],
)
async def test_the_node_must_pull_from_ghcr_too(context_factory, ghcr_output, registry_up, expect_fail):
    clock = SimpleNamespace(now=1_790_000_000.0)
    clock.time = lambda: clock.now
    probed: list[str] = []

    async def registry(url=module.DOCKER_HUB_CONTROL_URL):
        probed.append(url)
        return module.DockerHubAnswer(registry_up, "manifest HTTP 200" if registry_up else "ClientConnectorError")

    runner = _PerImageRunner({module.REGISTRY_PULL_IMAGE: _pull_output(), module.GHCR_PULL_IMAGE: ghcr_output})
    ctx = context_factory(runner=runner, services=build_services(redis=FakeRedis()))
    check = module.RegistryPullCheck()
    with (
        patch.object(module, "time", clock),
        patch.object(module, "probe_docker_hub", registry),
        patch.object(module, "_HUB_CONTROL_LOCK", asyncio.Lock()),
        patch.object(module, "_is_rented", lambda ctx: False),
    ):
        first = await check.run(ctx)
        clock.now += 7 * 3600
        second = await check.run(ctx)

    assert runner.pulled.count(module.GHCR_PULL_IMAGE) == 2
    assert first.passed
    assert second.passed is (not expect_fail)
    if expect_fail:
        assert second.event.what_we_saw["pull"]["image"] == module.GHCR_PULL_IMAGE
        assert second.event.what_we_saw["pull"]["outcome"] == "tls_error"
        assert probed and set(probed) == {module.GHCR_CONTROL_URL}


def test_a_reset_on_the_daemon_socket_says_nothing_about_the_registry():
    assert module.classify_pull_error(1, "read unix @->/var/run/docker.sock: read: connection reset by peer") == "other"


@pytest.mark.asyncio
@pytest.mark.parametrize("hub_up", [True, False])
async def test_resets_fail_the_node_only_once_confirmed_and_only_while_the_validator_reaches_docker_hub(
    context_factory, hub_up
):
    clock = SimpleNamespace(now=1_790_000_000.0)
    clock.time = lambda: clock.now

    async def hub(url=module.DOCKER_HUB_CONTROL_URL):
        return module.DockerHubAnswer(hub_up, "manifest HTTP 200" if hub_up else "ClientConnectorError")

    ctx = context_factory(runner=_Runner(), services=build_services(redis=FakeRedis()))
    check = module.RegistryPullCheck()
    with (
        patch.object(module, "time", clock),
        patch.object(module, "probe_docker_hub", hub),
        patch.object(module, "_HUB_CONTROL_LOCK", asyncio.Lock()),
        patch.object(module, "_is_rented", lambda ctx: False),
    ):
        first = await check.run(ctx)
        clock.now += 30 * 60
        second = await check.run(ctx)

    assert first.passed
    assert first.event.what_we_saw["pull"]["outcome"] == "unreachable"
    if hub_up:
        assert second.passed is False and second.event.what_we_saw["confirmed"] is True
    else:
        assert second.passed and second.event.what_we_saw["no_verdict"] == "registry_down"
        assert second.event.what_we_saw["first_failed_at"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("image", [module.REGISTRY_PULL_IMAGE, module.GHCR_PULL_IMAGE], ids=["docker-hub", "ghcr"])
@pytest.mark.parametrize(
    "status,correct_digest,layer,body",
    [
        (404, True, 206, b"\x1f"),
        (401, True, 206, b"\x1f"),
        (503, True, 206, b"\x1f"),
        (200, False, 206, b"\x1f"),
        (200, True, TimeoutError(), None),  # the host that has the layers is down, the manifest API works
        (200, True, 503, b"error"),
        (200, True, 206, None),  # that host sends the headers and then stalls
        (200, True, 206, b""),
        (200, True, 206, b"\x1f"),  # both answer: the fault is the node's
        (200, True, 200, b"\x1f"),  # as above, from a host that ignores Range
    ],
)
async def test_a_failure_counts_only_if_the_validator_reads_the_manifest_and_a_layer(
    context_factory, image, status, correct_digest, layer, body
):
    from unittest.mock import AsyncMock, MagicMock

    control_url = module.REGISTRY_PULL_CONTROLS[image]
    token_url, _, layer_digest = module._PUBLIC_REGISTRIES[control_url]
    layer_url = f"{control_url.split('/manifests/')[0]}/blobs/{layer_digest}"
    digest = image.split("@")[1]
    clock = SimpleNamespace(now=1_790_000_000.0)
    clock.time = lambda: clock.now
    session = MagicMock()
    token_answer, layer_answer = MagicMock(), MagicMock()
    token_answer.__aenter__.return_value = SimpleNamespace(
        status=200, json=AsyncMock(return_value={"token": "anonymous"})
    )
    if isinstance(layer, Exception):
        layer_answer.__aenter__.side_effect = layer
    else:

        async def read(n):
            if body is None:
                await asyncio.sleep(60)
            return body

        layer_answer.__aenter__.return_value = SimpleNamespace(status=layer, content=SimpleNamespace(read=read))
    session.get.side_effect = lambda url, **_: {token_url: token_answer, layer_url: layer_answer}[url]
    session.head.return_value.__aenter__.return_value = SimpleNamespace(
        status=status, headers={"Docker-Content-Digest": digest if correct_digest else "sha256:other"}
    )
    outputs = {module.REGISTRY_PULL_IMAGE: _pull_output(), module.GHCR_PULL_IMAGE: _pull_output()}
    runner = _PerImageRunner({**outputs, image: _pull_output("manifest unknown")})
    ctx = context_factory(runner=runner, services=build_services(redis=FakeRedis()))
    check = module.RegistryPullCheck()
    with (
        patch.object(module, "time", clock),
        patch.object(module, "trusted_session") as factory,
        patch.object(module, "_HUB_CONTROL_LOCK", asyncio.Lock()),
        patch.object(module, "_HUB_CONTROL_TIMEOUT_SECONDS", 10 if body is not None else 0.05),
        patch.object(module, "_is_rented", lambda ctx: False),
    ):
        factory.return_value.__aenter__.return_value = session
        first = await check.run(ctx)
        clock.now += 7 * 3600
        second = await check.run(ctx)

    assert first.passed
    available = status == 200 and correct_digest and layer in (200, 206) and bool(body)
    assert second.passed is (not available)
    assert second.event.what_we_saw["confirmed"] is available
    assert session.head.call_args.args[0] == control_url
    if available:
        assert session.get.call_args.kwargs["headers"]["Range"] == "bytes=0-0"


@pytest.mark.asyncio
async def test_failures_are_consecutive_only_within_one_image(context_factory):
    clock = SimpleNamespace(now=1_790_000_000.0)
    clock.time = lambda: clock.now

    async def registry(url):
        return module.DockerHubAnswer(True, "manifest HTTP 200")

    hub, ghcr = module.REGISTRY_PULL_IMAGE, module.GHCR_PULL_IMAGE
    ok, failed = _pull_output(), _pull_output(TLS_TEXT)
    runner = _PerImageRunner({})
    ctx = context_factory(runner=runner, services=build_services(redis=FakeRedis()))
    check = module.RegistryPullCheck()
    with (
        patch.object(module, "time", clock),
        patch.object(module, "probe_docker_hub", registry),
        patch.object(module, "_HUB_CONTROL_LOCK", asyncio.Lock()),
        patch.object(module, "_is_rented", lambda ctx: False),
    ):
        for a, b, passed in [(failed, ok, True), (ok, failed, True), (failed, failed, False), ("", ok, True)]:
            runner.outputs = {hub: a, ghcr: b}
            result = await check.run(ctx)
            assert result.passed is passed
            clock.now += 7 * 3600


HUB, GHCR = module.REGISTRY_PULL_IMAGE, module.GHCR_PULL_IMAGE
OK, FAILED, RATE_LIMITED = _pull_output(), _pull_output(TLS_TEXT), _pull_output("toomanyrequests: rate limit")


@pytest.fixture
def scheduled_pulls(context_factory, monkeypatch):
    """One pull of both images per call, through a CheckRunner, on the test's clock."""
    clock = SimpleNamespace(now=1_790_000_000.0)
    clock.time = lambda: clock.now

    async def registry(url):
        return module.DockerHubAnswer(True, "manifest HTTP 200")

    monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(check_runner, "time", clock)
    monkeypatch.setattr("services.task.check_schedule.time", clock)
    monkeypatch.setattr(module, "probe_docker_hub", registry)
    monkeypatch.setattr(module, "_HUB_CONTROL_LOCK", asyncio.Lock())
    monkeypatch.setattr(check_runner.settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    runner, store = _PerImageRunner({}), SnapshotStore()
    ctx = context_factory(runner=runner, services=build_services(node_states=store.node_states))

    async def run_at(minutes: float, hub: str, ghcr: str):
        clock.now = 1_790_000_000.0 + minutes * 60
        runner.outputs = {HUB: hub, GHCR: ghcr}
        node_key = f"{ctx.miner_hotkey}:{ctx.executor.uuid}"
        store.node_states.remember(node_key, gpu_uuids="GPU-a", port_setup="ports", boot_id="boot-1")
        return await CheckRunner(store).run(module.RegistryPullCheck(), ctx)

    return SimpleNamespace(run_at=run_at, runner=runner, store=store, ctx=ctx)


@pytest.mark.asyncio
async def test_a_clean_pull_of_both_images_is_reused_within_the_interval(scheduled_pulls):
    first = await scheduled_pulls.run_at(0, OK, OK)
    reused = await scheduled_pulls.run_at(359, OK, OK)
    assert first.event.reason_code == module.Msg.REGISTRY_PULL_OK.reason
    assert reused.event.reason_code == CheckScheduleMessages.MEASUREMENT_REUSED.reason
    assert scheduled_pulls.runner.pulled == [HUB, GHCR]

    await scheduled_pulls.run_at(360, OK, OK)
    assert len(scheduled_pulls.runner.pulled) == 4


@pytest.mark.asyncio
async def test_failed_pulls_repeat_live_every_wave_and_fail_the_node_on_the_third(scheduled_pulls):
    results = [await scheduled_pulls.run_at(minutes, FAILED, OK) for minutes in (0, 15, 30)]

    assert [result.passed for result in results] == [True, True, False]
    assert results[0].event.reason_code == module.Msg.REGISTRY_PULL_FAILED_ONCE.reason
    assert len(scheduled_pulls.runner.pulled) == 6
    assert not scheduled_pulls.store.snapshots


@pytest.mark.asyncio
@pytest.mark.parametrize("ghcr_now", [FAILED, RATE_LIMITED], ids=["still-failing", "no-verdict"])
async def test_a_clean_pull_of_one_image_never_hides_the_confirmed_failure_of_the_other(scheduled_pulls, ghcr_now):
    await scheduled_pulls.run_at(0, OK, FAILED)
    await scheduled_pulls.run_at(30, OK, FAILED)

    result = await scheduled_pulls.run_at(45, OK, ghcr_now)

    assert not result.passed and result.event.what_we_saw["pull"]["image"] == GHCR
    assert not scheduled_pulls.store.snapshots
    assert (await scheduled_pulls.run_at(60, OK, OK)).passed


@pytest.mark.asyncio
async def test_one_image_without_a_verdict_saves_no_pass_and_opens_no_failure(scheduled_pulls):
    result = await scheduled_pulls.run_at(0, OK, RATE_LIMITED)

    assert result.passed and result.event.reason_code == module.Msg.REGISTRY_PULL_UNMEASURED.reason
    assert result.event.what_we_saw["first_failed_at"] is None
    assert not scheduled_pulls.store.snapshots


@pytest.mark.asyncio
async def test_the_pull_runs_beside_a_filler_and_skips_only_a_rented_node(scheduled_pulls):
    ctx = scheduled_pulls.ctx
    scheduled_pulls.runner.outputs = {HUB: OK, GHCR: OK}
    filler = RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={ctx.executor.uuid: ["filler_1"]})
    pod = RentedExecutor(
        miner_hotkey=ctx.miner_hotkey,
        executor_ip_address=ctx.executor.address,
        executor_ip_port=str(ctx.executor.port),
        pods=[RentedPod(pod_id="p1", container_name="pod_p1")],
    )
    rental = RentedExecutorsResponse(executors={ctx.executor.uuid: pod})

    beside_filler, rented = [
        await module.RegistryPullCheck().run(
            ctx.model_copy(update={"state": replace(ctx.state, rented_data=rented_data)})
        )
        for rented_data in (filler, rental)
    ]

    assert beside_filler.event.reason_code == module.Msg.REGISTRY_PULL_OK.reason
    assert rented.passed and rented.event.reason_code == module.Msg.SKIPPED.reason
    assert scheduled_pulls.runner.pulled == [HUB, GHCR]


@pytest.mark.asyncio
async def test_unreadable_redis_skips_the_pull(context_factory):
    runner = _PerImageRunner({HUB: OK, GHCR: OK})
    ctx = context_factory(runner=runner, services=build_services(redis=FakeRedis(failing=True)))

    result = await module.RegistryPullCheck().run(ctx)

    assert result.passed and result.event.reason_code == module.Msg.SKIPPED.reason and not runner.pulled


@pytest.mark.asyncio
async def test_the_check_pulls_every_cycle_while_skipping_is_off(scheduled_pulls, monkeypatch):
    monkeypatch.setattr(check_runner.settings, "CHECK_SCHEDULE_SKIP_ENABLED", False)

    await scheduled_pulls.run_at(0, OK, OK)
    second = await scheduled_pulls.run_at(15, FAILED, OK)

    assert second.event.reason_code == module.Msg.REGISTRY_PULL_FAILED_ONCE.reason
    assert len(scheduled_pulls.runner.pulled) == 4
