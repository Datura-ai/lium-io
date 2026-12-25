"""DAH-3436: the synthetic rental probe.

Every test names the regression that fails it. The probe rents a real container on a provider's node,
so most regressions here are of the "rents when it must not" or "penalises when it must not" kind.
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import count
from unittest.mock import AsyncMock, MagicMock, patch

import asyncssh
import pytest
from datura.rental_egress import RULES_MISSING_STEP_DETAIL
from neurons.validators.src.services.task import pipeline_factory
from neurons.validators.src.services.task.checks import rental_probe as module
from neurons.validators.src.services.task.checks.rental_probe import (
    STEP_CONTAINER_START,
    STEP_EGRESS,
    STEP_GPU_COUNT,
    STEP_SSH_LOGIN,
    STEP_SSHD_LISTEN,
    STEP_TEARDOWN,
    RentalProbeCheck,
)
from neurons.validators.src.services.task.checks.capability import CapabilityCheck
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.messages import CapabilityMessages, TenantEnforcementMessages, VerifyXMessages
from neurons.validators.src.services.task.messages import RentalProbeMessages as Msg
from neurons.validators.src.services.task.messages import render_message
from neurons.validators.src.services.task.availability import run_availability_errors
from neurons.validators.src.services.task.pipeline import (
    CheckResult,
    Pipeline,
    updates_with_clear_verified_job_evidence,
)
from payload_models.payloads import (
    ContainerCreated,
    ContainerCreateRequest,
    ContainerDeleted,
    ContainerDeleteRequest,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
)
from protocol.vc_protocol.compute_requests import (
    DefaultDockerImage,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)

from services.redis_service import PENDING_RENTER_CREATE
from services.ssh_service import SSHService
from tests.helpers import (
    build_context_config,
    build_services,
    build_state,
    default_executor,
    make_context,
)


pytestmark = pytest.mark.real_rental_probe_proof


EXECUTOR = default_executor()
MINER = "miner-hotkey"
IMAGE = DefaultDockerImage(docker_image="daturaai/pytorch", docker_image_tag="2.7.0-cuda12.8")
GPU_DETAILS = [{"uuid": "GPU-aaaa", "name": "RTX 5090"}, {"uuid": "GPU-bbbb", "name": "RTX 5090"}]
# a NAT'd node: the container binds 20001 on the host, renters reach it on 30001
PORT_PAIRS = [(20001, 30001), (20002, 30002), (20003, 30003)]
SMI_TWO_GPUS_LISTING = (
    "GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-aaaa)\n"
    "GPU 1: NVIDIA GeForce RTX 5090 (UUID: GPU-bbbb)\n"
)


def gpu_list_output(
    listing: str = SMI_TWO_GPUS_LISTING,
    *,
    nodes: tuple[int, ...] = (0, 1),
    aliases: tuple[tuple[int, int], ...] = (),
    minors: tuple[tuple[str, int], ...] = (("GPU-aaaa", 0), ("GPU-bbbb", 1)),
    cuda: str = "2",
    mig: tuple[str, ...] = ("Disabled", "Disabled"),
) -> str:
    """What the probe's GPU_LIST_COMMAND prints inside the renter container. A digit `cuda` is how many of
    the listed cards CUDA brings up, each as itself; any other `cuda` is printed as given."""
    if cuda.isdigit():
        cuda = cuda_devices(listing, int(cuda))
    return (
        listing
        + "--gpu-device-nodes--\n"
        # the probe prints each node with its device number (hex major:minor); an alias names one card twice
        + "".join(f"/dev/nvidia{n} c3:{n:x}\n" for n in nodes)
        + "".join(f"/dev/nvidia{n} c3:{minor:x}\n" for n, minor in aliases)
        + "--gpu-minors--\n"
        + "".join(f"{u}, {m}\n" for u, m in minors)
        + "--gpu-mig-mode--\n"
        + "".join(f"{mode}\n" for mode in mig)
        + "--cuda-devices--\n"
        + (f"{cuda.rstrip()}\n" if cuda else "")
    )


def cuda_devices(listing: str, n: int, source: str = "cuda", memory: int = 24000) -> str:
    """The CUDA script's lines for the first n cards of an nvidia-smi listing, each working as listed."""
    cards = re.findall(r"^GPU \d+: (.+?) \(UUID: (GPU-[0-9a-fA-F-]+)\)", listing, re.MULTILINE)[:n]
    return f"{source}\tcount\t{n}\n" + "".join(
        f"{source}\t{i}\tok\t{uuid}\t{memory}\t{name}\n" for i, (name, uuid) in enumerate(cards)
    )


SMI_TWO_GPUS = gpu_list_output()


@contextmanager
def probe_settings(
    *,
    interval_hours: float = 6.0,
    deadline: int = 1,
    egress_check: bool = False,
):
    with patch("neurons.validators.src.services.task.checks.rental_probe.settings") as s:
        s.RENTAL_PROBE_INTERVAL_HOURS = interval_hours
        s.RENTAL_PROBE_SSH_DEADLINE_SECONDS = deadline
        s.NO_OUTBOUND_INTERNET_CHECK_ENABLED = egress_check
        s.JOB_TIME_OUT = 60 * 15
        yield s


def created(pod_id: str = "pod") -> ContainerCreated:
    return ContainerCreated(
        miner_hotkey=MINER,
        executor_id=EXECUTOR.uuid,
        pod_id=pod_id,
        container_name=f"pod_{pod_id}",
        volume_name=f"volume_{pod_id}",
        # docker port 22 lands on the node's second verified pair, as generate_portMappings may pick
        port_maps=[(22, 30002)],
    )


def create_failed(failure_step: str) -> FailedContainerRequest:
    return FailedContainerRequest(
        miner_hotkey=MINER,
        executor_id=EXECUTOR.uuid,
        pod_id="pod",
        msg="Failed create_container",
        detail="Failed create_container: docker: Error response from daemon: OCI runtime create failed",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        error_code=FailedContainerErrorCodes.UnknownError,
        failure_step=failure_step,
    )


class FakeDocker:
    """The two DockerService entry points the probe reuses, answering with canned results."""

    def __init__(self, *, create_result=None, delete_result=None):
        self.create_result = create_result if create_result is not None else created()
        self.delete_result = (
            delete_result
            if delete_result is not None
            else ContainerDeleted(miner_hotkey=MINER, executor_id=EXECUTOR.uuid, pod_id="pod")
        )
        self.create_calls: list[tuple] = []
        self.create_options: list[dict] = []
        self.delete_calls: list[tuple] = []

    async def create_container(self, payload, executor_info, keypair, private_key, **options):
        self.create_calls.append((payload, executor_info, keypair, private_key))
        self.create_options.append(options)
        if isinstance(self.create_result, Exception):
            raise self.create_result
        return self.create_result

    async def delete_container(self, payload, executor_info, keypair, private_key):
        self.delete_calls.append((payload, executor_info, keypair, private_key))
        return self.delete_result

    async def recover_pod_after_stale_vloopback_mount(self, **kwargs):  # PodRecoverer
        return False


class FakeCreateLock:
    """`RedisService.executor_create_lock`'s Lock as the probe uses it: `acquire(blocking=False)`, `release()`."""

    def __init__(self, redis: FakeRedis):
        self.redis = redis

    async def acquire(self, blocking=True):
        if self.redis.create_lock_broken:
            raise ConnectionError("redis down")
        if self.redis.create_lock_held_by_renter:
            return False
        self.redis.create_lock_events.append("acquired")
        return True

    async def release(self):
        self.redis.create_lock_events.append("released")


# a node with a pass on record, due for its next probe (the usual idle node); None: no pass on record
_DUE = object()


class FakeRedis:
    def __init__(
        self,
        last_ok: float | None | object = _DUE,
        *,
        renting=False,
        broken: bool = False,
        failed_step: str | None = None,
        create_lock_held_by_renter: bool = False,
        create_lock_broken: bool = False,
    ):
        self.store: dict[str, str] = {}
        if last_ok is _DUE:
            last_ok = time.time() - 7 * 3600
        if last_ok is not None:
            self.store[f"rental_probe_ok:{EXECUTOR.uuid}"] = str(last_ok)
        self._stamp_before = self.store.get(f"rental_probe_ok:{EXECUTOR.uuid}")
        if failed_step is not None:
            self.store[f"rental_probe_failed:{EXECUTOR.uuid}"] = f"{failed_step}:"
        self.removed_pending: list[tuple[str, str, str]] = []
        self.removed_rented: list[str] = []
        # a bool, or a list with one answer per renting_in_progress call (before the probe, after a failure)
        self.renting = renting
        self.broken = broken
        self.create_lock_held_by_renter = create_lock_held_by_renter
        self.create_lock_broken = create_lock_broken
        # the probe's create-lock acquires and releases, in order
        self.create_lock_events: list[str] = []
        self.expiries: dict[str, int | None] = {}
        # the renter creates running on the node now, as RentedMidCycleCheck reads them
        self.pending_pods: list[dict] = []
        self.hashes: dict[str, dict[str, str]] = {}
        self.released_ports: list[tuple[str, str]] = []

    async def release_pending_pod_ports(self, executor_id, pod_id):
        assert pod_id in self.probe_records()  # the ports go before the record that names them the probe's
        self.released_ports.append((executor_id, pod_id))

    async def get_pending_pods(self, miner_hotkey, executor_id):
        return self.pending_pods

    def executor_create_lock(self, executor_id):
        assert executor_id == EXECUTOR.uuid
        return FakeCreateLock(self)

    async def get(self, key):
        if self.broken:
            raise ConnectionError("redis down")
        value = self.store.get(key)
        return value.encode() if value is not None else None

    async def renting_in_progress(self, miner_hotkey, executor_id, pod_id=None):
        if isinstance(self.renting, list):
            return self.renting.pop(0)
        return self.renting

    async def remove_rented_machine(self, executor, container_name=None):
        self.removed_rented.append(container_name)

    async def set(self, key: str, value: str, ex: int | None = None):
        # the real RedisService.set signature; the OK stamp passes `ex` (30-day lifetime), the failure none
        self.store[key] = value
        self.expiries[key] = ex

    async def delete(self, key):
        self.store.pop(key, None)
        self.expiries.pop(key, None)

    async def persist(self, key):
        if key in self.store:
            self.expiries[key] = None

    def age_past_every_lifetime(self) -> None:
        # what Redis does once every `ex` has run out: a key written with a lifetime is gone
        for key, ex in list(self.expiries.items()):
            if ex is not None:
                self.store.pop(key, None)
                self.expiries.pop(key, None)

    async def remove_pending_pod(self, miner_hotkey, executor_id, pod_id):
        self.removed_pending.append((miner_hotkey, executor_id, pod_id))

    async def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    async def hdel(self, key, *fields):
        for f in fields:
            self.hashes.get(key, {}).pop(f, None)

    async def hgetall(self, key):
        return {f.encode(): v.encode() for f, v in self.hashes.get(key, {}).items()}

    def probe_records(self) -> set[str]:
        return set(self.hashes.get(f"rental_probe_pods:{EXECUTOR.uuid}", {}))

    def stamped(self) -> bool:
        # stamped by this probe: the pass on record a test starts with does not count
        stamp = self.store.get(f"rental_probe_ok:{EXECUTOR.uuid}")
        return stamp is not None and stamp != self._stamp_before

    def standing_failure(self) -> str | None:
        raw = self.store.get(f"rental_probe_failed:{EXECUTOR.uuid}")
        return raw.split(":")[0] if raw else None


def rented_data(*, pods: int = 0, fillers: int = 0) -> RentedExecutorsResponse:
    executors = {}
    if pods:
        executors[EXECUTOR.uuid] = RentedExecutor(
            miner_hotkey=MINER,
            executor_ip_address=EXECUTOR.address,
            executor_ip_port=str(EXECUTOR.port),
            pods=[RentedPod(pod_id=f"p{i}", container_name=f"pod_p{i}") for i in range(pods)],
        )
    return RentedExecutorsResponse(
        executors=executors,
        all_filler_containers_by_executor={EXECUTOR.uuid: [f"filler_{i}" for i in range(fillers)]}
        if fillers
        else {},
    )


def make_probe_context(
    *,
    docker: FakeDocker | None = None,
    redis: FakeRedis | None = None,
    rented: RentedExecutorsResponse | None = None,
    port_pairs=PORT_PAIRS,
    image_present: bool = True,
    images=(IMAGE,),
    rented_now=None,
    first_pass: bool = False,
    port_check_deferred: bool = False,
    rental_network_usable: bool = True,
    update_pending: bool = False,
):
    docker = docker or FakeDocker()
    redis = redis or FakeRedis()
    backend = AsyncMock()
    backend.get_default_docker_image.return_value = list(images) if images else None
    # the fresh backend reads: before the probe (is the node idle now?) and, on a failed verdict, after
    # it (was it rented meanwhile?). A list gives one answer per call.
    if isinstance(rented_now, list):
        backend.get_all_rented_executors.side_effect = rented_now
    else:
        backend.get_all_rented_executors.return_value = (
            rented_now if rented_now is not None else rented_data()
        )
    services = build_services(pod_recovery=docker, redis=redis, backend=backend, ssh=SSHService())
    ssh = AsyncMock()
    ssh.run.return_value = MagicMock(
        exit_status=0 if image_present else 1, stdout="sha256:abc" if image_present else ""
    )
    state = build_state(
        specs={
            "verified_ports": [ext for _, ext in port_pairs],
            "gpu": {"driver": "580.65.06", "details": GPU_DETAILS},
            "ram": {"total": 64 * 1024 * 1024},
        },
        gpu_model="RTX 5090",
        gpu_count=2,
        gpu_details=GPU_DETAILS,
        sysbox_runtime=True,
        verified_port_pairs=list(port_pairs),
        rented_data=rented if rented is not None else rented_data(),
        port_check_deferred=port_check_deferred,
        rental_network_usable=rental_network_usable,
        recommended_image_update_pending=update_pending,
    )
    ctx = make_context(
        services=services,
        state=state,
        config=build_context_config(validator_keypair=object(), first_pass=first_pass),
        ssh=ssh,
        executor_ssh_private_key_encrypted="gAAAAA-encrypted-executor-key",
        miner_hotkey=MINER,
    )
    return ctx, docker, redis


class FakeSSHConnection:
    """What `await asyncssh.connect(...)` gives back: an async context manager with `run`."""

    def __init__(
        self,
        stdout: str,
        exit_status: int,
        command_error: Exception | None,
        egress_stdout: str | list[str] | None = None,
    ):
        self.stdout = stdout
        self.exit_status = exit_status
        self.command_error = command_error
        # a list answers successive runs of the egress script, the last entry repeating
        self.egress_stdout = (
            list(egress_stdout) if isinstance(egress_stdout, list) else egress_stdout
        )
        self.commands: list[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, command, *, check=False, timeout=None):
        self.commands.append(command)
        if self.command_error is not None:
            raise self.command_error
        if command.startswith("sh -c ") and self.egress_stdout is not None:
            stdout = self.egress_stdout
            if isinstance(stdout, list):
                stdout = stdout.pop(0) if len(stdout) > 1 else stdout[0]
            return MagicMock(stdout=stdout, stderr="", exit_status=0)
        return MagicMock(stdout=self.stdout, stderr="", exit_status=self.exit_status)


SSH_BANNER = b"SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13\r\n"


async def teardowns_after_verdict() -> None:
    """Wait for the passed probes' teardowns, which run after the verdict."""
    await asyncio.gather(*module._TEARDOWNS_AFTER_VERDICT)


class FakeReader:
    """docker-proxy's accept-then-close (b"": EOF before any line) or sshd's identification line."""

    def __init__(self, first_line: bytes):
        self.first_line = first_line

    async def readuntil(self, separator: bytes = b"\n"):
        if not self.first_line:
            raise asyncio.IncompleteReadError(b"", None)
        return self.first_line


@contextmanager
def renter_path(
    *,
    sshd_listens: bool = True,
    sshd_up_after: int | None = 0,
    login_error: Exception | list | None = None,
    command_error: Exception | None = None,
    smi_stdout: str = SMI_TWO_GPUS,
    smi_exit: int = 0,
    egress_stdout: str | list[str] | None = None,
):
    """What the probe sees from the validator's side of the network: the TCP port and the login.

    `sshd_listens=False` refuses the TCP connection (no docker-proxy, no container port published).
    `sshd_up_after=N` is a published port whose container has not started sshd yet: docker-proxy
    accepts the first N connections and closes them with no banner, and an SSH login in that window is
    dropped; from connection N+1 sshd answers with its banner. None: sshd never comes up.
    `login_error` is one exception for every attempt, or a list with one entry per attempt (None = success).
    """
    seen: dict = {"tcp_connects": 0, "ssh_attempts": 0}
    login_errors = list(login_error) if isinstance(login_error, list) else None

    def sshd_up() -> bool:
        return sshd_up_after is not None and seen["tcp_connects"] > sshd_up_after

    async def open_connection(host, port, **_kwargs):
        seen["tcp"] = (host, port)
        seen["tcp_connects"] += 1
        if not sshd_listens:
            raise ConnectionRefusedError(111, "Connection refused")
        return FakeReader(SSH_BANNER if sshd_up() else b""), MagicMock()

    async def connect(**kwargs):
        seen["ssh"] = kwargs
        seen["ssh_attempts"] += 1
        if not sshd_up():
            raise asyncssh.ConnectionLost("Connection lost")
        if login_errors is not None:
            error = login_errors.pop(0) if login_errors else None
        else:
            error = login_error
        if error is not None:
            raise error
        seen["conn"] = FakeSSHConnection(smi_stdout, smi_exit, command_error, egress_stdout)
        return seen["conn"]

    with (
        patch.object(module.asyncio, "open_connection", open_connection),
        patch.object(module.asyncssh, "connect", connect),
        patch.object(module, "_SSHD_POLL_SECONDS", 0.0),
        patch.object(module, "_SSH_LOGIN_BACKOFF_SECONDS", (0.01,)),
    ):
        yield seen


@contextmanager
def refused_ssh_attempts() -> Iterator[None]:
    # Advance on each deadline check even if the connection fails before reaching the TCP stub.
    with (
        probe_settings(deadline=1),
        renter_path(sshd_listens=False) as seen,
        patch.object(module, "time", wraps=time) as clock,
    ):
        clock.monotonic.side_effect = count(time.monotonic(), 0.5)
        yield
        assert seen["tcp_connects"] == 2


@pytest.mark.asyncio
async def test_never_rents_beside_a_renter():
    """Regression: create_container sweeps every pod_ container it was not told about, so a probe beside
    a renter destroys their container. A filler node is probed beside its filler (see below)."""
    ctx, docker, _ = make_probe_context(rented=rented_data(pods=1))
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "rented"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_late_in_the_cycle_creates_nothing():
    ctx, docker, _ = make_probe_context()
    late = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - 500})
    result = await RentalProbeCheck().run(late)
    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "too little cycle time left"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_standing_failure_is_probed_late_in_the_cycle_and_clears():
    """Regression (8x B300, 25 Oct): its other checks took ~470 s, so every cycle skipped the probe for
    "too little cycle time left" and carried the standing failure: fixed, it stayed delisted."""
    redis = FakeRedis(failed_step=STEP_CONTAINER_START)
    ctx, docker, _ = make_probe_context(redis=redis)
    late = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - 471})
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(late)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert len(docker.create_calls) == 1
    assert redis.standing_failure() is None


@pytest.mark.asyncio
async def test_a_standing_failure_with_too_little_time_for_any_probe_is_carried():
    redis = FakeRedis(failed_step=STEP_CONTAINER_START)
    ctx, docker, _ = make_probe_context(redis=redis)
    late = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - 650})
    with probe_settings():
        result = await RentalProbeCheck().run(late)
    assert result.passed is False and result.event.what_we_saw["standing_failure"] is True
    assert result.event.what_we_saw["no_verdict_this_cycle"] == "skipped: too little cycle time left"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_standing_failure_written_with_a_lifetime_loses_it_when_read():
    """Keys written while the failure had a day's lifetime (27 Oct) would relist a broken node unprobed."""
    redis = FakeRedis(failed_step=STEP_CONTAINER_START)
    key = f"rental_probe_failed:{EXECUTOR.uuid}"
    redis.expiries[key] = 24 * 3600
    ctx, _, _ = make_probe_context(redis=redis, image_present=False)
    with probe_settings():
        await RentalProbeCheck().run(ctx)
    assert redis.expiries[key] is None
    redis.age_past_every_lifetime()
    assert redis.standing_failure() == STEP_CONTAINER_START


@pytest.mark.asyncio
async def test_a_standing_failure_with_too_little_create_time_after_the_gate_is_carried(monkeypatch):
    """Review: slow gate reads must not leave a create deadline our own budget fails the node on."""
    redis = FakeRedis(failed_step=STEP_CONTAINER_START)
    ctx, docker, _ = make_probe_context(redis=redis)
    monkeypatch.setattr(module, "_create_deadline_seconds", lambda _ctx: 5.0)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.what_we_saw["standing_failure"] is True
    assert result.event.what_we_saw["no_verdict_this_cycle"] == (
        "inconclusive: too little cycle time left for the create"
    )
    assert docker.create_calls == []
    assert redis.create_lock_events[-1] == "released"


def test_a_late_probes_create_deadline_leaves_room_for_the_teardown():
    ctx, _, _ = make_probe_context()
    with probe_settings():
        assert module._create_deadline_seconds(ctx) == module._CREATE_DEADLINE_SECONDS
        late = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - 471})
        # 900 - 120 margin - 471 elapsed - 60 teardown
        assert 248 <= module._create_deadline_seconds(late) <= 249


@pytest.mark.asyncio
async def test_first_pass_under_enforcement_probes():
    ctx, docker, _ = make_probe_context(first_pass=True)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.PROBE_OK.reason


@pytest.mark.asyncio
async def test_interval_skips_a_recently_passed_node():
    """Regression: the interval is ignored (a container per node per cycle)."""
    recent = FakeRedis(last_ok=time.time() - 3600)
    ctx, docker, _ = make_probe_context(redis=recent)
    with probe_settings(interval_hours=6):
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "within interval"
    assert docker.create_calls == []

    ctx, docker, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 7 * 3600))
    with probe_settings(interval_hours=6), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.PROBE_OK.reason
    assert len(docker.create_calls) == 1


@pytest.mark.asyncio
async def test_a_failed_probe_clears_an_earlier_pass_stamp_and_records_the_failed_step():
    """Regression: a pass stamped earlier in the interval shields the failure, so the next cycle skips the
    node as "within interval" and relists it; or the failure is not recorded, so a cycle without a verdict
    relists it (review)."""
    redis = FakeRedis(last_ok=time.time() - 7 * 3600)
    ctx, docker, _ = make_probe_context(redis=redis)
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    assert not redis.stamped()
    assert redis.standing_failure() == STEP_SSHD_LISTEN
    # no lifetime: only a probe that passes relists the node
    assert redis.expiries[f"rental_probe_failed:{EXECUTOR.uuid}"] is None

    # next cycle: the node is probed again, not skipped
    ctx, docker, _ = make_probe_context(redis=redis)
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.PROBE_FAILED.reason
    assert len(docker.create_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_ctx, no_verdict",
    [
        (
            lambda redis: make_probe_context(redis=redis, image_present=False),
            "skipped: default renter image is not pulled on the node",
        ),
        (
            lambda redis: make_probe_context(redis=redis, port_check_deferred=True),
            "skipped: port check deferred for disk pressure",
        ),
        (
            lambda redis: make_probe_context(redis=redis, update_pending=True),
            "skipped: recommended image update pending on the node",
        ),
        (
            lambda redis: make_probe_context(redis=redis, rented_now=[None]),
            "inconclusive: could not confirm the node is idle",
        ),
        (
            lambda redis: make_probe_context(
                redis=redis, docker=FakeDocker(create_result=create_failed("attestation"))
            ),
            "inconclusive: create failed on the validator's side at attestation",
        ),
    ],
)
async def test_a_standing_failure_holds_through_a_cycle_without_a_verdict(make_ctx, no_verdict):
    """Regression (review): a failed probe only clears verification for one cycle, so a skipped or
    inconclusive next cycle relists the node without a clean probe. The failed step stands until a probe
    passes, and a cycle that reaches no verdict of its own fails the node with it again."""
    redis = FakeRedis(failed_step=STEP_SSHD_LISTEN)
    ctx, docker, _ = make_ctx(redis)
    with probe_settings(deadline=1), renter_path(sshd_listens=False):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    assert result.event.what_we_saw["failed_step"] == STEP_SSHD_LISTEN
    assert result.event.what_we_saw["standing_failure"] is True
    assert result.event.what_we_saw["no_verdict_this_cycle"] == no_verdict
    assert result.updates["clear_verified_job_info"] is True
    assert result.updates["clear_verified_job_evidence"]["failed_step"] == STEP_SSHD_LISTEN
    assert redis.standing_failure() == STEP_SSHD_LISTEN


class _FailureWriteRefused(FakeRedis):
    async def set(self, key: str, value: str, ex: int | None = None):
        if key.startswith("rental_probe_failed:"):
            raise ConnectionError("redis refused the write")
        await super().set(key, value, ex)


@pytest.mark.asyncio
async def test_a_failure_that_cannot_be_recorded_still_holds_a_proven_node_until_a_pass():
    """Regression (stand case g): the failure write raised, so only the earlier pass was on record, and the next cycle
    without a verdict relisted the node on that pass alone."""
    redis = _FailureWriteRefused()
    redis.store[f"rental_probe_proven:{EXECUTOR.uuid}"] = "1"
    ctx, _, _ = make_probe_context(redis=redis)
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and redis.standing_failure() is None

    ctx, _, _ = make_probe_context(redis=redis, image_present=False)
    with probe_settings(deadline=1), renter_path(sshd_listens=False):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["failed_step"] == STEP_SSHD_LISTEN
    assert result.event.what_we_saw["standing_failure"] is True

    # a pass ends the hold
    ctx, _, _ = make_probe_context(redis=redis)
    with renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert not module._UNRECORDED_FAILURE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_ctx, reason_code, reason",
    [
        (
            lambda redis: make_probe_context(redis=redis, rented=rented_data(pods=1)),
            Msg.SKIPPED.reason,
            "rented",
        ),
        (
            lambda redis: make_probe_context(redis=redis, rented_now=[rented_data(pods=1)]),
            Msg.SKIPPED.reason,
            "rented since the cycle started",
        ),
        (
            lambda redis: make_probe_context(redis=redis, rented_now=[rented_data()]),
            Msg.SKIPPED.reason,
            "a rent is being created on the node",
        ),
        (
            lambda redis: make_probe_context(
                redis=redis, rented_now=[rented_data(), rented_data(pods=1)]
            ),
            Msg.INCONCLUSIVE.reason,
            "node was rented during the probe",
        ),
    ],
)
async def test_a_standing_failure_leaves_a_rented_node_alone_whichever_read_says_so(
    make_ctx, reason_code, reason
):
    """Regression (self-review): the standing failure was applied when the rent showed up after the cycle's
    snapshot (the re-read, a renter's create holding the lock, a rental during the probe) and only the
    snapshot's "rented" was exempt: a node rented with a failed step in Redis lost its score and verified job
    with the renter's pod on it. The probe cannot run on a rented node and the renter's pod is the backend's
    to judge, so the failure is neither applied nor cleared there."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    if reason == "a rent is being created on the node":
        redis.renting = True
    ctx, docker, _ = make_ctx(redis)
    with probe_settings(deadline=1), renter_path(sshd_listens=False):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == reason_code
    assert result.event.what_we_saw["reason"] == reason and result.updates == {}
    assert redis.standing_failure() == STEP_GPU_COUNT


@pytest.mark.asyncio
async def test_a_standing_failure_ends_with_a_passed_probe():
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert redis.standing_failure() is None and redis.stamped()


@pytest.mark.asyncio
async def test_a_probe_that_clears_a_standing_failure_in_a_cycle_without_verifyx_does_not_pass_the_cycle():
    """VerifyX skipped this cycle for the standing failure, and too little time is left to run it after the probe:
    the cycle must not relist the node unjudged."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_too_little_time_for_verifyx(ctx, verifyx_skipped_for_standing_probe_failure=True)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert "clear_verified_job_info" not in result.updates
    # the dropped pass is not stamped, so the next cycle (VerifyX runs) probes in full instead of waiting an interval
    assert redis.standing_failure() is None and not redis.stamped()
    ctx, docker, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert result.updates.get("idle_check_passed") is True and redis.stamped()


@pytest.mark.asyncio
async def test_a_probe_that_clears_a_standing_failure_in_a_cycle_without_the_all_cards_run_does_not_pass_the_cycle():
    """lio-deployment#129 review: the all-cards work proof was deferred for the standing failure; the cycle must not
    relist the node before every card proved itself (too little time left to run it after the probe)."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_too_little_time_for_verifyx(ctx, allcards_not_proven=True)
    # QA on f31938d8 (Scenario 3): 280 s left fits one 120 s run plus the margin, but a timed-out run is retried after
    # a kill, then the single-card matmul runs, and the task's cancel cut that off with no result for the wave. The worst
    # case (2 x 120 s + 10 s kill for the all-cards run, 120 s + 10 s for the single card, 60 s margin = 440 s) does not
    # fit, so the run does not start
    with (
        probe_settings(),
        renter_path(),
        patch.object(CapabilityCheck, "run", autospec=True) as allcards,
    ):
        result = await RentalProbeCheck().run(ctx)
    assert not allcards.called
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_ALLCARDS.reason
    assert redis.standing_failure() is None and not redis.stamped()   # the dropped pass is not stamped


def _with_too_little_time_for_verifyx(ctx, **skipped):
    """280 s left of a 900 s job: enough for a standing failure's probe (270 s), not for VerifyX after it (300 s)."""
    return ctx.model_copy(
        update={"state": replace(ctx.state, **skipped), "started_at_monotonic": time.monotonic() - 500}
    )


def _with_seconds_left(ctx, seconds: float, **skipped):
    """`seconds` of task time left (JOB_TIME_OUT 900 - 120 margin), with the given work proofs skipped."""
    return ctx.model_copy(
        update={"state": replace(ctx.state, **skipped), "started_at_monotonic": time.monotonic() - (780 - seconds)}
    )


def _deferred_check(
    check_id: str, template, passed: bool = True, updates: dict | None = None, state: dict | None = None, order=None
):
    """A stand-in for a check's run(self, ctx) -> CheckResult, patched in with autospec so the real signature holds.
    A failure is passed=False with no updates of its own, as VerifyX's NO_TASK_TIME; `state` lands in the state it
    was given, as VerifyX's own update does."""

    async def run(self, ctx):
        run.contexts.append(ctx)
        if order is not None:
            order.append(check_id)
        changes = {**(updates or {}), **({"state": replace(ctx.state, **state)} if state else {})}
        return CheckResult(passed=passed, event=render_message(template, ctx=ctx, check_id=check_id), updates=changes)

    run.contexts = []
    return run


@contextmanager
def deferred_proofs(verifyx, allcards):
    with (
        patch.object(VerifyXCheck, "run", autospec=True, side_effect=verifyx),
        patch.object(CapabilityCheck, "run", autospec=True, side_effect=allcards),
    ):
        yield


def _teardown_that_ends_on(gate: asyncio.Event, order: list, removed: bool = True):
    """The probe's background teardown, finishing only when `gate` is set."""

    async def teardown(ctx, outcome):
        await gate.wait()
        order.append("container removed")
        return removed

    return teardown


@pytest.mark.asyncio
async def test_the_deferred_verifyx_and_all_cards_run_after_the_probe_and_the_cycle_passes():
    """DAH-7730 (viren 176d2293, 4 Dec): a restart onto new GPUs dropped the pass, the next cycle skipped VerifyX and
    the all-cards run for the probe, the probe passed with ~6 min left, and the node still waited a whole cycle. With
    VerifyX's minimum left, both run after the probe, in pipeline order, and the cycle keeps the pass."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = ctx.model_copy(
        update={
            "state": replace(
                ctx.state,
                verifyx_skipped_for_standing_probe_failure=True,
                allcards_not_proven=True,
            )
        }
    )
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS, state={"specs": {"v": 1}})
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK, updates={"job_score": 1.0})
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    reasons = [event.reason_code for event in [*result.extra_events, result.event]]
    assert reasons == [Msg.PROBE_OK.reason, VerifyXMessages.VERIFY_SUCCESS.reason, CapabilityMessages.VERIFY_OK.reason]
    # each ran unskipped, on what the checks before it left: VerifyX sees the probe's pass, the all-cards run VerifyX's
    (seen_by_verifyx,), (seen_by_allcards,) = verifyx.contexts, allcards.contexts
    assert not seen_by_verifyx.state.verifyx_skipped_for_standing_probe_failure
    assert not seen_by_verifyx.state.allcards_not_proven
    assert RentalProbeCheck.check_id in seen_by_verifyx.idle_checks_passed
    assert seen_by_allcards.state.specs == {"v": 1}
    assert result.updates["state"].specs == {"v": 1} and result.updates["job_score"] == 1.0
    assert not result.updates["state"].verifyx_skipped_for_standing_probe_failure
    assert redis.standing_failure() is None and redis.stamped()  # a kept pass holds the next probe an interval


@pytest.mark.asyncio
async def test_a_deferred_verifyx_that_fails_after_the_probe_is_the_cycles_verdict():
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = ctx.model_copy(update={"state": replace(ctx.state, verifyx_skipped_for_standing_probe_failure=True)})
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_FAILED, passed=False)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == VerifyXMessages.VERIFY_FAILED.reason
    assert [event.reason_code for event in result.extra_events] == [Msg.PROBE_OK.reason]
    assert allcards.contexts == []  # the all-cards run was not owed
    # the probe's pass stands in what is published, as when the pipeline stops at a failing VerifyX after it
    assert RentalProbeCheck.check_id in result.updates["idle_checks_passed"]
    # the failure is VerifyX's, not the probe's: the probe's failure is cleared, its interval stamp is not written
    assert redis.standing_failure() is None and not redis.stamped()


@pytest.mark.asyncio
async def test_a_deferred_verifyx_out_of_task_time_keeps_todays_cycle_without_verifyx():
    """Review PRR_kwDOMRv4ws8AAAABcnMdQw: running short is the validator's budget, not the node, so the cycle ends
    with today's result, never VerifyX's NO_TASK_TIME."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = ctx.model_copy(update={"state": replace(ctx.state, verifyx_skipped_for_standing_probe_failure=True)})
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.NO_TASK_TIME, passed=False)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert len(verifyx.contexts) == 1
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert redis.standing_failure() is None and not redis.stamped()


@pytest.mark.asyncio
async def test_the_real_verifyx_cut_off_on_a_short_budget_keeps_todays_cycle_without_verifyx():
    """The real VerifyXCheck, started with its minimum left and cut off by its budget (`_verifyx_within` None)."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, 301, verifyx_skipped_for_standing_probe_failure=True)
    verifyx_module = sys.modules[VerifyXCheck.__module__]
    cut_off = AsyncMock(return_value=None)
    with (
        probe_settings(),
        renter_path(),
        patch.object(verifyx_module, "_verifyx_within", cut_off),
        patch.object(verifyx_module, "_reap_stale_runs", AsyncMock()),
        patch.object(verifyx_module, "_keep_ema_copy", AsyncMock()),
        patch.object(verifyx_module, "_mark_unseeded", AsyncMock()),
    ):
        result = await RentalProbeCheck().run(ctx)
    assert cut_off.await_count == 1  # VerifyX itself ran and ran out of its budget
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert not redis.stamped()


@pytest.mark.asyncio
async def test_a_renters_create_before_a_deferred_proof_ends_the_run_as_the_pipeline_would():
    """Review PRR_kwDOMRv4ws8AAAABcnMdQw: the pipeline runs RentedMidCycleCheck before VerifyX and the all-cards run;
    the deferred run does too, so neither starts beside a renter's starting pod."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(
        ctx, 600, verifyx_skipped_for_standing_probe_failure=True, allcards_not_proven=True
    )

    async def verifyx_then_a_rent(self, ctx):
        redis.pending_pods.append({"pod_id": "renter-pod", PENDING_RENTER_CREATE: True})
        return await verifyx_run(self, ctx)

    verifyx_run = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx_then_a_rent, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert len(verifyx_run.contexts) == 1 and allcards.contexts == []
    assert result.passed is False and result.event.reason_code == TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason
    reasons = [event.reason_code for event in result.extra_events]
    assert reasons == [Msg.PROBE_OK.reason, VerifyXMessages.VERIFY_SUCCESS.reason]
    assert not redis.stamped()


@pytest.mark.asyncio
async def test_the_deferred_verifyx_starts_only_after_a_late_teardown_removes_the_probe_container():
    """coord c2423: the probe's teardown runs in the background after the verdict; VerifyX on the same GPUs waits for
    the container's removal (no sleep), and that wait is task time like any other."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, 600, verifyx_skipped_for_standing_probe_failure=True)
    gate, order = asyncio.Event(), []
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS, order=order)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    asyncio.get_running_loop().call_later(0.2, gate.set)
    with (
        probe_settings(),
        renter_path(),
        deferred_proofs(verifyx, allcards),
        patch.object(module, "_teardown_passed_probe", _teardown_that_ends_on(gate, order)),
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert order == ["container removed", "gpu.validate.verifyx"]
    assert module._TEARDOWN_OF_EXECUTOR == {}


@pytest.mark.asyncio
async def test_a_teardown_past_the_time_beyond_verifyx_keeps_todays_cycle_without_verifyx():
    """The wait spends only the time beyond VerifyX's 300 s; a container still up then means no deferred proof."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, 300.5, verifyx_skipped_for_standing_probe_failure=True)
    gate, order = asyncio.Event(), []
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS, order=order)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with (
        probe_settings(),
        renter_path(),
        deferred_proofs(verifyx, allcards),
        patch.object(module, "_teardown_passed_probe", _teardown_that_ends_on(gate, order)),
    ):
        started = time.monotonic()
        result = await RentalProbeCheck().run(ctx)
        waited = time.monotonic() - started
        gate.set()
        await teardowns_after_verdict()
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert verifyx.contexts == [] and waited < 5
    assert order == ["container removed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", [False, None])
async def test_a_teardown_that_did_not_remove_the_container_keeps_todays_cycle_without_verifyx(removed):
    """False: the teardown step failed (the pass stamp is cleared); None: no teardown was started for the node."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, 600, verifyx_skipped_for_standing_probe_failure=True)
    gate, order = asyncio.Event(), []
    gate.set()
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    teardown = (
        patch.object(module, "_teardown_passed_probe", _teardown_that_ends_on(gate, order, removed=False))
        if removed is False
        else patch.object(module, "_teardown_after_verdict", lambda ctx, outcome: None)
    )
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards), teardown:
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert verifyx.contexts == []


@pytest.mark.asyncio
async def test_a_probe_that_did_not_run_defers_nothing():
    """A skipped or inconclusive probe also returns passed=True, without the idle-check mark: no deferred proof runs."""
    ctx, docker, _ = make_probe_context(redis=FakeRedis(failed_step=STEP_GPU_COUNT))
    ctx = _with_seconds_left(ctx, 600, verifyx_skipped_for_standing_probe_failure=True)
    skipped = CheckResult(
        passed=True, event=render_message(Msg.PROBE_OK, ctx=ctx, check_id=RentalProbeCheck.check_id), updates={}
    )
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with (
        deferred_proofs(verifyx, allcards),
        patch.object(RentalProbeCheck, "_probe_and_judge", AsyncMock(return_value=skipped)),
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason and verifyx.contexts == []


@pytest.mark.asyncio
async def test_the_all_cards_run_does_not_start_when_verifyx_left_too_little_time_for_it():
    """Review 4807968645: VerifyX may spend all the time it reserved; the all-cards run (two capped 120 s runs per wave
    of 8 cards and the kill between them, plus the margin) would then be cut off by the task's cancel and the wave
    would end with no result at all."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(
        ctx, 400, verifyx_skipped_for_standing_probe_failure=True, allcards_not_proven=True
    )
    # VerifyX takes 250 s: 150 s left, under the 440 s an 8-card run's worst case needs
    verifyx = _deferred_check(
        "gpu.validate.verifyx",
        VerifyXMessages.VERIFY_SUCCESS,
        updates={"started_at_monotonic": ctx.started_at_monotonic - 250},
        state={"specs": {"gpu": {"count": 8}}},
    )
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert len(verifyx.contexts) == 1 and allcards.contexts == []
    # review PRR_kwDOMRv4ws8AAAABcnMdQw (non-blocking): VerifyX ran and passed, so the cycle names only the all-cards run
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_ALLCARDS.reason
    reasons = [event.reason_code for event in result.extra_events]
    assert reasons == [Msg.PROBE_OK.reason, VerifyXMessages.VERIFY_SUCCESS.reason]
    assert result.updates["score"] == 0.0 and result.updates["job_score"] == 0.0
    assert result.updates["state"].specs == {"gpu": {"count": 8}}  # VerifyX's specs are published
    assert not redis.stamped()


@pytest.mark.asyncio
@pytest.mark.parametrize(("seconds_left", "starts"), [(299, False), (301, True), (360, True)])
async def test_the_deferred_verifyx_starts_with_its_own_minimum_left(seconds_left, starts):
    """QA on 70265043 (Scenario 1): the ticket's case is a probe passing with ~6 min left (360 s). Requiring VerifyX's
    600 s cap to fit kept that node out of the wave; it starts with its own 240 s minimum plus the 60 s margin, as in
    the pipeline. A run its budget cuts is killed and keeps today's result (the real-VerifyX cut-off test)."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, seconds_left, verifyx_skipped_for_standing_probe_failure=True)
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert (len(verifyx.contexts) == 1) is starts
    assert result.passed is starts
    if not starts:
        assert result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(("seconds_left", "starts"), [(430, False), (445, True)])
async def test_the_all_cards_run_starts_only_when_its_single_card_matmul_fits_too(seconds_left, starts):
    """Review on b65bbc0a: CapabilityCheck runs the single-card matmul after the all-cards run, so its 120 s cap and
    kill count too: one wave needs 2 x 120 + 10 + 120 + 10 + 60 margin = 440 s. 430 s fit the all-cards run alone."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(ctx, seconds_left, allcards_not_proven=True)
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS)
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert (len(allcards.contexts) == 1) is starts
    assert result.passed is starts


@pytest.mark.asyncio
async def test_a_deferred_all_cards_failure_publishes_the_specs_verifyx_measured_before_it():
    """QA on f31938d8 (Scenario 3, ordinary failure): VerifyX passed with a fresh RAM reading, then the all-cards run
    failed. The pipeline publishes VerifyX's specs with that failure; the deferred run sent the earlier RAM."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(
        ctx, 700, verifyx_skipped_for_standing_probe_failure=True, allcards_not_proven=True
    )
    fresh = {**(ctx.state.specs or {}), "ram": {"total": 80000000}}
    verifyx = _deferred_check("gpu.validate.verifyx", VerifyXMessages.VERIFY_SUCCESS, state={"specs": fresh})
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_FAILED, passed=False)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert allcards.contexts[0].state.specs == fresh
    assert result.passed is False and result.event.reason_code == CapabilityMessages.VERIFY_FAILED.reason
    assert result.updates["state"].specs == fresh
    assert not redis.stamped()


@pytest.mark.asyncio
async def test_a_deferred_proof_that_skips_again_keeps_todays_cycle_without_a_verdict():
    """VerifyX skipped again (its proof write failed, so the standing failure still reads): nothing is stamped."""
    redis = FakeRedis(failed_step=STEP_GPU_COUNT)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx = _with_seconds_left(
        ctx, 600, verifyx_skipped_for_standing_probe_failure=True, allcards_not_proven=True
    )
    verifyx = _deferred_check(
        "gpu.validate.verifyx",
        VerifyXMessages.STANDING_PROBE_FAILURE_SKIPPED,
        state={"verifyx_skipped_for_standing_probe_failure": True},
    )
    allcards = _deferred_check("gpu.validate.capability", CapabilityMessages.VERIFY_OK)
    with probe_settings(), renter_path(), deferred_proofs(verifyx, allcards):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert allcards.contexts == [] and not redis.stamped()


@pytest.mark.asyncio
async def test_a_standing_failure_holds_through_cycles_without_a_verdict_until_a_probe_passes():
    """The failure is carried by every cycle that reaches no verdict and never lapses on its own: a broken
    node relisted without a clean probe fails a renter's pod first."""
    redis = FakeRedis()
    ctx, docker, _ = make_probe_context(redis=redis)
    with refused_ssh_attempts():
        assert (await RentalProbeCheck().run(ctx)).passed is False
    assert redis.standing_failure() == STEP_SSHD_LISTEN

    for _ in range(3):
        ctx, docker, _ = make_probe_context(redis=redis, image_present=False)
        with probe_settings(deadline=1):
            result = await RentalProbeCheck().run(ctx)
        assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
        assert result.event.what_we_saw["standing_failure"] is True
        assert redis.standing_failure() == STEP_SSHD_LISTEN

    # no time lifts it
    redis.age_past_every_lifetime()
    assert redis.standing_failure() == STEP_SSHD_LISTEN

    # only a probe that passes clears it
    ctx, docker, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert redis.standing_failure() is None


@pytest.mark.asyncio
async def test_the_probe_holds_the_create_lock_from_the_idleness_re_read_until_its_create_returns():
    """Regression (review): a renter's create can start after the idleness re-read, and the probe's create
    then sweeps the renter's `pod_*` container (its active_container_names is empty). The probe takes the
    per-executor create lock a renter's create holds around create_container, re-reads idleness under it,
    and releases it as soon as its own create returns, before the sshd wait and the teardown."""
    events: list[str] = []

    class RecordingDocker(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            events.append("create")
            return await super().create_container(payload, executor_info, keypair, private_key)

        async def delete_container(self, payload, executor_info, keypair, private_key):
            events.append("delete")
            return await super().delete_container(payload, executor_info, keypair, private_key)

    class RecordingRedis(FakeRedis):
        async def renting_in_progress(self, miner_hotkey, executor_id, pod_id=None):
            events.append("idleness re-read")
            return await super().renting_in_progress(miner_hotkey, executor_id, pod_id)

    redis = RecordingRedis()
    redis.create_lock_events = events
    ctx, docker, _ = make_probe_context(docker=RecordingDocker(), redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
        await teardowns_after_verdict()
    assert result.event.reason_code == Msg.PROBE_OK.reason
    assert events == ["acquired", "idleness re-read", "create", "released", "delete"]


@pytest.mark.asyncio
async def test_a_renters_create_holding_the_lock_skips_the_probe_without_waiting():
    """Regression (review): the probe waits for a renter's create, or runs beside it."""
    ctx, docker, redis = make_probe_context(
        redis=FakeRedis(create_lock_held_by_renter=True, failed_step=STEP_SSHD_LISTEN)
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "a rent is being created on the node"
    assert docker.create_calls == [] and redis.create_lock_events == []
    # a renter has the node: the standing failure is not applied (and not cleared)
    assert result.updates == {} and redis.standing_failure() == STEP_SSHD_LISTEN


@pytest.mark.asyncio
async def test_an_idleness_re_read_that_overruns_its_budget_gives_the_lock_back_without_a_create():
    """Regression (self-review): the lock's TTL covers the re-read budget plus the create deadline; a slow
    backend read under the lock would let the TTL lapse under the create, and the probe's sweep run after
    a renter acquired the lock."""
    ctx, docker, redis = make_probe_context()
    with (
        probe_settings(),
        renter_path(),
        patch.object(module, "_IDLENESS_REREAD_BUDGET_SECONDS", -1.0),  # any re-read overruns it
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "the idleness re-read overran its budget"
    assert docker.create_calls == [] and redis.create_lock_events == ["acquired", "released"]


@pytest.mark.asyncio
async def test_a_create_lock_that_cannot_be_taken_is_no_verdict():
    ctx, docker, _ = make_probe_context(redis=FakeRedis(create_lock_broken=True))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "could not take the node's create lock"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_the_create_lock_is_released_when_the_create_is_cut_short():
    """Regression: the create's deadline, a raise or the cycle's cancellation leaves the lock held until
    its TTL, and a renter's create waits that long."""

    class RaisingDocker(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            raise RuntimeError("redis down")

    ctx, _, redis = make_probe_context(docker=RaisingDocker())
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert redis.create_lock_events == ["acquired", "released"]

    class HangingDocker(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            await asyncio.sleep(30)

    ctx, _, redis = make_probe_context(docker=HangingDocker())
    with probe_settings(), renter_path():
        task = asyncio.ensure_future(RentalProbeCheck().run(ctx))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert redis.create_lock_events == ["acquired", "released"]


@pytest.mark.asyncio
async def test_success_records_every_step_tears_down_and_stamps_the_interval():
    """Regression: a passing probe leaves its container on the node or its pending-pod mark in Redis (the
    probe then skips the node as busy for up to 30 min), or forgets the stamp and rents again next cycle."""
    ctx, docker, redis = make_probe_context()
    with probe_settings(), renter_path() as seen:
        result = await RentalProbeCheck().run(ctx)
        # the pass is recorded first; the teardown runs after the verdict
        assert redis.stamped() and not docker.delete_calls and not redis.removed_pending
        await teardowns_after_verdict()

    assert result.passed and result.event.reason_code == Msg.PROBE_OK.reason
    what = result.event.what_we_saw
    assert [step["step"] for step in what["probe_steps"]] == [
        STEP_CONTAINER_START,
        STEP_SSHD_LISTEN,
        STEP_SSH_LOGIN,
        STEP_GPU_COUNT,
    ]
    assert all(step["ok"] for step in what["probe_steps"])
    assert what["ssh_port"] == 30002
    # the renter's view: the public address and the mapped port, root with the probe key only
    assert seen["tcp"] == (EXECUTOR.address, 30002)
    assert seen["ssh"]["port"] == 30002 and seen["ssh"]["username"] == "root"
    assert len(docker.delete_calls) == 1
    delete_payload: ContainerDeleteRequest = docker.delete_calls[0][0]
    assert (
        delete_payload.container_name == "pod_pod" and delete_payload.local_volume == "volume_pod"
    )
    assert redis.stamped()
    assert redis.expiries[f"rental_probe_ok:{EXECUTOR.uuid}"] == module._REDIS_STAMP_TTL_SECONDS
    probe_pod_id = docker.create_calls[0][0].pod_id
    assert redis.removed_pending == [(MINER, EXECUTOR.uuid, probe_pod_id)]
    assert not redis.probe_records()  # the container is gone, so is the record
    assert result.updates == {"idle_check_passed": True}  # DAH-6784: the full check ran and passed


@pytest.mark.asyncio
async def test_create_payload_is_what_a_renter_gets():
    """Regression: the probe hands create_container the external ports as internal ones (a NAT'd node then
    binds the wrong host port), omits the probe key, or forgets ships_sshd so the validator bootstraps a
    second sshd into an image that runs its own."""
    ctx, docker, _ = make_probe_context()
    with probe_settings(), renter_path() as seen:
        await RentalProbeCheck().run(ctx)

    payload, executor_info, keypair, private_key = docker.create_calls[0]
    assert isinstance(payload, ContainerCreateRequest)
    assert executor_info is ctx.executor and keypair is ctx.config.validator_keypair
    assert private_key == ctx.executor_ssh_private_key_encrypted
    assert payload.docker_image == IMAGE.image_ref
    assert payload.gpu_uuids == ["GPU-aaaa", "GPU-bbbb"]
    # the backend's whole-node limit (64 GiB less the 8 GiB reserve), so create_container never takes
    # the no-memory-limit path that reads the host's /dev/nvidia* count
    assert payload.memory_gb == 56
    assert (
        payload.ships_sshd is True and payload.is_sysbox is True and payload.enable_jupyter is False
    )
    assert [(p.internal_port, p.external_port) for p in payload.available_ports] == PORT_PAIRS
    assert payload.pod_mapping == [] and payload.active_container_names == []
    assert len(payload.user_public_keys) == 1 and payload.user_public_keys[0].startswith(
        "ssh-ed25519 "
    )
    # the key injected into the container is the one the login step then authenticates with
    login_key = seen["ssh"]["client_keys"][0]
    assert (
        login_key.export_public_key().decode().split()[:2]
        == payload.user_public_keys[0].split()[:2]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "at_cycle_start, under_the_lock, expected",
    [
        pytest.param([], [], [], id="none-retained"),
        pytest.param(["a"], ["a"], ["volume_a"], id="attached"),
        pytest.param(["a"], [], ["volume_a"], id="already-dangling"),
        pytest.param([], ["b"], ["volume_b"], id="newly-retained"),
    ],
)
async def test_the_probe_create_keeps_every_retained_pod_volume(at_cycle_start, under_the_lock, expected):
    """Regression: the probe's create sent no active volumes, so its stale-volume sweep removed a
    volume_<pod_id> the backend keeps after its container was reaped (a stopped renter's disk)."""
    snapshot = rented_data().model_copy(update={"retained_volume_pod_ids": at_cycle_start})
    fresh = rented_data().model_copy(update={"retained_volume_pod_ids": under_the_lock})
    ctx, docker, _ = make_probe_context(rented=snapshot, rented_now=fresh)
    with probe_settings(), renter_path():
        await RentalProbeCheck().run(ctx)

    assert sorted(docker.create_calls[0][0].active_volume_names) == expected


def test_no_ram_total_in_the_specs_sends_no_memory_limit():
    ctx, _, _ = make_probe_context()
    no_ram = ctx.model_copy(update={"state": replace(ctx.state, specs={})})
    assert module._probe_memory_gb(no_ram) is None


@pytest.mark.asyncio
async def test_container_start_failure_on_the_host_zeroes_the_score_and_clears_verified():
    """Regression: the node that broke 6 renter pods (DAH-3432) keeps score 1.0 and stays listed because
    the probe's verdict never reaches the score or the verified job."""
    docker = FakeDocker(create_result=create_failed("docker_run"))
    ctx, docker, redis = make_probe_context(docker=docker)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.PROBE_FAILED.reason
    assert result.event.what_we_saw["failed_step"] == STEP_CONTAINER_START
    assert result.event.what_we_saw["create_step"] == "docker_run"
    assert "create step: docker_run" in result.event.remediation
    assert result.updates["score"] == 0.0 and result.updates["job_score"] == 0.0
    assert result.updates["clear_verified_job_info"] is True
    evidence = updates_with_clear_verified_job_evidence(result, RentalProbeCheck.check_id)[
        "clear_verified_job_evidence"
    ]
    assert evidence["reason_code"] == "RENTAL_PROBE_FAILED"
    assert evidence["check_id"] == "executor.validate.rental_probe"
    assert evidence["failed_step"] == STEP_CONTAINER_START
    # nothing was created, so nothing to delete; the pending mark create_container set is cleared
    assert docker.delete_calls == []
    assert len(redis.removed_pending) == 1
    assert not redis.stamped()


@pytest.mark.asyncio
async def test_a_create_that_fails_after_docker_run_still_removes_the_container_by_name():
    """Regression: create_container fails at add_public_keys, set_environment or finalize; its own
    `cleanup_failed_container_creation` is best effort (a failed `docker rm` is logged and swallowed), and
    the settle sees no ContainerCreated and returns early, so a `pod_<id>` that cleanup missed keeps running
    on the node with the GPUs and the verified ports until the stale sweep."""
    for step in ("add_public_keys", "set_environment", "finalize"):
        ctx, docker, redis = make_probe_context(
            docker=FakeDocker(create_result=create_failed(step))
        )
        with probe_settings(), renter_path():
            result = await RentalProbeCheck().run(ctx)

        assert result.passed is False, step
        assert result.event.what_we_saw["failed_step"] == STEP_CONTAINER_START
        assert result.event.what_we_saw["create_step"] == step
        probe_pod_id = docker.create_calls[0][0].pod_id
        shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
        assert any(f"docker rm -fv pod_{probe_pod_id}" in cmd for cmd in shell_commands), step
        assert any(f"volume_{probe_pod_id}" in cmd for cmd in shell_commands), step
        assert docker.delete_calls == []
        assert redis.removed_rented == [f"pod_{probe_pod_id}"]
        teardown = next(
            s for s in result.event.what_we_saw["probe_steps"] if s["step"] == STEP_TEARDOWN
        )
        assert teardown["ok"] is True
        assert (
            teardown["detail"]
            == f"create ended at {step}; docker rm by name over the validation shell left nothing"
        )


@pytest.mark.asyncio
async def test_a_create_that_raises_still_removes_the_container_by_name():
    """Regression: create_container ends in a raise instead of a FailedContainerRequest (a BaseException that
    is not a cancel, a bug in its handler) after it may have started `pod_<id>`; the probe reaches no verdict
    and nothing removes the container."""
    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=RuntimeError("unexpected"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "create_container raised"
    probe_pod_id = docker.create_calls[0][0].pod_id
    shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
    assert any(f"docker rm -fv pod_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert any(f"volume_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert redis.removed_rented == [f"pod_{probe_pod_id}"]
    assert redis.removed_pending == [(MINER, EXECUTOR.uuid, probe_pod_id)]


@pytest.mark.asyncio
async def test_a_create_that_cannot_open_its_ssh_session_is_inconclusive():
    # Regression: a failed `ssh_connect` zeroed nodes that took renters' pods the same day
    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=create_failed("ssh_connect"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert not redis.stamped() and redis.standing_failure() is None


@pytest.mark.asyncio
async def test_a_registry_that_does_not_answer_the_probe_image_is_inconclusive():
    # Review on lium-io#2627: a Docker Hub 429 on the probe's image ask zeroed a healthy node
    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=create_failed("registry_access_unconfirmed"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert not redis.stamped() and redis.standing_failure() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["rental_egress", "docker_run"])
async def test_a_create_refused_for_missing_rental_egress_rules_leaves_no_standing_failure(step):
    """Regression (stand 2544-04, 2544-25 for the pre-start read-back at docker_run): the refusal only stops new
    rentals until the rules read back; the probe stamped it as a container_start failure, a standing score 0."""
    refused = create_failed(step).model_copy(update={"step_detail": RULES_MISSING_STEP_DETAIL})
    ctx, docker, redis = make_probe_context(docker=FakeDocker(create_result=refused))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert not redis.stamped() and redis.standing_failure() is None
    assert result.updates.get("score") != 0.0
    assert len(redis.removed_pending) == 1


@pytest.mark.asyncio
async def test_any_other_failure_at_the_rental_egress_step_still_fails_the_probe():
    """Regression (review): the rental network refused at the same step (no rules-missing tag) stays the node's."""
    ctx, docker, redis = make_probe_context(docker=FakeDocker(create_result=create_failed("rental_egress")))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    assert redis.standing_failure() == STEP_CONTAINER_START
    assert result.updates["score"] == 0.0


@pytest.mark.asyncio
async def test_a_node_without_an_ssh_host_key_fails_the_probe():
    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=create_failed("docker_sdk_ssh_host_key"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.reason_code == Msg.PROBE_FAILED.reason
    assert result.updates["score"] == 0.0
    assert "SSH host key" in result.event.remediation
    assert "port range" not in result.event.remediation


@pytest.mark.asyncio
async def test_create_failure_before_the_host_is_not_the_nodes_fault():
    """Regression: a validator-side failure (its Redis lock, its key, the attestation verifier) zeroes an
    honest node's score; or the settle runs `docker rm` on a node the create never reached and reports a
    teardown step for it."""
    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=create_failed("attestation"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.updates == {}
    assert not redis.stamped()
    # the only shell command was the image check before the create; nothing was removed by name
    shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
    assert not any("docker rm" in cmd for cmd in shell_commands)
    assert [s["step"] for s in result.event.what_we_saw["probe_steps"]] == [STEP_CONTAINER_START]

    ctx, docker, redis = make_probe_context(
        docker=FakeDocker(create_result=RuntimeError("redis down"))
    )
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason


@pytest.mark.asyncio
async def test_sshd_never_listening_fails_at_sshd_listen_and_names_the_port():
    """Regression (node 939b3e38): ports mapped, container RUNNING, sshd never reachable, and the provider
    is told nothing about which port to check."""
    ctx, docker, redis = make_probe_context()
    with probe_settings(deadline=1), renter_path(sshd_listens=False):
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    what = result.event.what_we_saw
    assert what["failed_step"] == STEP_SSHD_LISTEN
    listen = next(step for step in what["probe_steps"] if step["step"] == STEP_SSHD_LISTEN)
    assert listen["ok"] is False and "30002" in listen["detail"] and listen["seconds"] >= 1.0
    assert "port 30002" in result.event.remediation and "within 1 s" in result.event.remediation
    assert result.updates["clear_verified_job_info"] is True
    # the container is torn down even though the probe failed
    assert len(docker.delete_calls) == 1
    assert not redis.stamped()


@pytest.mark.asyncio
async def test_login_refused_fails_at_ssh_login():
    """Regression: sshd answers but the injected key is not honoured, and the probe reports the node healthy
    because it only checked the TCP port. Also: a refused key is retried until the deadline, which adds
    the whole deadline to every cycle on a node that cannot pass (authorized_keys is written before sshd
    starts, so a PermissionDenied does not clear itself)."""
    ctx, docker, _ = make_probe_context()
    with (
        probe_settings(deadline=5),
        renter_path(login_error=asyncssh.PermissionDenied("Permission denied")) as seen,
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["failed_step"] == STEP_SSH_LOGIN
    assert (
        "port 30002" in result.event.remediation and "authorized_keys" in result.event.remediation
    )
    assert seen["ssh_attempts"] == 1
    assert len(docker.delete_calls) == 1


@pytest.mark.asyncio
async def test_a_slow_starting_sshd_behind_docker_proxy_passes():
    """Regression: docker-proxy accepts on the published port as soon as the container exists, seconds
    before the image's start.sh runs `service ssh start`. A bare TCP accept ends the sshd_listen wait at
    once, the single login is dropped, and a healthy node scores 0 with failed_step=ssh_login."""
    ctx, docker, redis = make_probe_context()
    with probe_settings(deadline=5), renter_path(sshd_up_after=3) as seen:
        result = await RentalProbeCheck().run(ctx)
        await teardowns_after_verdict()

    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    steps = {step["step"]: step for step in result.event.what_we_saw["probe_steps"]}
    assert steps[STEP_SSHD_LISTEN]["ok"] is True and steps[STEP_SSH_LOGIN]["ok"] is True
    # the banner was waited for: three accepted-then-closed connections, then the fourth answered
    assert seen["tcp_connects"] == 4
    assert seen["ssh_attempts"] == 1
    assert redis.stamped() and len(docker.delete_calls) == 1


@pytest.mark.asyncio
async def test_a_port_that_accepts_but_never_sends_a_banner_fails_at_sshd_listen():
    """Regression: the container runs but sshd inside it never starts. docker-proxy keeps accepting, so the
    probe blames ssh_login and the provider is told to check authorized_keys instead of sshd."""
    ctx, docker, _ = make_probe_context()
    with probe_settings(deadline=1), renter_path(sshd_up_after=None) as seen:
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    what = result.event.what_we_saw
    assert what["failed_step"] == STEP_SSHD_LISTEN
    listen = next(step for step in what["probe_steps"] if step["step"] == STEP_SSHD_LISTEN)
    assert listen["ok"] is False and "no SSH banner" in listen["detail"]
    assert listen["seconds"] >= 1.0 and seen["tcp_connects"] > 1
    assert seen["ssh_attempts"] == 0
    assert "sshd did not answer on port 30002" in result.event.remediation
    assert len(docker.delete_calls) == 1


@pytest.mark.asyncio
async def test_a_dropped_first_login_is_retried_until_the_deadline():
    """Regression: sshd's banner is up but the first connection is dropped (sshd still forking, MaxStartups)
    and a single connect attempt zeroes the node; or the retries never stop and the probe outlives the
    deadline it told the provider about."""
    ctx, docker, _ = make_probe_context()
    dropped = asyncssh.ConnectionLost("Connection lost")
    with probe_settings(deadline=5), renter_path(login_error=[dropped, dropped, None]) as seen:
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert seen["ssh_attempts"] == 3
    login = next(
        step for step in result.event.what_we_saw["probe_steps"] if step["step"] == STEP_SSH_LOGIN
    )
    assert login["ok"] is True and login["detail"] == "connected on attempt 3"

    ctx, docker, _ = make_probe_context()
    with probe_settings(deadline=1), renter_path(login_error=dropped) as seen:
        started = time.perf_counter()
        result = await RentalProbeCheck().run(ctx)
        elapsed = time.perf_counter() - started
    assert result.passed is False and result.event.what_we_saw["failed_step"] == STEP_SSH_LOGIN
    assert seen["ssh_attempts"] > 1 and elapsed < 3
    login = next(
        step for step in result.event.what_we_saw["probe_steps"] if step["step"] == STEP_SSH_LOGIN
    )
    assert login["ok"] is False and f"(attempt {seen['ssh_attempts']})" in login["detail"]
    assert len(docker.delete_calls) == 1


@pytest.mark.asyncio
async def test_gpu_count_mismatch_fails_at_gpu_count():
    """Regression: a node whose container runtime hands the renter one card of two passes because the probe
    only checks that nvidia-smi ran."""
    ctx, docker, _ = make_probe_context()
    one_gpu = "GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-aaaa)\n"
    with probe_settings(), renter_path(smi_stdout=one_gpu):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["failed_step"] == STEP_GPU_COUNT
    gpu = next(
        step for step in result.event.what_we_saw["probe_steps"] if step["step"] == STEP_GPU_COUNT
    )
    assert "expected 2 GPU(s), nvidia-smi -L listed 1" in gpu["detail"]
    assert "the 2 GPU(s)" in result.event.remediation

    ctx, docker, _ = make_probe_context()
    with (
        probe_settings(),
        renter_path(smi_stdout="Failed to initialize NVML: Unknown Error\n", smi_exit=255),
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.what_we_saw["failed_step"] == STEP_GPU_COUNT

    # the session opened but the command could not run: the GPU step's failure, not a refused login
    ctx, docker, _ = make_probe_context()
    with probe_settings(), renter_path(command_error=asyncssh.ChannelOpenError(2, "open failed")):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.what_we_saw["failed_step"] == STEP_GPU_COUNT
    login = next(
        step for step in result.event.what_we_saw["probe_steps"] if step["step"] == STEP_SSH_LOGIN
    )
    assert login["ok"] is True
    assert "the GPU check in the container did not run over the SSH session" in (
        result.event.what_we_saw["probe_steps"][-2]["detail"]
    )

    # review: a timeout names the GPU check as a whole and its limit, not `nvidia-smi -L`
    ctx, docker, _ = make_probe_context()
    with probe_settings(), renter_path(command_error=asyncssh.TimeoutError(None, None, None, None, None, None, "", "")):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.what_we_saw["failed_step"] == STEP_GPU_COUNT
    detail = result.event.what_we_saw["probe_steps"][-2]["detail"]
    assert detail == "the GPU check in the container did not finish within 120 s" and "nvidia-smi -L" not in detail


@pytest.mark.asyncio
async def test_a_node_rented_during_the_probe_is_not_penalised():
    """Regression: a renter's create sweeps the probe container away mid-run (their pod is proof the node
    works) and the probe zeroes the node for its own missing container; or the backend cannot be read
    afterwards and the race is assumed away."""
    ctx, docker, _ = make_probe_context(rented_now=[rented_data(), rented_data(pods=1)])
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "node was rented during the probe"
    assert result.updates == {}
    assert len(docker.create_calls) == 1

    # self-review: a filler's create goes through the same create_container and sweeps pod_<probe> too;
    # its pending mark is gone by the time the probe looks, and a false failure would then stand for the
    # filler's whole run
    ctx, docker, redis = make_probe_context(rented_now=[rented_data(), rented_data(fillers=1)])
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason and result.updates == {}
    assert result.event.what_we_saw["reason"] == "node was given a filler during the probe"
    assert redis.standing_failure() is None
    # ... but a filler is not a renter: a standing failure is carried through it, as at the re-read
    ctx, docker, redis = make_probe_context(
        redis=FakeRedis(failed_step=STEP_GPU_COUNT),
        rented_now=[rented_data(), rented_data(fillers=1)],
    )
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.what_we_saw["standing_failure"] is True

    ctx, docker, _ = make_probe_context(rented_now=[rented_data(), None])
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "could not rule out a rental during the probe"

    # the pending-pod read failing after the probe is the same unknown
    class RedisFailingAfterTheProbe(FakeRedis):
        async def renting_in_progress(self, miner_hotkey, executor_id, pod_id=None):
            if self.removed_pending:  # the probe has settled: this is the post-failure read
                raise ConnectionError("redis down")
            return False

    ctx, docker, _ = make_probe_context(redis=RedisFailingAfterTheProbe())
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "could not rule out a rental during the probe"


@pytest.mark.asyncio
async def test_a_renters_create_running_beside_the_probe_is_not_penalised():
    """Regression: miner_service declines a second create only for the SAME pod id, so a renter's create
    dispatched during the probe runs beside it and sweeps `pod_<probe>` away; the backend may not list
    that pod yet, and only this validator's pending-pod mark shows a rent is being created."""
    ctx, docker, _ = make_probe_context(redis=FakeRedis(renting=[False, True]))
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "node was rented during the probe"
    assert len(docker.create_calls) == 1 and result.updates == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("since_probe_start", [True, False])
async def test_a_renters_create_that_came_and_went_during_the_probe_is_not_penalised(since_probe_start):
    """Review of #2973: a create that removed the probe's container and then failed leaves no pod and no pending
    mark, only the node's create stamp. One from before the probe explains nothing."""
    from services.redis_service import create_started_at_key

    class RedisWithACreateStamp(FakeRedis):
        async def hset(self, key, field, value):  # the probe's record, written as it starts
            await super().hset(key, field, value)
            stamp = time.time() + (0 if since_probe_start else -60)
            self.store[create_started_at_key(MINER, EXECUTOR.uuid)] = str(stamp)

    ctx, _, redis = make_probe_context(redis=RedisWithACreateStamp())
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is since_probe_start
    assert (redis.standing_failure() is None) is since_probe_start
    if since_probe_start:
        assert result.event.what_we_saw["reason"] == "node was rented during the probe"


@pytest.mark.asyncio
async def test_the_cycles_cancellation_mid_create_still_removes_the_container_by_name():
    """Regression: JOB_TIME_OUT cancels the run while create_container is on the host; the CancelledError
    passes every `except Exception`, so nothing removes `pod_<id>` and its volume or clears the pending
    mark, and the container binds the verified ports into the next cycle."""

    class HangingDocker(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            self.create_calls.append((payload, executor_info, keypair, private_key))
            await asyncio.sleep(30)
            return created()

    ctx, docker, redis = make_probe_context(docker=HangingDocker())
    with probe_settings(), renter_path():
        task = asyncio.ensure_future(RentalProbeCheck().run(ctx))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    probe_pod_id = docker.create_calls[0][0].pod_id
    shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
    assert any(f"docker rm -fv pod_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert any(f"volume_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert redis.removed_pending == [(MINER, EXECUTOR.uuid, probe_pod_id)]
    assert redis.removed_rented == [f"pod_{probe_pod_id}"]


@pytest.mark.asyncio
async def test_a_cancel_during_the_teardown_finishes_it_and_still_ends_the_run_cancelled():
    """Regression: a cancel landing while delete_container runs is swallowed, the check returns a verdict
    built from a half-settled outcome (a clean run stamped OK before its teardown failed) and the run ends
    as a normal result past its deadline."""

    class SlowDeleteDocker(FakeDocker):
        delete_finished = False

        async def delete_container(self, payload, executor_info, keypair, private_key):
            self.delete_calls.append((payload, executor_info, keypair, private_key))
            await asyncio.sleep(0.2)
            self.delete_finished = True
            return self.delete_result

    ctx, docker, redis = make_probe_context(docker=SlowDeleteDocker())
    # a failed probe (one card of two): its teardown runs inside the check, a passed one's after the verdict
    one_gpu = "GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-aaaa)\n"
    with probe_settings(), renter_path(smi_stdout=one_gpu):
        task = asyncio.ensure_future(RentalProbeCheck().run(ctx))
        # let the probe reach the teardown, then cancel while delete_container is running
        while not docker.delete_calls:
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # the teardown ran to its end and Redis is clean; no verdict was stamped from a half-settled outcome
    assert docker.delete_finished is True
    assert len(docker.delete_calls) == 1
    assert len(redis.removed_pending) == 1
    assert not redis.stamped()


class _HangingDeleteDocker(FakeDocker):
    """Records whether the probe record was in Redis at create time; delete_container waits on `release`."""

    def __init__(self, redis: FakeRedis):
        super().__init__()
        self.redis = redis
        self.recorded_at_create: bool | None = None
        self.release = asyncio.Event()

    async def create_container(self, payload, executor_info, keypair, private_key, **options):
        self.recorded_at_create = payload.pod_id in self.redis.probe_records()
        self.create_result = created(payload.pod_id)
        return await super().create_container(payload, executor_info, keypair, private_key, **options)

    async def delete_container(self, payload, executor_info, keypair, private_key):
        self.delete_calls.append((payload, executor_info, keypair, private_key))
        await self.release.wait()
        return self.delete_result


def _rm_commands(ctx) -> list[str]:
    return [call.args[0] for call in ctx.ssh.run.call_args_list if "docker" in call.args[0]]


@pytest.mark.asyncio
async def test_a_passed_probe_whose_teardown_dies_mid_delete_is_removed_by_the_next_sweep():
    """Regression: a restart kills a passed probe's teardown mid-delete; the stale sweep keeps the pod_ container
    for good (the backend never knew the probe), and the node's default job refuses to start beside it."""
    redis = FakeRedis()
    docker = _HangingDeleteDocker(redis)
    ctx, _, _ = make_probe_context(docker=docker, redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
        while not docker.delete_calls:
            await asyncio.sleep(0.005)
        for task in list(module._TEARDOWNS_AFTER_VERDICT):
            task.cancel()
        await asyncio.gather(*module._TEARDOWNS_AFTER_VERDICT, return_exceptions=True)
    assert result.passed and docker.recorded_at_create is True
    probe_pod_id = docker.create_calls[0][0].pod_id
    assert redis.probe_records() == {probe_pod_id}

    # a fresh process: only Redis and the host container are left
    module._PROBES_IN_FLIGHT.clear()
    fresh, _, _ = make_probe_context(redis=redis)
    removed = await module.remove_leftover_probe_containers(fresh)

    assert removed == [f"pod_{probe_pod_id}"]
    assert any(f"docker rm -fv pod_{probe_pod_id}" in cmd for cmd in _rm_commands(fresh))
    assert not redis.probe_records() and redis.released_ports == [(EXECUTOR.uuid, probe_pod_id)]


@pytest.mark.asyncio
async def test_the_sweep_never_touches_a_pod_container_without_a_probe_record():
    """Regression: the sweep decides from the host (a name or a label the provider controls) and removes a
    renter's pod_ container."""
    redis = FakeRedis()
    await redis.hset(f"rental_probe_pods:{EXECUTOR.uuid}", "probe-1", MINER)
    module._PROBES_IN_FLIGHT.clear()
    ctx, _, _ = make_probe_context(redis=redis)
    await module.remove_leftover_probe_containers(ctx)
    commands = _rm_commands(ctx)
    assert commands and all("probe-1" in cmd for cmd in commands)
    assert not any("pod_renter" in cmd for cmd in commands)


@pytest.mark.asyncio
async def test_the_sweep_leaves_a_probe_container_whose_teardown_is_still_running():
    """Regression: the sweep removes a probe container while this process's teardown is still deleting it."""
    redis = FakeRedis()
    docker = _HangingDeleteDocker(redis)
    ctx, _, _ = make_probe_context(docker=docker, redis=redis)
    with probe_settings(), renter_path():
        await RentalProbeCheck().run(ctx)
        while not docker.delete_calls:
            await asyncio.sleep(0.005)
        probe_pod_id = docker.create_calls[0][0].pod_id
        sweep, _, _ = make_probe_context(redis=redis)
        assert await module.remove_leftover_probe_containers(sweep) == []
        assert _rm_commands(sweep) == [] and redis.probe_records() == {probe_pod_id}
        docker.release.set()
        await teardowns_after_verdict()
    assert not redis.probe_records()


@pytest.mark.asyncio
async def test_a_record_left_by_a_crash_before_the_create_is_only_cleared():
    """Regression: a record whose container never reached the host stays forever, or makes the sweep fail."""
    redis = FakeRedis()
    await redis.hset(f"rental_probe_pods:{EXECUTOR.uuid}", "never-created", MINER)
    module._PROBES_IN_FLIGHT.clear()
    ctx, _, _ = make_probe_context(redis=redis)
    ctx.ssh.run.side_effect = [
        MagicMock(exit_status=1, stdout="", stderr="Error response from daemon: No such container: pod_never-created"),
        MagicMock(exit_status=1, stdout="", stderr="Error response from daemon: get volume_never-created: no such volume"),
    ]
    removed = await module.remove_leftover_probe_containers(ctx)
    assert removed == ["pod_never-created"] and not redis.probe_records()


def test_docker_rm_exit_one_means_gone_only_with_no_such_container():
    """Regression: `docker rm -f` exit 1 is read as "already gone" while dockerd is down (also exit 1), so a
    leftover container is reported removed."""

    async def run_case(exit_status, stderr):
        ctx, _, redis = make_probe_context()
        ctx.ssh.run.side_effect = [
            MagicMock(exit_status=exit_status, stdout="", stderr=stderr),
            MagicMock(exit_status=0, stdout="volume_x\n", stderr=""),
        ]
        return await module._remove_over_shell(
            ctx, container_name="pod_x", volume_name="volume_x"
        ), redis

    error, redis = asyncio.run(run_case(1, "Error response from daemon: No such container: pod_x"))
    assert error is None and redis.removed_rented == ["pod_x"]
    error, _ = asyncio.run(
        run_case(1, "Cannot connect to the Docker daemon at unix:///var/run/docker.sock")
    )
    assert error is not None and "docker rm exited 1" in error
    error, _ = asyncio.run(run_case(0, ""))
    assert error is None
    # Docker 29 says it in lower case
    error, _ = asyncio.run(run_case(1, "Error response from daemon: no such container: pod_x"))
    assert error is None
    # lio#2704 review: a missing-object line about another container is no proof this one is gone
    for stderr in (
        "Error response from daemon: internal error\nerror: no such object: qa_other",
        "Error response from daemon: No such container: pod_x0",
    ):
        error, _ = asyncio.run(run_case(1, stderr))
        assert error is not None and "docker rm exited 1" in error


def test_a_volume_rm_that_fails_is_a_leftover_not_a_clean_teardown():
    """Regression (review): the volume command's result was ignored, and `DockerCommand.volume_remove` masks
    every failure with `|| true`, so a teardown reported clean while `volume_<id>` stayed on the node."""

    async def run_case(exit_status, stderr):
        ctx, _, _ = make_probe_context()
        ctx.ssh.run.side_effect = [
            MagicMock(exit_status=0, stdout="pod_x\n", stderr=""),
            MagicMock(exit_status=exit_status, stdout="", stderr=stderr),
        ]
        error = await module._remove_over_shell(ctx, container_name="pod_x", volume_name="volume_x")
        return error, [call.args[0] for call in ctx.ssh.run.call_args_list][1]

    error, command = asyncio.run(
        run_case(1, "Error response from daemon: remove volume_x: volume is in use")
    )
    assert error is not None and "docker volume rm exited 1" in error and "in use" in error
    assert command == "/usr/bin/docker volume rm volume_x" and "|| true" not in command
    error, _ = asyncio.run(
        run_case(
            1,
            "Error response from daemon: get volume_x: no such volume\nError: No such volume: volume_x",
        )
    )
    assert error is None
    error, _ = asyncio.run(run_case(0, ""))
    assert error is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rented_now,redis,expected_reason",
    [
        ([rented_data(pods=1)], FakeRedis(), "rented since the cycle started"),
        ([rented_data()], FakeRedis(renting=True), "a rent is being created on the node"),
    ],
)
async def test_the_node_must_be_idle_now_not_at_cycle_start(rented_now, redis, expected_reason):
    """Regression: `ctx.state.rented_data` is the snapshot the cycle started from, minutes before this
    last check runs; a pod rented in between is force-removed by create_container's container sweep."""
    ctx, docker, _ = make_probe_context(rented_now=rented_now, redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == expected_reason
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_unreadable_state_rents_nothing():
    """Regression: a backend or Redis outage is read as "idle, never probed" and the probe rents a
    container on every node every cycle while the outage lasts."""
    ctx, docker, _ = make_probe_context(rented_now=[None])
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "could not confirm the node is idle"
    assert docker.create_calls == []

    module._PROVEN_SEEN.clear()  # a node this process has not read before
    ctx, docker, _ = make_probe_context(redis=FakeRedis(broken=True))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.PROOF_UNREADABLE.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == "skipped: interval state unreadable"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_an_unreadable_pass_record_neither_scores_nor_lists_the_node():
    """Regression (DAH-7044 review): an unreadable pass record was decided as if a pass were on record,
    so the cycle skipped with a pass and a node no probe had passed on could be scored and listed."""
    ctx, docker, _ = make_probe_context(redis=FakeRedis(broken=True))
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.PROOF_UNREADABLE.reason
    assert result.updates == {"score": 0.0, "job_score": 0.0}
    # the backend keeps the stored listing state: no hide of a proven node, no listing of an unproven one
    assert run_availability_errors(False, [result.event]) is None
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_create_that_hangs_is_cut_off_and_its_container_removed_by_name():
    """Regression: a stuck create_container runs until the cycle's outer timeout cancels the task, and the
    cancellation skips every `except Exception`: the pending-pod mark and a half-made `pod_<id>` stay on
    the node."""

    class HangingDocker(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            self.create_calls.append((payload, executor_info, keypair, private_key))
            await asyncio.sleep(30)
            return created()

    ctx, docker, redis = make_probe_context(docker=HangingDocker())
    with (
        probe_settings(),
        renter_path(),
        patch.object(module, "_CREATE_DEADLINE_SECONDS", 0.05),
        patch.object(module, "_MIN_CREATE_DEADLINE_SECONDS", 0),
    ):
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    assert result.event.what_we_saw["failed_step"] == STEP_CONTAINER_START
    assert result.event.what_we_saw["create_step"] == "deadline"
    probe_pod_id = docker.create_calls[0][0].pod_id
    shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
    assert any(f"docker rm -fv pod_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert any(f"volume_{probe_pod_id}" in cmd for cmd in shell_commands)
    assert docker.delete_calls == []
    assert redis.removed_pending == [(MINER, EXECUTOR.uuid, probe_pod_id)]
    assert redis.removed_rented == [f"pod_{probe_pod_id}"]


@pytest.mark.asyncio
async def test_a_create_cut_off_inside_its_rental_egress_step_leaves_no_standing_failure():
    """Regression (stand 2544-07): the rules step stalled past the create's deadline and the probe stamped a
    container_start failure; nothing ran on the container's side, and that step's verdict is the guard's."""
    from services import docker_service

    class StalledInRentalEgress(FakeDocker):
        async def create_container(self, payload, executor_info, keypair, private_key, **_):
            self.create_calls.append((payload, executor_info, keypair, private_key))
            docker_service._PROBE_CREATES_IN_RENTAL_EGRESS.add(payload.pod_id)  # as the create marks it
            await asyncio.sleep(30)
            return created()

    ctx, docker, redis = make_probe_context(docker=StalledInRentalEgress())
    with (
        probe_settings(),
        renter_path(),
        patch.object(module, "_CREATE_DEADLINE_SECONDS", 0.05),
        patch.object(module, "_MIN_CREATE_DEADLINE_SECONDS", 0),
    ):
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert not redis.stamped() and redis.standing_failure() is None
    assert result.updates.get("score") != 0.0
    assert docker_service._PROBE_CREATES_IN_RENTAL_EGRESS == set()


@pytest.mark.asyncio
async def test_teardown_failure_after_a_clean_run_neither_penalises_nor_keeps_the_stamp(caplog):
    """Regression: the container is left on the node binding the verified ports (PortCount then fails the
    next cycle) and the probe keeps a success stamp, so nothing looks at the node again for six hours.
    The teardown runs after the passed verdict; one that does not finish clears the stamp."""
    failed_delete = FailedContainerRequest(
        miner_hotkey=MINER,
        executor_id=EXECUTOR.uuid,
        pod_id="pod",
        msg="Unknown Error delete_container",
        error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
        error_code=FailedContainerErrorCodes.UnknownError,
    )
    ctx, docker, redis = make_probe_context(docker=FakeDocker(delete_result=failed_delete))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
        await teardowns_after_verdict()
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    (warning,) = [r for r in caplog.records if "did not finish; the node is probed again" in r.getMessage()]
    teardown = warning.msg.extra["teardown"]
    assert teardown["ok"] is False and "delete_container" in teardown["detail"]
    # the leftover is removed by name over the validation shell, so no port stays bound until the sweep
    assert "docker rm by name over the validation shell left nothing" in teardown["detail"]
    shell_commands = [call.args[0] for call in ctx.ssh.run.call_args_list]
    assert any("docker rm -fv pod_pod" in cmd for cmd in shell_commands)
    assert redis.removed_rented == ["pod_pod"]
    assert not redis.stamped()
    assert len(redis.removed_pending) == 1


@pytest.mark.asyncio
async def test_missing_image_on_the_node_skips_instead_of_pulling():
    """Regression: the probe pulls a multi-GB image inside the validation cycle on every node that has not
    pre-pulled it."""
    ctx, docker, _ = make_probe_context(image_present=False)
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "default renter image is not pulled on the node"
    assert docker.create_calls == []

    ctx, docker, _ = make_probe_context(images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_an_unreadable_image_list_or_a_create_without_port_22_reaches_no_verdict():
    """Regression: an SSH error on `docker image inspect` is read as "image not pulled" (a skip that hides a
    dead validation shell), or a ContainerCreated with no mapping for port 22 (the validator's own port
    mapping, which always maps 22 first) is blamed on the node as sshd_listen."""
    ctx, docker, _ = make_probe_context()
    ctx.ssh.run.side_effect = asyncssh.ConnectionLost("lost")
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "could not read the node's image list"
    assert docker.create_calls == []

    no_ssh_mapping = created()
    no_ssh_mapping.port_maps = [(8888, 30003)]
    ctx, docker, redis = make_probe_context(docker=FakeDocker(create_result=no_ssh_mapping))
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "create returned no mapping for container port 22"
    assert result.updates == {}
    # the container was still created, so it is still torn down
    assert len(docker.delete_calls) == 1 and not redis.stamped()


@pytest.mark.asyncio
async def test_no_verified_ports_or_no_key_reaches_no_verdict():
    """Regression: create_container is called with no ports (it fails at port_mapping and the node is blamed)
    or with no executor key (it raises)."""
    # no verified pair: generate_portMappings would refuse the create at port_mapping
    ctx, docker, _ = make_probe_context(port_pairs=[])
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason and docker.create_calls == []
    assert result.event.what_we_saw["reason"] == "validator has no verified port for this executor"

    # DAH-3698: one verified pair is enough for the create (the probe runs no Jupyter)
    ctx, docker, _ = make_probe_context(port_pairs=PORT_PAIRS[:1])
    with probe_settings(), renter_path():
        await RentalProbeCheck().run(ctx)
    assert len(docker.create_calls) == 1

    ctx, docker, _ = make_probe_context()
    ctx = ctx.model_copy(update={"executor_ssh_private_key_encrypted": None})
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.INCONCLUSIVE.reason and docker.create_calls == []


def test_every_failed_step_has_a_remediation_that_renders():
    """Regression: a new step is added without provider text, or a template's placeholder goes stale and
    `.format` raises inside the check, turning a verdict into a crashed cycle."""
    for step in (STEP_CONTAINER_START, STEP_SSHD_LISTEN, STEP_SSH_LOGIN, STEP_GPU_COUNT):
        failure = module._Failure(step, "docker_run")
        with probe_settings(deadline=90):
            text = module._remediation(failure, ssh_port=30002, expected_gpus=8)
        assert text and "{" not in text, (step, text)
    with probe_settings(deadline=90):
        assert "port 30002" in module._remediation(
            module._Failure(STEP_SSHD_LISTEN), ssh_port=30002, expected_gpus=1
        )
        assert "the 8 GPU(s)" in module._remediation(
            module._Failure(STEP_GPU_COUNT), ssh_port=None, expected_gpus=8
        )


def test_count_gpus_reads_real_nvidia_smi_output():
    """Regression: the count trips on the UUID lines or on a MIG listing and every node fails gpu_count."""
    mig = (
        "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1111)\n"
        "  MIG 1g.10gb     Device  0: (UUID: MIG-2222)\n"
        "GPU 1: NVIDIA H100 80GB HBM3 (UUID: GPU-3333)\n"
    )
    assert module._count_gpus(mig) == 2
    assert module._count_gpus("Failed to initialize NVML: Unknown Error") == 0


def test_gpu_count_step_fails_a_listing_with_the_right_count_but_a_non_zero_exit():
    """Regression: nvidia-smi lists every advertised GPU and still exits non-zero (a driver error after
    the listing) and the gpu_count step counts it as a pass."""
    ctx, _, _ = make_probe_context()
    two_gpus = "GPU 0: NVIDIA RTX (UUID: GPU-aaaa)\nGPU 1: NVIDIA RTX (UUID: GPU-bbbb)\n"
    smi = MagicMock(stdout=two_gpus, stderr="", exit_status=1)
    outcome = module._ProbeOutcome()
    module._step_gpu_count(ctx, outcome, module._Login(result=smi, command_seconds=0.5))
    assert outcome.failed_step == STEP_GPU_COUNT
    assert outcome.steps[-1].ok is False and "listed 2 (exit 1)" in outcome.steps[-1].detail


def test_the_probe_runs_last_before_scoring_and_never_in_dry_run(monkeypatch):
    """Regression: the probe is placed before the port or rented checks it depends on, or the dry-run
    pipeline (staging, DRY_RUN=true) starts creating containers on providers' nodes."""
    monkeypatch.setattr("core.config.settings.VALIDATOR_LIUMD_MATMUL", "shadow")
    ids = [type(check).__name__ for check in pipeline_factory.PipelineFactory.build_checks()]
    # DAH-5933: the rental verification moved ahead of VerifyX; the probe stays after every GPU check
    assert ids.index("RentalProbeCheck") == ids.index("CachedTemplateVerificationCheck") + 1
    # DAH-5320: only the shadow idle disk write sits between the probe and scoring
    assert ids.index("RentalProbeCheck") == ids.index("IdleDiskWriteCheck") - 1
    # DAH-5462: then VerifyX's cold-sample retry, in the time every other check left
    assert ids.index("IdleDiskWriteCheck") == ids.index("VerifyXColdRetryCheck") - 1
    assert ids.index("VerifyXColdRetryCheck") == ids.index("ScoreCheck") - 2
    assert ids.index("RentalProbeCheck") > ids.index("PortConnectivityCheck")
    assert ids.index("RentalProbeCheck") > ids.index("TenantEnforcementCheck")
    dry = [
        type(check).__name__ for check in pipeline_factory.PipelineFactory.build_dry_run_checks()
    ]
    assert "RentalProbeCheck" not in dry and "IdleDiskWriteCheck" not in dry
    fast = [type(check).__name__ for check in pipeline_factory.PipelineFactory.build_fast_path_checks()]
    # the rental egress guard sits between ScoreCheck and FinalizeCheck (DAH-6442), in the run and at completion
    # (DAH-6855)
    score = fast.index("ScoreCheck")
    assert fast[score - 4 : score] == [
        "RentalProbeCheck",
        "IdleDiskWriteCheck",
        "VerifyXColdRetryCheck",
        "LiumdVerifyCheck",
    ]


@pytest.mark.asyncio
async def test_pipeline_carries_the_failed_step_to_the_reset_evidence():
    """Regression: the reset the backend receives says DEFAULT with no check name, so the penalty row and the
    portal cannot show which step of the rental failed (the DAH-3386 contract)."""
    ctx, _, _ = make_probe_context()

    class Sink:
        async def emit(self, event):  # pragma: no cover
            pass

    with refused_ssh_attempts():
        ok, events, last_ctx = await Pipeline([RentalProbeCheck()], sink=Sink()).run(ctx)
    assert ok is False
    assert last_ctx.clear_verified_job_info is True
    assert last_ctx.clear_verified_job_evidence["reason_code"] == "RENTAL_PROBE_FAILED"
    assert last_ctx.clear_verified_job_evidence["failed_step"] == STEP_SSHD_LISTEN
    assert last_ctx.clear_verified_job_unrented_only is True
    assert "unrented_only" not in last_ctx.clear_verified_job_evidence
    assert last_ctx.score == 0.0 and last_ctx.job_score == 0.0
    # the pipeline writes its own per-check `steps` summary onto the last event; the probe's records must
    # survive it under their own key, since this event is what the portal shows the provider
    assert events[-1].what_we_saw["steps_failed"] == RentalProbeCheck.check_id
    assert set(events[-1].what_we_saw["steps"]) == {RentalProbeCheck.check_id}
    assert [step["step"] for step in events[-1].what_we_saw["probe_steps"]] == [
        STEP_CONTAINER_START,
        STEP_SSHD_LISTEN,
        STEP_TEARDOWN,
    ]


@pytest.mark.asyncio
async def test_the_real_redis_service_accepts_the_stamps_lifetime():
    """Regression (self-review): FakeRedis.set took an `ex` the real `RedisService.set` did not, so both
    stamps raised TypeError in production, swallowed by their `except Exception`: no interval stamp (a
    container per idle node per cycle) and no standing failure."""
    from services.redis_service import RedisService

    class RecordingRedis:
        calls: list[tuple] = []

        async def set(self, key, value, ex=None, nx=False):
            self.calls.append((key, value, ex))
            return True

    service = RedisService()  # builds pools from settings; nothing connects until a command runs
    service.redis = RecordingRedis()
    await service.set("rental_probe_ok:x", "1.0", ex=module._REDIS_STAMP_TTL_SECONDS)
    await service.set("plain", "v")
    assert RecordingRedis.calls == [
        ("rental_probe_ok:x", "1.0", module._REDIS_STAMP_TTL_SECONDS),
        ("plain", "v", None),
    ]


EGRESS_OK = "lium_egress dns=ok\nlium_egress tool=curl http=200\n"
EGRESS_DNS_FAIL = "lium_egress dns=fail\n"
EGRESS_NO_ANSWER = (
    "lium_egress dns=ok\nlium_egress tool=curl http=000\n"
    "curl: (28) Failed to connect to pypi.org port 443 after 10001 ms: Timeout was reached\n"
)


def _steps(result) -> dict[str, dict]:
    return {record["step"]: record for record in result.event.what_we_saw["probe_steps"]}


@pytest.mark.asyncio
async def test_egress_step_runs_the_script_inside_the_renter_container_and_passes_on_an_http_answer():
    """Regression: the egress script runs on the host instead of in the renter's container over its SSH
    session, so a pod network that drops the pod's traffic (ticket-0361) still passes."""
    ctx, _, _ = make_probe_context()
    with probe_settings(egress_check=True), renter_path(egress_stdout=EGRESS_OK) as seen:
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.PROBE_OK.reason
    assert _steps(result)[STEP_EGRESS]["ok"] is True
    egress_command = seen["conn"].commands[1]
    assert egress_command.startswith("sh -c ") and "getent hosts" in egress_command
    assert "p pypi pypi.org " in egress_command  # the shared probe, over pypi only
    # headers of a 325-byte file, not the 46 MB index (self-review)
    assert "https://pypi.org/robots.txt" in egress_command and "/simple" not in egress_command
    assert len(seen["conn"].commands) == 2


@pytest.mark.asyncio
async def test_a_transient_egress_miss_is_re_run_and_the_re_run_decides():
    """Regression (self-review): once enforcement is on, one DNS or HTTP miss in the renter container
    fails the probe and stamps a standing failure; there is no second reading."""
    redis = FakeRedis()
    ctx, _, _ = make_probe_context(redis=redis)
    with (
        probe_settings(egress_check=True),
        renter_path(egress_stdout=[EGRESS_NO_ANSWER, EGRESS_OK]) as seen,
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.PROBE_OK.reason
    assert _steps(result)[STEP_EGRESS]["ok"] is True
    assert [c.startswith("sh -c ") for c in seen["conn"].commands] == [False, True, True]
    assert redis.standing_failure() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("egress_stdout", [EGRESS_DNS_FAIL, EGRESS_NO_ANSWER])
async def test_egress_failure_fails_the_probe_with_no_outbound_internet_when_enforced(
    egress_stdout,
):
    """Regression: a renter container with no DNS or no route out passes the probe, or fails it under the
    generic RENTAL_PROBE_FAILED instead of the reason the provider's panel explains."""
    redis = FakeRedis()
    ctx, _, _ = make_probe_context(redis=redis)
    with (
        probe_settings(egress_check=True),
        renter_path(egress_stdout=egress_stdout) as seen,
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.reason_code == "NO_OUTBOUND_INTERNET"
    assert result.event.what_we_saw["failed_step"] == STEP_EGRESS
    assert len(seen["conn"].commands) == 3
    assert "(first run: " in _steps(result)[STEP_EGRESS]["detail"]
    assert "FORWARD chain and DNS" in result.event.remediation
    assert result.updates["clear_verified_job_info"] is True
    assert redis.standing_failure() == STEP_EGRESS


@pytest.mark.asyncio
async def test_egress_step_without_a_reading_records_nothing():
    """Regression: an image without curl or wget (no reading) fails the node as if it had no internet."""
    ctx, _, _ = make_probe_context()
    with (
        probe_settings(egress_check=True),
        renter_path(egress_stdout="lium_egress dns=ok\nlium_egress tool=none http=000\n"),
    ):
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.PROBE_OK.reason
    assert STEP_EGRESS not in _steps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "greeting,sshd_up",
    [
        pytest.param(b"Welcome\r\n" + SSH_BANNER, True, id="pre_banner_line_skipped"),
        pytest.param(SSH_BANNER, True, id="identification_line"),
        pytest.param(b"SSH-1.99-OpenSSH_3.9p1\r\n", False, id="ssh_1_99"),
        pytest.param(b"SSH-2.0-OpenSSH_9.6p1", False, id="closed_before_the_line_ended"),
    ],
)
async def test_wait_for_sshd_uses_the_rented_probes_identification_rule(greeting, sshd_up):
    """Regression: the wait read one line with `readline()` and checked a `SSH-2.0` prefix, a looser
    rule than the rented-pod probe's; both now go through ssh_identification.py."""

    def handler(_reader, writer):
        writer.write(greeting)
        writer.close()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        error = await module._wait_for_sshd(
            "127.0.0.1", port, deadline_at=time.monotonic(), deadline_seconds=0.0
        )
    finally:
        server.close()
        await server.wait_closed()

    assert (error is None) is sshd_up, error


@pytest.mark.asyncio
async def test_a_filler_node_is_probed_beside_its_filler():
    """Regression: an idle node running a Lium filler is never probed, so a node whose renter
    container cannot start is only found by the renter who preempts the filler."""
    fillers = rented_data(fillers=1)
    ctx, docker, redis = make_probe_context(rented=fillers, rented_now=fillers)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.PROBE_OK.reason
    assert docker.create_options == [{"beside_fillers": True, "synthetic_probe": True}]
    assert redis.stamped()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "reason"),
    [
        # DAH-5244 review: the port check kept its memory instead of a container on a Docker root whose sync
        # stalls; a probe create on the same root waited in that sync and failed the filler node at container_start
        ({"port_check_deferred": True}, "port check deferred for disk pressure"),
        # RentalNetworkCheck hid the node and the cycle runs on to scoring: the probe's create would be refused
        ({"rental_network_usable": False}, "lium-rentals network not usable for a rental"),
    ],
)
async def test_a_cycle_the_probe_create_cannot_use_rents_nothing(state, reason):
    fillers = rented_data(fillers=1)
    ctx, docker, redis = make_probe_context(rented=fillers, rented_now=fillers, **state)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == reason
    assert docker.create_calls == [] and not redis.stamped()


@pytest.mark.asyncio
# deferred: review of lio#2622 at 15fbbf8, the port deferral was read first and carried the unproven hold
@pytest.mark.parametrize("deferred", [False, True])
async def test_an_unusable_network_on_an_unproven_node_is_a_skip_that_keeps_its_score(deferred):
    """Stand 2529-07 (lio#2529 at ee5c29e): the network skip took the unproven hold, zeroing the score that
    RentalNetworkCheck keeps (it already hides the node) and adding a second hold."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_probe_context(redis=redis, rental_network_usable=False, port_check_deferred=deferred)
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "lium-rentals network not usable for a rental"
    assert not result.updates and result.extra_events == []
    assert docker.create_calls == [] and not redis.stamped()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usable", "failed_step", "defers"),
    [
        (False, None, False),  # the probe skips with the score kept, so VerifyX and the all-cards proof judge
        (True, None, True),  # the probe runs for the unproven node: they leave it the cycle's time
        (False, STEP_SSH_LOGIN, True),  # a failed probe step stands whatever the network: still deferred
    ],
)
async def test_an_unproven_node_on_an_unusable_network_is_judged_by_verifyx(usable, failed_step, defers):
    """Follow-up of lio#2529: VerifyX deferred to a probe that the network hold skips, and the probe check then turned
    that skip into CYCLE_WITHOUT_VERIFYX, zeroing an unproven node whose stored VerifyX figure was usable."""
    redis = FakeRedis(last_ok=None, failed_step=failed_step)
    ctx, _, _ = make_probe_context(redis=redis, rental_network_usable=usable)
    with probe_settings():
        assert await module.has_standing_failure(ctx) is defers
        if not defers:
            result = await RentalProbeCheck().run(ctx)  # VerifyX ran, so no skip flag is set
            assert result.passed and result.event.reason_code == Msg.SKIPPED.reason


@pytest.mark.asyncio
async def test_a_probe_on_a_node_without_a_filler_creates_with_beside_fillers_off():
    ctx, docker, _ = make_probe_context()
    with probe_settings(), renter_path():
        await RentalProbeCheck().run(ctx)

    assert docker.create_options == [{"beside_fillers": False, "synthetic_probe": True}]


@pytest.mark.asyncio
async def test_a_failure_beside_the_filler_it_started_with_fails_the_node():
    """Regression: the filler the probe ran beside is still listed afterwards and is read as one
    given during the probe, so a broken filler node is never failed."""
    fillers = rented_data(fillers=1)
    ctx, docker, redis = make_probe_context(rented=fillers, rented_now=[fillers, fillers])
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.PROBE_FAILED.reason
    assert redis.standing_failure() == STEP_SSHD_LISTEN


@pytest.mark.asyncio
async def test_a_filler_given_during_a_probe_beside_another_is_no_verdict():
    """Regression: a filler create sent during the probe can refuse beside or sweep pod_<probe>,
    and the probe then fails the node for it."""
    ctx, docker, redis = make_probe_context(
        rented=rented_data(fillers=1),
        rented_now=[rented_data(fillers=1), rented_data(fillers=2)],
    )
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)

    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["reason"] == "node was given a filler during the probe"
    assert redis.standing_failure() is None


@pytest.mark.asyncio
async def test_another_miners_rental_neither_skips_the_probe_nor_excuses_its_failure():
    """DAH-4263 review round 2: the re-reads under the create lock and after the probe go through
    rental_of_this_node, so a rental the backend lists under this UUID for another miner on another
    endpoint is not this node's."""
    theirs = rented_data(pods=1)
    theirs.executors[EXECUTOR.uuid] = theirs.executors[EXECUTOR.uuid].model_copy(
        update={"miner_hotkey": "other-miner-hotkey", "executor_ip_port": "2222"}
    )
    ctx, docker, _ = make_probe_context(rented_now=[theirs, theirs])
    with refused_ssh_attempts():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert len(docker.create_calls) == 1


@pytest.mark.asyncio
async def test_the_key_removal_waits_for_this_miners_teardowns_only():
    # DAH-5699: a teardown still running when the cycle removes the validator's key fails with Permission denied
    done: list[str] = []

    async def teardown(name: str, seconds: float):
        await asyncio.sleep(seconds)
        done.append(name)

    for hotkey, seconds in (("miner-a", 0.05), ("miner-b", 5)):
        task = asyncio.create_task(teardown(hotkey, seconds), name=f"{module._TEARDOWN_TASK_PREFIX}{hotkey}")
        module._TEARDOWNS_AFTER_VERDICT.add(task)
        task.add_done_callback(module._TEARDOWNS_AFTER_VERDICT.discard)

    started = asyncio.get_running_loop().time()
    await module.wait_for_teardowns_after_verdict("miner-a", max_seconds=60)

    assert done == ["miner-a"]
    assert asyncio.get_running_loop().time() - started < 1
    for task in list(module._TEARDOWNS_AFTER_VERDICT):
        task.cancel()


@pytest.mark.asyncio
async def test_the_teardown_wait_never_outlasts_the_job():
    async def stuck():
        await asyncio.Event().wait()

    task = asyncio.create_task(stuck(), name=f"{module._TEARDOWN_TASK_PREFIX}miner-a")
    module._TEARDOWNS_AFTER_VERDICT.add(task)
    task.add_done_callback(module._TEARDOWNS_AFTER_VERDICT.discard)

    started = asyncio.get_running_loop().time()
    await module.wait_for_teardowns_after_verdict("miner-a", max_seconds=0.05)
    await module.wait_for_teardowns_after_verdict("miner-a", max_seconds=-5)  # no time left: no wait

    assert asyncio.get_running_loop().time() - started < 1
    assert not task.done()
    task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_ctx, late, no_verdict",
    [
        (
            lambda redis: make_probe_context(redis=redis, image_present=False),
            0,
            "skipped: default renter image is not pulled on the node",
        ),
    ],
)
async def test_a_node_no_probe_has_passed_on_is_not_listed_by_a_cycle_without_a_verdict(
    make_ctx, late, no_verdict
):
    """Regression: a node no probe had passed on was listed with score 1.0 through cycles that reached
    no verdict, and renters' pods then failed at create. A node is first listed by a probe that passed."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_ctx(redis)
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - late})
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.NOT_YET_PROVEN.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == no_verdict
    # nothing failed: the score is held at 0, the verified job is not cleared, no failure is recorded
    assert result.updates == {"score": 0.0, "job_score": 0.0}
    assert redis.standing_failure() is None and not redis.stamped()
    assert docker.create_calls == []
    # hidden at once (DAH-7044 review): a zero score alone leaves a node the backend holds listed
    errors = run_availability_errors(False, [*result.extra_events, result.event])
    assert [e["reason_code"] for e in errors] == ["VERIFICATION_FAILED"]
    assert errors[0]["what_we_saw"]["failed_reason"] == Msg.NOT_YET_PROVEN.reason
    # the hold is the result's own, not inferred from the run's last event: events reported after it (a passing
    # check, network figures) leave it in place
    later = render_message(Msg.SKIPPED, ctx=ctx, check_id="executor.validate.later", what={})
    errors = run_availability_errors(False, [*result.extra_events, result.event, later])
    assert [e["reason_code"] for e in errors] == ["VERIFICATION_FAILED"]


@pytest.mark.asyncio
async def test_a_node_the_validator_cannot_probe_keeps_its_stored_listing():
    """Review of lio#2442: the validator has no default renter image for the node's GPU and driver, so the probe
    never starts. Nothing is wrong with the node: it is not hidden as unproven, its listing stays as stored."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_RUN_ON_VALIDATOR.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == (
        "inconclusive: no default renter image for this GPU and driver"
    )
    assert result.updates == {"score": 0.0, "job_score": 0.0} and result.extra_events == []
    assert run_availability_errors(False, [result.event]) is None
    assert redis.standing_failure() is None and not redis.stamped() and docker.create_calls == []


@pytest.mark.asyncio
async def test_a_revoked_pass_hides_the_node_even_when_the_validator_cannot_probe():
    """Review of lio#2515: the node's machine changed, so its last pass was revoked, and the validator has no
    default renter image to probe the new machine. Unlike a node no probe ever passed on, this one was listed on
    a pass that proves another machine: it is hidden until a probe of the machine it is now passes."""
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, docker, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.NOT_YET_PROVEN.reason
    assert result.updates == {"score": 0.0, "job_score": 0.0}
    errors = run_availability_errors(False, [*result.extra_events, result.event])
    assert [e["reason_code"] for e in errors] == ["VERIFICATION_FAILED"]
    assert redis.standing_failure() is None and docker.create_calls == []


@pytest.mark.asyncio
async def test_a_revoked_pass_with_no_image_listed_for_the_gpu_does_not_hide_the_node_for_good(monkeypatch):
    """Review of lio#2515: the backend answers that it lists no default renter image for this GPU and driver, so
    no probe can ever run to end the revocation. Holding the node would hide it for good, with nothing the
    provider can do: the probe check does not hold it, and the revocation stays for when an image is listed."""
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx.services.backend.get_default_docker_image.return_value = []
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "no default renter image for this GPU and driver"
    assert result.extra_events == [] and docker.create_calls == []
    assert redis.store[f"{module._REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}"] == module._PASS_REVOKED_VALUE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred, seconds_in, reason",
    [(True, 0, "port check deferred for disk pressure"), (False, 650, "too little cycle time left")],
)
async def test_a_revoked_pass_with_no_image_listed_is_not_hidden_by_an_earlier_skip(
    monkeypatch, deferred, seconds_in, reason
):
    """Review of lio#2515: the release of a revoked node with no image listed sat after the port-deferral and
    too-little-time skips, which carried the revocation and hid the node on those cycles anyway."""
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, docker, _ = make_probe_context(redis=redis, port_check_deferred=deferred)
    ctx.services.backend.get_default_docker_image.return_value = []
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - seconds_in})
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == reason
    assert result.extra_events == [] and docker.create_calls == []
    assert redis.store[f"{module._REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}"] == module._PASS_REVOKED_VALUE


@pytest.mark.asyncio
async def test_a_node_inside_its_recommended_image_update_window_is_not_probed():
    """Review of lio#2591: UPDATE_PENDING passes a node still holding the previous image, which the probe would
    start and judge; the probe skips that cycle and starts no container."""
    ctx, docker, _ = make_probe_context(update_pending=True)
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
    assert result.event.what_we_saw["reason"] == "recommended image update pending on the node"
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_revoked_pass_on_a_driver_below_the_minimum_stays_held_with_no_image_listed(monkeypatch):
    """No image runs below the minimum driver, but the provider can upgrade it: that empty list does not release."""
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx.state.specs["gpu"]["driver"] = "550.163.01"
    ctx.services.backend.get_default_docker_image.return_value = []
    with probe_settings():
        assert await module._held_unproven(ctx) is True
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_YET_PROVEN.reason
    assert "below the network minimum" in result.event.what_we_saw["no_verdict_this_cycle"]
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_one_empty_image_answer_does_not_release_a_revoked_node(monkeypatch):
    """Review of lio#2515: the backend also answers [] on its own failure, so a first [] (or one after an image was
    listed) keeps the revoked node held until the empty answer has stood for the confirm window."""
    monkeypatch.setattr(module, "_FIRST_EMPTY_ANSWER", {})
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, _, _ = make_probe_context(redis=redis)
    ctx.services.backend.get_default_docker_image.return_value = []
    assert (await module._default_renter_image(ctx)).none_listed is False
    assert await module.has_standing_failure(ctx) is True
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    assert (await module._default_renter_image(ctx)).none_listed is True


@pytest.mark.asyncio
async def test_an_empty_image_answer_for_a_driver_we_cannot_read_never_means_none_listed(monkeypatch):
    """Review of lio#2515: the backend answers [] for a driver it cannot parse, and the node reports the driver."""
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=module._PASS_REVOKED_VALUE))
    ctx.state.specs["gpu"]["driver"] = "not-a-driver"
    ctx.services.backend.get_default_docker_image.return_value = []
    assert (await module._default_renter_image(ctx)).none_listed is False


@pytest.mark.asyncio
async def test_a_revoke_after_a_pass_clears_the_proof():
    """Review of lio#2515: the proof outlives the interval stamp, so a revocation that left it would change nothing."""
    redis = FakeRedis(last_ok=time.time() - 7 * 3600)
    ctx, _, _ = make_probe_context(redis=redis)
    redis.store[f"rental_probe_proven:{EXECUTOR.uuid}"] = "1"
    assert await module.revoke_rental_probe_pass(ctx, "machine changed") is True
    assert f"rental_probe_proven:{EXECUTOR.uuid}" not in redis.store
    assert await module._unproven_standing(ctx) is module._PASS_REVOKED
    # review of lio#2515: no TTL on the mark, like the proof, so it cannot lapse
    assert redis.expiries[f"{module._REDIS_LAST_OK_PREFIX}:{EXECUTOR.uuid}"] is None


@pytest.mark.asyncio
async def test_another_validator_that_remembers_the_pass_cannot_undo_a_revoke(monkeypatch):
    """Review of lio#2515: a second validator on the same Redis (a dry run, or the old one during a deploy) still has
    the pass in its _PROVEN_SEEN. Reading the node must not write the proof back over the revocation."""
    redis = FakeRedis(last_ok=time.time() - 7 * 3600)
    ctx, _, _ = make_probe_context(redis=redis)
    redis.store[f"rental_probe_proven:{EXECUTOR.uuid}"] = "1"
    assert await module.revoke_rental_probe_pass(ctx, "machine changed") is True
    monkeypatch.setitem(module._PROVEN_SEEN, ctx.executor.uuid, True)  # what the other process last read
    assert await module._unproven_standing(ctx) is module._PASS_REVOKED
    assert f"rental_probe_proven:{EXECUTOR.uuid}" not in redis.store


@pytest.mark.asyncio
async def test_a_node_with_no_pass_has_nothing_to_revoke():
    """Review of lio#2515: a revocation on a never-probed node would let the no-image branch list it unprobed."""
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    module._PROVEN_SEEN.pop(ctx.executor.uuid, None)
    assert await module.revoke_rental_probe_pass(ctx, "card refused") is False
    assert f"{module._REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}" not in redis.store
    assert await module._unproven_standing(ctx) is module._NEVER_PASSED


@pytest.mark.asyncio
async def test_a_node_below_the_minimum_driver_is_unproven_on_its_own_side_not_the_validators():
    """Node 377b098c (29 Nov): driver 550 runs no default renter image, and the probe reported that as the
    validator's side ("nothing to do on the node"). The minimum-driver rule decides first, as the node's side."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx.state.specs["gpu"]["driver"] = "550.163.01"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_YET_PROVEN.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == (
        "skipped: NVIDIA driver 550.163.01 is below the network minimum 580.65.06"
    )
    ctx.services.backend.get_default_docker_image.assert_not_awaited()
    assert redis.standing_failure() is None and not redis.stamped() and docker.create_calls == []


@pytest.mark.asyncio
async def test_a_node_below_the_minimum_driver_with_a_pass_on_record_is_skipped_unpenalised():
    ctx, docker, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 7 * 3600))
    ctx.state.specs["gpu"]["driver"] = "575.57.08"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.SKIPPED.reason
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_node_below_the_minimum_driver_keeps_its_pass_after_the_interval_stamp_expires():
    """The gate stops new passes on the node, so its standing must come from the lasting proof, not the stamp."""
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        assert (await RentalProbeCheck().run(ctx)).event.reason_code == Msg.PROBE_OK.reason
    redis.age_past_every_lifetime()
    module._PROVEN_SEEN.clear()
    assert f"rental_probe_ok:{EXECUTOR.uuid}" not in redis.store
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx.state.specs["gpu"]["driver"] = "575.57.08"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.SKIPPED.reason
    assert docker.create_calls == []


def _floors_enforced(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("driver", "required"), [
    ("580.159.03", "580.178.04"),
    ("590.48.01", "595.91.07"),   # another branch: the remediation names the target's branch, not the node's
    ("575.57.08", "580.178.04"),  # below the network minimum too: the floor is named, never the lower minimum
])
async def test_once_enforced_a_free_node_below_its_branch_floor_is_held_despite_a_recent_pass(
    monkeypatch, driver, required
):
    """A pass inside the probe interval used to keep a node below the floor rentable: it is held, names the version
    to install, and its probe record is left as it was so the first cycle after the upgrade lists it again."""
    _floors_enforced(monkeypatch)
    redis = FakeRedis(last_ok=time.time() - 60)
    ctx, docker, _ = make_probe_context(redis=redis)
    ctx.state.specs["gpu"]["driver"] = driver
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.DRIVER_BELOW_MINIMUM.reason
    assert result.event.what_we_saw["required"] == required
    assert result.event.remediation == (
        f"Upgrade the NVIDIA driver from {driver} to {required} or a newer release of the {required[:3]} branch."
    )
    assert [e.what_we_saw["failed_reason"] for e in result.extra_events] == [Msg.DRIVER_BELOW_MINIMUM.reason]
    assert redis.standing_failure() is None and docker.create_calls == []


@pytest.mark.asyncio
async def test_once_enforced_a_rented_node_below_its_branch_floor_is_not_touched(monkeypatch):
    _floors_enforced(monkeypatch)
    ctx, docker, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented=rented_data(pods=1))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.SKIPPED.reason
    assert result.extra_events == [] and docker.create_calls == []
    assert (result.updates or {}).get("score") != 0.0  # its rental is scored as before (DAH-8541)


@pytest.mark.asyncio
async def test_before_the_start_time_a_node_below_its_branch_floor_stays_as_it_was(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.what_we_saw["reason"] == "within interval"


@pytest.mark.asyncio
async def test_once_enforced_a_run_that_ends_before_the_probe_keeps_the_driver_hold(monkeypatch):
    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    errors = await module.with_the_unproven_hold(ctx, [RentalProbeCheck()], _early_failure_run(ctx), [])
    assert [e["what_we_saw"]["failed_reason"] for e in errors] == [Msg.DRIVER_BELOW_MINIMUM.reason]


async def _settled(ctx, ok: bool, events: list):
    from types import SimpleNamespace

    from neurons.validators.src.services.task.service import settle_availability_errors

    result = SimpleNamespace(availability_errors=None, session_lost_in_port_check=False, reached_the_node=None)
    await settle_availability_errors(result, ok, events, ctx, [RentalProbeCheck()], ctx.executor.uuid)
    return result.availability_errors


@pytest.mark.asyncio
async def test_dah8541_a_rented_node_below_the_floor_sends_the_hold_it_takes_once_free(monkeypatch):
    """A rented node's list was empty until the next cycle, so it was listed the moment its last rental ended. The hold
    now travels marked, so the backend applies it on release."""
    from neurons.validators.src.services.task.availability import APPLIES_WHEN_FREE, _is_the_nodes_own_fault

    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented=rented_data(pods=1))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    skipped = render_message(Msg.SKIPPED, ctx=ctx, check_id=RentalProbeCheck.check_id, what={})

    errors = await _settled(ctx, True, [skipped])

    assert [(e["reason_code"], e["what_we_saw"]["failed_reason"], e[APPLIES_WHEN_FREE]) for e in errors] == [
        ("VERIFICATION_FAILED", Msg.DRIVER_BELOW_MINIMUM.reason, True)
    ]
    assert errors[0]["what_we_saw"] | {"driver": "580.159.03", "required": "580.178.04"} == errors[0]["what_we_saw"]
    assert "580.178.04" in errors[0]["remediation"]
    assert errors[0]["remediation"].startswith("Wait until every rental on the node ends")
    # serialized like every other entry, so the backend reads its message rather than calling the node unreachable
    assert errors[0]["message"] and "reach_source" in errors[0] and "event" not in errors[0]
    # the node's own driver: never counted as our outage or silenced with one
    assert _is_the_nodes_own_fault(errors[0]) is True


@pytest.mark.asyncio
async def test_dah8541_a_rented_run_that_stops_early_keeps_the_stored_list(monkeypatch):
    """Review: an early stop sends None so the stored list, holds only later checks re-read, stays. The marked entry
    must not turn it into a list that replaces them."""
    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented=rented_data(pods=1))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    assert await _settled(ctx, False, _early_failure_run(ctx)) is None


def test_dah8541_a_node_rented_after_the_snapshot_still_sends_the_hold_it_takes_once_free(monkeypatch):
    """Review: free in the cycle-start snapshot, rented before the probe's fresh read, so the probe held nothing and the
    entry read the stale snapshot: the cycle sent neither, and the node was listed once that rental ended."""
    from neurons.validators.src.services.task.availability import APPLIES_WHEN_FREE

    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"

    errors = module.with_the_hold_when_free(ctx, [RentalProbeCheck()], [])

    assert [(e["reason_code"], e[APPLIES_WHEN_FREE]) for e in errors] == [("VERIFICATION_FAILED", True)]
    # a node the probe held itself carries no second entry
    own = {key: value for key, value in errors[0].items() if key != APPLIES_WHEN_FREE}
    assert module.with_the_hold_when_free(ctx, [RentalProbeCheck()], [own]) == [own]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_lost", [False, True])
async def test_dah8541_a_partial_report_carries_no_hold_when_free(monkeypatch, session_lost):
    """Review: a partial report replaces only the codes it names, so a marked VERIFICATION_FAILED entry on it would
    replace a stored hardware hold of that code. The list goes out as it was without the marked entry."""
    from neurons.validators.src.services.task import service
    from neurons.validators.src.services.task.checks.port_connectivity import PortConnectivityCheck

    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented=rented_data(pods=1))
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    own = {"reason_code": "GPU_FOREIGN_PROCESS", "what_we_saw": {}}
    monkeypatch.setattr(service, "run_availability_errors", lambda ok, events: [own])
    monkeypatch.setattr(service, "with_gpu_loss_wait", lambda errors, *args: errors)
    if session_lost:
        last = render_message(
            TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE, ctx=ctx, check_id=PortConnectivityCheck.check_id, what={}
        )
    else:
        last = render_message(Msg.PROOF_UNREADABLE, ctx=ctx, check_id=RentalProbeCheck.check_id, what={})
    nvlink = render_message(Msg.SKIPPED, ctx=ctx, check_id=service.NvlinkFaultCheck.check_id, what={})

    errors = await _settled(ctx, False, [nvlink, last])

    assert [e["reason_code"] for e in errors if e.get("applies_when_free")] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", ["580.178.04", "595.91.07"])
async def test_dah8541_a_rented_node_at_the_floor_carries_no_hold(monkeypatch, driver):
    _floors_enforced(monkeypatch)
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented=rented_data(pods=1))
    ctx.state.specs["gpu"]["driver"] = driver
    assert module.with_the_hold_when_free(ctx, [RentalProbeCheck()], []) == []


def _create_came_and_went() -> FakeRedis:
    """A renter's create that started and finished between the fresh backend read and the pending-pod read: the
    pending mark is gone and only the node's durable create stamp, written after the cycle started, shows it."""
    from services.redis_service import create_started_at_key

    redis = FakeRedis(last_ok=time.time() - 60)
    redis.store[create_started_at_key(MINER, EXECUTOR.uuid)] = str(time.time() + 3600)
    return redis


_RENTED_MID_CYCLE = [
    pytest.param([rented_data(pods=1)], lambda: FakeRedis(last_ok=time.time() - 60), id="rented since the cycle started"),
    pytest.param(
        [rented_data()], lambda: FakeRedis(last_ok=time.time() - 60, renting=True), id="a rent is being created"
    ),
    pytest.param([rented_data()], _create_came_and_went, id="a renter's create came and went"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("rented_now", "make_redis"), _RENTED_MID_CYCLE)
async def test_once_enforced_a_node_rented_during_the_cycle_is_not_held_for_its_driver(
    monkeypatch, rented_now, make_redis
):
    """The cycle's snapshot showed the node free; a rental placed since must not be scored zero by the driver hold."""
    _floors_enforced(monkeypatch)
    ctx, docker, _ = make_probe_context(redis=make_redis(), rented_now=rented_now)
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code != Msg.DRIVER_BELOW_MINIMUM.reason
    assert (result.updates or {}).get("score") != 0.0 and docker.create_calls == []


@pytest.mark.asyncio
async def test_once_enforced_an_unreadable_idleness_keeps_a_driver_held_nodes_stored_listing(monkeypatch):
    """Review of lio#2745: when the fresh rental state cannot be read, a node below the floor is neither held nor
    passed as "within interval" with an empty list, which would list a node already hidden for its driver again."""
    _floors_enforced(monkeypatch)
    ctx, docker, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented_now=[None])
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_RUN_ON_VALIDATOR.reason
    assert run_availability_errors(False, [result.event]) is None and docker.create_calls == []

    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 60), rented_now=[None])
    ctx.state.specs["gpu"]["driver"] = "580.159.03"
    assert await module.with_the_unproven_hold(ctx, [RentalProbeCheck()], _early_failure_run(ctx), []) is None


@pytest.mark.asyncio
async def test_an_unread_image_list_keeps_an_unproven_nodes_stored_listing():
    """Follow-up of lio#2442: the validator's own image-list read can get no answer (an SSH outage of ours times it
    out on every node). That says nothing about the node: no node-proven hold, the listing stays as stored."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_probe_context(redis=redis, images=(IMAGE,))
    ctx.ssh.run.side_effect = asyncssh.ConnectionLost("lost")
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_RUN_ON_VALIDATOR.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == "inconclusive: could not read the node's image list"
    assert result.updates == {"score": 0.0, "job_score": 0.0} and result.extra_events == []
    assert run_availability_errors(False, [result.event]) is None
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_pass_outlives_the_interval_stamp():
    """Follow-up of lio#2442: the interval stamp expires after 30 days and is not refreshed while the node is
    rented; a node that passed must not read as never proven when a long rental ends."""
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        assert (await RentalProbeCheck().run(ctx)).event.reason_code == Msg.PROBE_OK.reason
    redis.age_past_every_lifetime()
    module._PROVEN_SEEN.clear()
    assert f"rental_probe_ok:{EXECUTOR.uuid}" not in redis.store
    ctx, _, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason


@pytest.mark.asyncio
async def test_a_pass_stamped_before_the_proof_key_counts_and_is_kept():
    redis = FakeRedis(last_ok=time.time() - 7 * 3600)
    ctx, _, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert redis.store[f"rental_probe_proven:{EXECUTOR.uuid}"] == "1"
    assert redis.expiries[f"rental_probe_proven:{EXECUTOR.uuid}"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("passed_before", [False, True])
async def test_a_proof_read_failure_keeps_what_was_last_read(passed_before):
    """Follow-up of lio#2442: an unreadable proof kept the stored listing, so a listed node no probe had passed on
    stayed rentable through a Redis outage. A node last read as unproven stays held; one read as proven is not."""
    redis = FakeRedis(last_ok=time.time() - 7 * 3600 if passed_before else None)
    ctx, _, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        await RentalProbeCheck().run(ctx)
    redis.broken = True
    ctx, docker, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    errors = run_availability_errors(False, [*result.extra_events, result.event])
    if passed_before:
        assert result.event.reason_code != Msg.NOT_YET_PROVEN.reason and not errors
    else:
        assert result.event.reason_code == Msg.NOT_YET_PROVEN.reason
        assert [e["reason_code"] for e in errors] == ["VERIFICATION_FAILED"]
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_a_node_with_a_pass_on_record_keeps_a_cycle_without_a_verdict_unpenalised():
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=time.time() - 7 * 3600), images=())
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason


@pytest.mark.asyncio
async def test_a_node_no_probe_has_passed_on_is_listed_by_its_first_pass():
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis, images=())
    with probe_settings():
        assert (await RentalProbeCheck().run(ctx)).passed is False
    ctx, _, _ = make_probe_context(redis=redis)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason
    assert redis.stamped()


@pytest.mark.asyncio
async def test_a_rented_node_no_probe_has_passed_on_is_left_alone():
    ctx, _, _ = make_probe_context(redis=FakeRedis(last_ok=None), rented=rented_data(pods=1))
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.updates == {}


def _gpu_step(output: str, gpus: int | None = None, exit_status: int = 0, stderr: str = ""):
    ctx, _, _ = make_probe_context()
    if gpus is not None:
        # the listing is the container's nvidia-smi one, as on a real node
        details = [{"uuid": u} for u in re.findall(r"\(UUID: (GPU-[0-9a-fA-F-]+)\)", output)]
        ctx = ctx.model_copy(update={"state": replace(ctx.state, gpu_count=gpus, gpu_details=details)})
    outcome = module._ProbeOutcome()
    smi = MagicMock(stdout=output, stderr=stderr, exit_status=exit_status)
    module._step_gpu_count(ctx, outcome, module._Login(result=smi, command_seconds=0.5))
    return outcome


def test_gpu_count_step_fails_listed_gpus_the_container_has_no_device_node_for():
    """Regression: nvidia-smi -L in the renter container lists every advertised card while only
    /dev/nvidia0 was handed to it, so a renter's CUDA sees one GPU and the probe passed."""
    outcome = _gpu_step(gpu_list_output(nodes=(0,), cuda="1"))
    assert outcome.failed_step == STEP_GPU_COUNT
    assert "1 usable GPU device node(s)" in outcome.steps[-1].detail
    # the kernel lists both cards under one minor: one device node opens only one card
    outcome = _gpu_step(gpu_list_output(minors=(("GPU-aaaa", 0), ("GPU-bbbb", 0)), cuda=""))
    assert outcome.failed_step == STEP_GPU_COUNT


def test_gpu_count_step_fails_when_cuda_sees_fewer_gpus_than_listed():
    outcome = _gpu_step(gpu_list_output(cuda="1"))
    assert outcome.failed_step == STEP_GPU_COUNT
    assert "CUDA confirmed 1 as working devices of the listed model (1 listed GPU(s) are no CUDA device)" in (
        outcome.steps[-1].detail
    )
    outcome = _gpu_step(gpu_list_output(cuda="error 100"))
    assert outcome.failed_step == STEP_GPU_COUNT
    assert "CUDA failed to start (error 100)" in outcome.steps[-1].detail


def test_gpu_count_step_passes_every_device_node_and_cuda_count():
    outcome = _gpu_step(gpu_list_output())
    assert outcome.failed_step is None and outcome.steps[-1].ok is True
    # an image without python3 gives no CUDA reading; the device nodes still decide
    outcome = _gpu_step(gpu_list_output(cuda=""))
    assert outcome.failed_step is None
    # unreadable minors in the container: every GPU device node counts
    outcome = _gpu_step(gpu_list_output(minors=()))
    assert outcome.failed_step is None
    # output without the command's sections is nothing usable
    outcome = _gpu_step(SMI_TWO_GPUS_LISTING)
    assert outcome.failed_step == STEP_GPU_COUNT


@pytest.mark.asyncio
async def test_probe_fails_a_renter_container_that_can_open_one_of_two_listed_gpus():
    ctx, docker, _ = make_probe_context()
    with probe_settings(), renter_path(smi_stdout=gpu_list_output(nodes=(0,), cuda="1")) as seen:
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["failed_step"] == STEP_GPU_COUNT
    assert seen["conn"].commands[0] == module.GPU_LIST_COMMAND


def test_gpu_count_step_lets_the_device_nodes_decide_on_mig_cards():
    """CUDA enumerates MIG instances, not cards: with MIG on, a CUDA count unlike the card count is no
    shortfall, and the device nodes still decide."""
    outcome = _gpu_step(gpu_list_output(mig=("Enabled", "Disabled"), cuda="7"))
    assert outcome.failed_step is None
    outcome = _gpu_step(gpu_list_output(mig=("Enabled", "Enabled"), cuda="error 100"))
    assert outcome.failed_step is None
    outcome = _gpu_step(gpu_list_output(nodes=(0,), mig=("Enabled", "Enabled"), cuda="1"))
    assert outcome.failed_step == STEP_GPU_COUNT
    # a card without MIG support prints [N/A]: CUDA still counts
    outcome = _gpu_step(gpu_list_output(mig=("[N/A]", "[N/A]"), cuda="1"))
    assert outcome.failed_step == STEP_GPU_COUNT


def test_gpu_count_without_a_cuda_reading_is_decided_by_the_device_nodes():
    """An image without python3 prints nothing under the CUDA mark: no CUDA reading is
    no pass by itself; the device nodes of the listed cards still decide."""
    eight = tuple((f"GPU-{i}", i) for i in range(8))
    listing = "".join(f"GPU {i}: NVIDIA H100 (UUID: GPU-{i})\n" for i in range(8))
    one_node = module._usable_gpus(
        gpu_list_output(listing, nodes=(0,), minors=eight, cuda="", mig=("Disabled",) * 8)
    )
    assert one_node.cuda_confirmed is None and one_node.cuda_error is None
    assert one_node.short_of(8) == (
        "1 of 8 GPU(s) confirmed usable: the container has 1 usable GPU device node(s) (/dev/nvidiaN)"
    )
    all_nodes = module._usable_gpus(
        gpu_list_output(listing, nodes=tuple(range(8)), minors=eight, cuda="", mig=("Disabled",) * 8)
    )
    assert all_nodes.short_of(8) is None
    assert _gpu_step(gpu_list_output(nodes=(0,), cuda="")).failed_step == STEP_GPU_COUNT
    assert _gpu_step(gpu_list_output(cuda="")).failed_step is None


# b79a5aca (8x RTX PRO 6000), real run 22 Nov: the nvidia-smi index is not the kernel minor
B79A_UUIDS = (
    "GPU-387f548b-c862-4bbd-5278-937ab2a27111",
    "GPU-880613b1-43ab-d0fa-834c-57c9d2575632",
    "GPU-eb01c9cc-24e4-c6cc-2069-b938b9dd081b",
    "GPU-c37646d3-489b-f908-e710-614efdc4e071",
    "GPU-ca5fa561-09e7-4f3e-ff76-de6be57a5028",
    "GPU-70635d8f-b358-3ef7-72f7-0730c61cd0c0",
    "GPU-932dbdf5-31ff-b429-8a4c-d0efa6ee0281",
    "GPU-b918ddb9-aded-4789-8a8b-3e8fbe2729a4",
)
B79A_MINORS = (2, 3, 0, 1, 6, 7, 4, 5)


def _smi_listing(uuids) -> str:
    return "".join(f"GPU {i}: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: {u})\n" for i, u in enumerate(uuids))


def test_gpu_count_links_cards_by_uuid_to_kernel_minor_not_by_index():
    """Real b79a5aca output passes; a one-card container whose nvidia-smi GPU 0 is kernel minor 2 needs
    /dev/nvidia2, and /dev/nvidia0 (index match) is not its card."""
    whole = module._usable_gpus(
        gpu_list_output(
            _smi_listing(B79A_UUIDS),
            nodes=tuple(range(8)),
            minors=tuple(zip(B79A_UUIDS, B79A_MINORS)),
            cuda="8",
            mig=("Disabled",) * 8,
        )
    )
    assert whole.short_of(8) is None
    one_card = dict(
        minors=tuple(zip(B79A_UUIDS, B79A_MINORS)), cuda="1", mig=("Disabled",)
    )
    by_index = module._usable_gpus(gpu_list_output(_smi_listing(B79A_UUIDS[:1]), nodes=(0,), **one_card))
    assert by_index.short_of(1) == (
        "0 of 1 GPU(s) confirmed usable: the container has 0 usable GPU device node(s) (/dev/nvidiaN)"
    )
    by_minor = module._usable_gpus(gpu_list_output(_smi_listing(B79A_UUIDS[:1]), nodes=(2,), **one_card))
    assert by_minor.short_of(1) is None


def test_gpu_count_fails_nvidia_smi_uuids_the_kernel_does_not_list():
    """0a8f24a9 shape, real run 22 Nov: nvidia-smi reports 8 UUIDs, the kernel lists one other card,
    one device node, CUDA 1."""
    fake = tuple(f"GPU-0000000{i}-0000-0000-0000-000000000000" for i in range(8))
    shape = module._usable_gpus(
        gpu_list_output(
            _smi_listing(fake),
            nodes=(0,),
            minors=(("GPU-ad5fa337-0000-0000-0000-000000000000", 0),),
            cuda="1",
            mig=("Disabled",) * 8,
        )
    )
    assert shape.unknown_uuids == 8
    assert shape.short_of(8) == (
        "0 of 8 GPU(s) confirmed usable: the container has 8 nvidia-smi GPU UUID(s) the kernel driver "
        "does not know; the container has 0 usable GPU device node(s) (/dev/nvidiaN); CUDA confirmed 1 as "
        "working devices of the listed model (7 listed GPU(s) are no CUDA device)"
    )


def test_gpu_count_reports_the_usable_count_when_listed_uuids_are_missing_from_the_kernel():
    """Review 23 Nov: 8 listed, 7 UUIDs absent from the kernel inventory, one device node, CUDA 1. The
    failure named the unknown UUIDs but not how many GPUs the container can use."""
    eight = tuple(f"GPU-0000000{i}-0000-0000-0000-000000000000" for i in range(8))
    listing = "".join(f"GPU {i}: NVIDIA H100 (UUID: {u})\n" for i, u in enumerate(eight))
    mig = ("Disabled",) * 8
    outcome = _gpu_step(
        gpu_list_output(listing, nodes=(0,), minors=((eight[0], 0),), cuda="1", mig=mig), gpus=8
    )
    assert outcome.failed_step == STEP_GPU_COUNT
    detail = outcome.steps[-1].detail
    assert "nvidia-smi -L listed 8 but 1 of 8 GPU(s) confirmed usable" in detail
    assert "7 nvidia-smi GPU UUID(s) the kernel driver does not know" in detail
    # control: all eight device nodes and UUID mappings restored
    whole = gpu_list_output(
        listing, nodes=tuple(range(8)), minors=tuple(zip(eight, range(8))), cuda="8", mig=mig
    )
    outcome = _gpu_step(whole, gpus=8)
    assert outcome.failed_step is None and outcome.steps[-1].ok is True


def test_gpu_count_keeps_the_usable_count_in_the_record_with_long_diagnostic_output():
    """Review 23 Nov: a nonzero exit with over 600 characters of diagnostic output. The recorded detail
    kept only the output's tail and lost the usable count."""
    eight = tuple(f"GPU-0000000{i}-0000-0000-0000-000000000000" for i in range(8))
    listing = "".join(f"GPU {i}: NVIDIA H100 (UUID: {u})\n" for i, u in enumerate(eight))
    mig = ("Disabled",) * 8
    one = gpu_list_output(listing, nodes=(0,), minors=tuple(zip(eight, range(8))), cuda="1", mig=mig)
    outcome = _gpu_step(one, gpus=8, exit_status=1, stderr="x" * 700 + " last line")
    assert outcome.failed_step == STEP_GPU_COUNT
    detail = outcome.steps[-1].as_record()["detail"]
    assert "1 of 8 GPU(s) confirmed usable" in detail
    assert detail.endswith(" last line") and len(detail) <= module._TAIL_CHARS


def test_gpu_count_reports_the_usable_count_when_nvidia_smi_lists_too_few():
    outcome = _gpu_step(gpu_list_output(_smi_listing(B79A_UUIDS[:1]), nodes=(0,), cuda="1"))
    assert outcome.failed_step == STEP_GPU_COUNT
    assert "nvidia-smi -L listed 1 (exit 0), 0 of 2 GPU(s) confirmed usable" in outcome.steps[-1].detail


def test_gpu_count_fails_output_cut_short_before_the_cuda_section():
    """A missing CUDA mark means the output was cut short and fails, unlike an empty CUDA section (an image
    without python3), where the device nodes decide."""
    full = gpu_list_output()
    assert _gpu_step(full).failed_step is None
    truncated = full.partition("--cuda-devices--")[0]
    outcome = _gpu_step(truncated)
    assert outcome.failed_step == STEP_GPU_COUNT
    detail = outcome.steps[-1].detail
    assert detail.endswith(
        "but 0 of 2 GPU(s) confirmed usable: the probe output ended before the CUDA section"
    )
    assert "CUDA failed to start" not in detail
    assert _gpu_step(full.partition("--gpu-mig-mode--")[0]).failed_step == STEP_GPU_COUNT


def test_gpu_count_fails_when_libcuda_cannot_be_loaded():
    """The CUDA script itself, run with libcuda.so.1 unloadable, must print a reading that fails the step,
    MIG or not: no renter process can use a GPU without it."""
    script = "import ctypes\ndef refuse(*a, **k):\n    raise OSError\nctypes.CDLL = refuse\n" + module._CUDA_DEVICES_PY
    printed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
    for mig in (("Disabled", "Disabled"), ("Enabled", "Enabled")):
        outcome = _gpu_step(gpu_list_output(cuda=printed.strip(), mig=mig))
        assert outcome.failed_step == STEP_GPU_COUNT
        assert "CUDA failed to start (libcuda.so.1 not found)" in outcome.steps[-1].detail


def test_gpu_count_counts_device_nodes_by_device_number_not_name():
    """Two node names for one card are one usable GPU; a node that is not an NVIDIA device is none."""
    assert "stat -Lc" in module.GPU_LIST_COMMAND
    assert _gpu_step(gpu_list_output(minors=(), cuda="")).failed_step is None
    aliased = _gpu_step(gpu_list_output(nodes=(0,), aliases=((1, 0),), minors=(), cuda=""))
    assert aliased.failed_step == STEP_GPU_COUNT
    assert "1 usable GPU device node(s)" in aliased.steps[-1].detail
    other = gpu_list_output(nodes=(0,), minors=(), cuda="").replace(
        "--gpu-minors--", "/dev/nvidia1 1:3\n--gpu-minors--"
    )
    assert _gpu_step(other).failed_step == STEP_GPU_COUNT


def test_gpu_count_reads_cuda_with_the_image_cuda_visible_devices_unset():
    """An image default CUDA_VISIBLE_DEVICES=0 narrows nothing a renter cannot undo; the count must not
    read it as a missing card."""
    assert "env -u CUDA_VISIBLE_DEVICES python3 -c" in module.GPU_LIST_COMMAND
    assert module.GPU_LIST_COMMAND.index("--gpu-mig-mode--") < module.GPU_LIST_COMMAND.index(
        "--cuda-devices--"
    )


def test_the_gpu_check_has_time_for_all_its_calls():
    # review: the step runs two nvidia-smi calls, the device-node listing, a context and a write on every CUDA
    # device and PyTorch's import and a kernel on every device under one limit
    assert module._GPU_CHECK_TIMEOUT_SECONDS == 120


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("short_of", "reason"),
    [
        ("the probe", "skipped: too little cycle time left"),
        ("the create", "inconclusive: too little cycle time left for the create"),
    ],
)
async def test_too_little_cycle_time_keeps_an_unproven_nodes_stored_listing(monkeypatch, short_of, reason):
    """Follow-up of lio#2442: the cycle's time is the validator's to budget, so running short (before the probe or
    before its create) says nothing about the node: no listing hold, the stored listing stays."""
    redis = FakeRedis(last_ok=None)
    ctx, docker, _ = make_probe_context(redis=redis)
    if short_of == "the probe":
        ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - 650})
    else:
        monkeypatch.setattr(module, "_create_deadline_seconds", lambda ctx: module._MIN_CREATE_DEADLINE_SECONDS - 1)
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.NOT_RUN_ON_VALIDATOR.reason
    assert result.event.what_we_saw["no_verdict_this_cycle"] == reason
    assert result.extra_events == [] and run_availability_errors(False, [result.event]) is None
    assert docker.create_calls == []


@pytest.mark.asyncio
async def test_an_unproven_nodes_first_probe_gets_the_cycle_time_and_relists_after_the_deferred_checks():
    """Follow-up of lio#2442: VerifyX and the all-cards run defer on a node no probe has passed on, so its first probe
    has the time. That cycle does not relist the node; its pass is kept, so the next cycle runs every check in full
    and lists it."""
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    assert await module.has_standing_failure(ctx) is True
    ctx = _with_too_little_time_for_verifyx(ctx, verifyx_skipped_for_standing_probe_failure=True)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is False and result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    # the pass is on record, the interval stamp is not, so the deferral ends and the next probe runs in full
    assert redis.store[f"rental_probe_proven:{EXECUTOR.uuid}"] == "1" and not redis.stamped()
    ctx, _, _ = make_probe_context(redis=redis)
    assert await module.has_standing_failure(ctx) is False
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.PROBE_OK.reason and redis.stamped()


class RedisFailingProofWrites(FakeRedis):
    """Reads work; every write of the probe proof raises."""

    async def set(self, key: str, value: str, ex: int | None = None):
        if key.startswith("rental_probe_proven:"):
            raise ConnectionError("redis write failed")
        await super().set(key, value, ex)


@pytest.mark.asyncio
async def test_a_failed_proof_write_on_a_deferred_cycle_does_not_repeat_the_deferral():
    """Stand case e: the proof write raising on the deferred cycle left nothing on record, so the next cycle read the
    node as never passed and deferred VerifyX again. The pass this process saw is the proof."""
    redis = RedisFailingProofWrites(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    ctx = _with_too_little_time_for_verifyx(ctx, verifyx_skipped_for_standing_probe_failure=True)
    with probe_settings(), renter_path():
        result = await RentalProbeCheck().run(ctx)
    assert result.event.reason_code == Msg.CYCLE_WITHOUT_VERIFYX.reason
    assert f"rental_probe_proven:{EXECUTOR.uuid}" not in redis.store
    ctx, _, _ = make_probe_context(redis=redis)
    assert await module.has_standing_failure(ctx) is False


@pytest.mark.asyncio
async def test_a_failed_proof_write_never_turns_a_stamped_pass_unproven():
    """Stand case f: a pass stamped before the proof key existed, and the proof backfill write raising, read as an
    unreadable proof (NOT_RUN_ON_VALIDATOR, standing failure). A failed write proves nothing missing: as on main."""
    redis = RedisFailingProofWrites(last_ok=time.time() - 7 * 3600)
    ctx, _, _ = make_probe_context(redis=redis, images=())
    assert await module.has_standing_failure(ctx) is False
    with probe_settings():
        result = await RentalProbeCheck().run(ctx)
    assert result.passed is True and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.extra_events == []


def _early_failure_run(ctx):
    from neurons.validators.src.services.task.messages import DiskSpaceMessages

    network = render_message(Msg.SKIPPED, ctx=ctx, check_id="executor.validate.verifyx", what={})
    disk = render_message(DiskSpaceMessages.NOT_REPORTED, ctx=ctx, check_id="executor.validate.disk_space", what={})
    return [network, disk]


@pytest.mark.asyncio
async def test_a_run_that_ends_before_the_probe_keeps_an_unproven_nodes_hold():
    """Follow-up of lio#2442: the hold travelled with the probe's result only. A later run that ended at an earlier
    check (after healthy network figures) sent no availability error, which lifts the hold with no pass."""
    redis = FakeRedis(last_ok=None)
    ctx, _, _ = make_probe_context(redis=redis)
    events = _early_failure_run(ctx)
    assert run_availability_errors(False, events) == []
    errors = await module.with_the_unproven_hold(ctx, [RentalProbeCheck()], events, [])
    assert [e["reason_code"] for e in errors] == ["VERIFICATION_FAILED"]
    assert errors[0]["what_we_saw"]["failed_reason"] == Msg.NOT_YET_PROVEN.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["proven", "probe_ran", "no_probe_in_pipeline", "kept_stored", "rented"])
async def test_the_unproven_hold_is_added_only_to_a_run_that_skipped_the_probe_of_an_unproven_node(case):
    redis = FakeRedis(last_ok=time.time() - 7 * 3600 if case == "proven" else None)
    ctx, _, _ = make_probe_context(redis=redis, rented=rented_data(pods=1) if case == "rented" else None)
    events = _early_failure_run(ctx)
    if case == "probe_ran":
        events.append(render_message(Msg.SKIPPED, ctx=ctx, check_id=RentalProbeCheck.check_id, what={}))
    checks = [] if case == "no_probe_in_pipeline" else [RentalProbeCheck()]
    errors = None if case == "kept_stored" else []
    assert await module.with_the_unproven_hold(ctx, checks, events, errors) == errors


@pytest.mark.asyncio
@pytest.mark.parametrize("image_listed", [True, False])
async def test_a_revoked_pass_gets_the_probe_time_and_keeps_its_hold_unless_no_image_is_listed(
    image_listed, monkeypatch
):
    """Review of lio#2515: a revoked node deferred nothing and an early stop relisted it. It now counts as unproven
    in both, except where no image is listed for its GPU and driver, which no probe can ever re-prove."""
    monkeypatch.setattr(module, "_EMPTY_ANSWER_CONFIRM_SECONDS", 0)
    redis = FakeRedis(last_ok=module._PASS_REVOKED_VALUE)
    ctx, _, _ = make_probe_context(redis=redis)
    if not image_listed:
        ctx.services.backend.get_default_docker_image.return_value = []
    assert await module.has_standing_failure(ctx) is image_listed
    errors = await module.with_the_unproven_hold(ctx, [RentalProbeCheck()], _early_failure_run(ctx), [])
    assert [e["reason_code"] for e in errors] == (["VERIFICATION_FAILED"] if image_listed else [])



# A node of this shape: 8 listed cards, every device node and kernel minor in place, but CUDA cannot use
# them as listed
SHAPE_UUIDS = tuple(f"GPU-{i}{i}{i}{i}{i}{i}{i}{i}-1111-2222-3333-444444444444" for i in range(8))
SHAPE_LISTING = "".join(
    f"GPU {i}: NVIDIA GeForce RTX 4090 (UUID: {u})\n" for i, u in enumerate(SHAPE_UUIDS)
)
SHAPE_DETAILS = [{"uuid": u, "name": "NVIDIA GeForce RTX 4090", "capacity": "24564"} for u in SHAPE_UUIDS]


def _shape_step(cuda: str, beside_fillers: bool = False):
    ctx = make_probe_context()[0]
    state = replace(ctx.state, gpu_count=8, gpu_details=SHAPE_DETAILS)
    ctx = ctx.model_copy(update={"state": state})
    output = gpu_list_output(
        SHAPE_LISTING,
        nodes=tuple(range(8)),
        minors=tuple(zip(SHAPE_UUIDS, range(8))),
        cuda=cuda,
        mig=("Disabled",) * 8,
    )
    outcome = module._ProbeOutcome()
    module._step_gpu_count(
        ctx, outcome, module._Login(result=MagicMock(stdout=output, stderr="", exit_status=0)), beside_fillers
    )
    return outcome


def test_gpu_count_passes_every_listed_card_working_as_itself_under_cuda_and_pytorch():
    cuda = cuda_devices(SHAPE_LISTING, 8) + cuda_devices(SHAPE_LISTING, 8, source="torch")
    outcome = _shape_step(cuda)
    assert outcome.failed_step is None and outcome.steps[-1].ok is True


def test_gpu_count_fails_a_node_whose_cuda_devices_are_not_its_listed_gpus():
    """Regression: nvidia-smi, the device nodes and the CUDA device count all said 8, the
    probe passed, and a renter's PyTorch saw one device of another model."""
    other = "cuda\t0\tok\t" + SHAPE_UUIDS[0] + "\t48541\tNVIDIA RTX A6000\n"
    # the driver API: one device of another model, the others take no context
    driver = "cuda\tcount\t8\n" + other + "".join(f"cuda\t{i}\terror\tcuCtxCreate_v2 101\n" for i in range(1, 8))
    detail = _shape_step(driver).steps[-1].detail
    assert "0 of 8 GPU(s) confirmed usable" in detail
    assert f"CUDA device 0 ({SHAPE_UUIDS[0]}) is a 'NVIDIA RTX A6000', listed as 'NVIDIA GeForce RTX 4090'" in detail
    assert "CUDA device 1 failed: cuCtxCreate_v2 101" in detail
    # the driver API brings up all eight as listed, PyTorch (what a renter runs) sees one device of another model
    torch_one = "torch\tcount\t1\n" + other.replace("cuda\t", "torch\t", 1)
    outcome = _shape_step(cuda_devices(SHAPE_LISTING, 8) + torch_one)
    assert outcome.failed_step == STEP_GPU_COUNT
    detail = outcome.steps[-1].detail
    assert "0 of 8 GPU(s) confirmed usable" in detail
    assert "PyTorch device 0" in detail and "7 listed GPU(s) are no PyTorch device" in detail


def test_gpu_count_fails_cuda_devices_with_the_wrong_memory_or_one_uuid_twice():
    wrong_memory = cuda_devices(SHAPE_LISTING, 8).replace(f"{SHAPE_UUIDS[3]}\t24000", f"{SHAPE_UUIDS[3]}\t48541")
    detail = _shape_step(wrong_memory).steps[-1].detail
    assert "7 of 8 GPU(s) confirmed usable" in detail
    assert f"CUDA device 3 ({SHAPE_UUIDS[3]}) has 48541 MiB, listed with 24564 MiB" in detail
    # every device reports the first card's UUID: one card, not eight
    one_uuid = "cuda\tcount\t8\n" + "".join(
        f"cuda\t{i}\tok\t{SHAPE_UUIDS[0]}\t24000\tNVIDIA GeForce RTX 4090\n" for i in range(8)
    )
    detail = _shape_step(one_uuid).steps[-1].detail
    unreadable = cuda_devices(SHAPE_LISTING, 8).replace(f"{SHAPE_UUIDS[2]}\t24000", f"{SHAPE_UUIDS[2]}\tlots")
    assert "reported no readable memory size" in _shape_step(unreadable).steps[-1].detail
    # one card behind eight devices counts once
    assert "1 of 8 GPU(s) confirmed usable" in detail
    assert "CUDA reports 1 GPU UUID(s) on more than one device" in detail
    assert "7 listed GPU(s) are no CUDA device" in detail


def test_gpu_count_keeps_the_confirmed_count_in_a_long_failure_record():
    """The record keeps a detail's last _TAIL_CHARS: a long diagnostic is cut at its end, not its count."""
    long_name = "NVIDIA " + "X" * 400
    devices = cuda_devices(SHAPE_LISTING, 8)
    for uuid in SHAPE_UUIDS[:4]:
        devices = devices.replace(f"{uuid}\t24000\tNVIDIA GeForce RTX 4090", f"{uuid}\t24000\t{long_name}")
    outcome = _shape_step(devices)
    assert outcome.failed_step == STEP_GPU_COUNT
    detail = outcome.steps[-1].as_record()["detail"]
    assert detail.startswith("expected 8 GPU(s), nvidia-smi -L listed 8 but 4 of 8 GPU(s) confirmed usable")


def test_gpu_count_keeps_the_usable_count_when_every_cuda_device_fails():
    failing = "cuda\tcount\t8\n" + "".join(f"cuda\t{i}\terror\tcuCtxCreate_v2 101\n" for i in range(8))
    detail = _shape_step(failing).steps[-1].as_record()["detail"]
    assert "0 of 8 GPU(s) confirmed usable" in detail and "; 6 more)" in detail


_FAKE_LIBCUDA = """
import ctypes, sys
sys.modules['torch'] = None
UUIDS = {uuids!r}
BROKEN = {broken!r}
class _Fake:
    def cuInit(self, flags): return 0
    def cuDeviceGetCount(self, ref): ref._obj.value = len(UUIDS); return 0
    def cuDeviceGet(self, ref, i): ref._obj.value = i; return 0
    def cuDeviceGetName(self, buf, size, dev): buf.value = b'NVIDIA GeForce RTX 4090'; return 0
    def cuDeviceTotalMem_v2(self, ref, dev): ref._obj.value = 24217 << 20; return 0
    def cuDeviceGetUuid(self, raw, dev):
        raw[:] = list(bytes.fromhex(UUIDS[dev.value][4:].replace('-', ''))); return 0
    def cuCtxCreate_v2(self, ref, flags, dev):
        if dev.value in BROKEN: return 101
        self.dev = dev.value
        ref._obj.value = 1; return 0
    def cuMemAlloc_v2(self, ref, size):
        # a device whose memory another process holds: CUDA_ERROR_OUT_OF_MEMORY
        if self.dev in globals().get('FULL', ()): return 2
        ref._obj.value = 1 << 20; return 0
    def cuMemsetD32_v2(self, ptr, value, n): self.value = value.value; return 0
    def cuMemcpyDtoH_v2(self, dst, src, n):
        for j in range(len(dst)): dst[j] = self.value
        return 0
    def cuCtxSynchronize(self): return 0
    def cuCtxDestroy_v2(self, ctx): return 0
ctypes.CDLL = lambda name: _Fake()
"""


def test_the_cuda_script_brings_up_each_device_and_prints_what_the_step_reads():
    """The script itself, over a stand-in libcuda: eight working cards pass, a card that takes no context
    is named."""
    for broken, verdict in (((), None), ((5,), STEP_GPU_COUNT)):
        script = _FAKE_LIBCUDA.format(uuids=list(SHAPE_UUIDS), broken=list(broken)) + module._CUDA_DEVICES_PY
        printed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
        outcome = _shape_step(printed)
        assert outcome.failed_step == verdict, outcome.steps[-1].detail
    assert "CUDA device 5 failed: cuCtxCreate_v2 101" in outcome.steps[-1].detail


_FAKE_TORCH = """
import types
class _Props:
    def __init__(self, raw, name, mib):
        self.uuid = types.SimpleNamespace(bytes=raw)
        self.name = name
        self.total_memory = mib << 20
class _Tensor:
    def __init__(self, value): self.value = value
    def __mul__(self, k): return _Tensor(self.value * k)
    def sum(self): return self
    def item(self): return self.value
_SEEN = {seen!r}
torch = types.ModuleType('torch')
torch.version = types.SimpleNamespace(cuda='12.8')
torch._C = types.SimpleNamespace(_CudaDeviceProperties=types.SimpleNamespace(uuid=None))
torch.int64 = 'int64'
torch.cuda = types.SimpleNamespace(
    device_count=lambda: len(_SEEN),
    get_device_properties=lambda i: _Props(
        bytes.fromhex(_SEEN[i][0][4:].replace('-', '')), _SEEN[i][1], _SEEN[i][2]
    ),
)
def _arange(n, device, dtype):
    if int(device.split(':')[1]) in globals().get('FULL', ()):
        raise RuntimeError('CUDA out of memory. Tried to allocate 8.00 MiB')
    return _Tensor(n * (n - 1) // 2)
torch.arange = _arange
sys.modules['torch'] = torch
"""


def test_the_cuda_script_checks_each_device_pytorch_sees():
    """The script's PyTorch half, over a stand-in torch: all eight cards as listed pass; one device of
    another model fails."""
    as_listed = [(u, "NVIDIA GeForce RTX 4090", 24217) for u in SHAPE_UUIDS]
    for seen, verdict in ((as_listed, None), ([(SHAPE_UUIDS[0], "NVIDIA RTX A6000", 48541)], STEP_GPU_COUNT)):
        script = (
            _FAKE_LIBCUDA.format(uuids=list(SHAPE_UUIDS), broken=[])
            + _FAKE_TORCH.format(seen=seen)
            + module._CUDA_DEVICES_PY
        )
        printed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
        assert "torch\tcount\t" in printed
        outcome = _shape_step(printed)
        assert outcome.failed_step == verdict, outcome.steps[-1].detail
    assert "PyTorch device 0" in outcome.steps[-1].detail


def test_a_device_whose_memory_a_filler_holds_passes_on_its_identity_only_beside_a_filler():
    """A Lium filler beside the probe can hold nearly all of a card's memory: the work there runs out of
    memory, so that device is judged on its identity alone, and only when the probe runs beside a filler."""
    as_listed = [(u, "NVIDIA GeForce RTX 4090", 24217) for u in SHAPE_UUIDS]
    script = (
        "FULL = [2, 6]\n"
        + _FAKE_LIBCUDA.format(uuids=list(SHAPE_UUIDS), broken=[])
        + _FAKE_TORCH.format(seen=as_listed)
        + module._CUDA_DEVICES_PY
    )
    printed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
    assert f"cuda\t2\tbusy\t{SHAPE_UUIDS[2]}\t" in printed and f"torch\t6\tbusy\t{SHAPE_UUIDS[6]}\t" in printed
    assert _shape_step(printed, beside_fillers=True).failed_step is None
    detail = _shape_step(printed).steps[-1].detail
    assert "6 of 8 GPU(s) confirmed usable" in detail and "no filler runs beside" in detail
    # the identity still has to match: a busy device of another model fails beside a filler too
    other = printed.replace(
        f"cuda\t2\tbusy\t{SHAPE_UUIDS[2]}\t24217\tNVIDIA GeForce RTX 4090",
        f"cuda\t2\tbusy\t{SHAPE_UUIDS[2]}\t48541\tNVIDIA RTX A6000",
    )
    assert other != printed
    detail = _shape_step(other, beside_fillers=True).steps[-1].detail
    assert "7 of 8 GPU(s) confirmed usable" in detail and "is a 'NVIDIA RTX A6000'" in detail
