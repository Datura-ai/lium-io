"""Observe only: the once-per-cycle SSH probe of every rented pod.

What one probe reads (``tcp_connect_fault``), which pods are probed and when the cycle's observations
say the outage is ours (``probe_rented_pods``), how they ride on the node's result (``attach_pod_ssh``),
and the observations-only result for a rented node the cycle has no result for (``pod_ssh_only_results``).
"""

from __future__ import annotations

import asyncio
import errno
import socket
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from helpers import build_state
from services.machine_spec_publisher import MachineSpecPublisher
from datura.requests.miner_requests import ExecutorSSHInfo
from protocol.vc_protocol.compute_requests import (
    ManualRentalInfo,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from protocol.vc_protocol.validator_requests import (
    ExecutorSpecRequest,
    PodSshObservation,
    PodSshResult,
)
from services.pod_ssh_probe import (
    EXECUTOR_RESULT_MISSING,
    attach_pod_ssh,
    fleet_is_ok,
    pod_ssh_only_results,
    probe_rented_pods,
)
from services.task.checks import rented_machine, rented_pod_ssh
from services.task.checks.rented_pod_ssh import ConnectOutcome, tcp_connect_fault
from services.task.checks.ssh_identification import is_ssh2_identification
from services.task.models import JobResult

from services import pod_ssh_probe

SSH2 = b"SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13\r\n"
JOB_BATCH_ID = "2026-09-25 10:15:00"
OBSERVED_AT = datetime(2026, 9, 25, 10, 16, tzinfo=UTC)


async def _serve(handler):
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


def _greet(payload: bytes):
    def handler(_reader, writer):
        writer.write(payload)
        writer.close()

    return handler


# --- one probe ------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_closed_port_is_refused_with_its_errno():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    closed_port = probe.getsockname()[1]
    probe.close()

    assert await tcp_connect_fault("127.0.0.1", closed_port, timeout=2.0) == ConnectOutcome(
        PodSshResult.REFUSED, errno.ECONNREFUSED
    )


@pytest.mark.asyncio
async def test_an_accept_then_close_is_no_banner():
    # docker-proxy accepts on the host while sshd inside the container is down
    server, port = await _serve(lambda _r, w: w.close())
    try:
        assert await tcp_connect_fault("127.0.0.1", port, timeout=2.0) == ConnectOutcome(
            PodSshResult.NO_BANNER
        )
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_a_connect_that_never_completes_is_timeout():
    async def hang(*_args, **_kwargs):
        await asyncio.sleep(10)

    with patch("services.task.checks.rented_pod_ssh.dial_public", new=hang):
        assert await tcp_connect_fault("127.0.0.1", 22, timeout=0.05) == ConnectOutcome(
            PodSshResult.TIMEOUT
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lost", "result"), [(2, PodSshResult.NO_BANNER), (3, PodSshResult.TIMEOUT)]
)
async def test_a_lost_connection_is_followed_by_a_new_one(lost, result):
    # NO_BANNER: this server accepts and closes, so the connect after the lost ones got through
    server, port = await _serve(lambda _r, w: w.close())
    real_dial = rented_pod_ssh.dial_public
    dials = []

    async def dial(*args):
        dials.append(args)
        if len(dials) <= lost:
            await asyncio.sleep(10)
        return await real_dial(*args)

    try:
        with patch("services.task.checks.rented_pod_ssh.dial_public", new=dial):
            assert await tcp_connect_fault("127.0.0.1", port, timeout=2.5) == ConnectOutcome(result)
    finally:
        server.close()
        await server.wait_closed()
    assert len(dials) == 3


@pytest.mark.asyncio
async def test_connect_and_key_exchange_share_one_deadline():
    accepted: list[asyncio.StreamWriter] = []
    silent, port = await _serve(lambda _r, w: accepted.append(w))
    real_dial = rented_pod_ssh.dial_public

    async def slow_dial(*args, **kwargs):
        await asyncio.sleep(0.2)
        return await real_dial(*args, **kwargs)

    loop = asyncio.get_running_loop()
    try:
        with patch("services.task.checks.rented_pod_ssh.dial_public", new=slow_dial):
            started = loop.time()
            outcome = await tcp_connect_fault("127.0.0.1", port, timeout=0.3)
            elapsed = loop.time() - started
    finally:
        for writer in accepted:
            writer.close()
        silent.close()
        await silent.wait_closed()

    assert outcome == ConnectOutcome(PodSshResult.NO_BANNER)
    assert 0.25 <= elapsed < 0.45, elapsed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(SSH2, id="identification_line_then_close"),
        pytest.param(b"Welcome\r\n" + SSH2, id="pre_banner_line_then_close"),
        pytest.param(b"SSH-1.99-OpenSSH_3.9p1\r\n", id="ssh_1.99"),
        pytest.param(b"HTTP/1.1 400 Bad Request\r\n\r\n", id="http"),
        pytest.param(b"SSH-2.0-OpenSSH_9.6p1", id="closed_before_the_line_ended"),
    ],
)
async def test_a_peer_that_does_not_finish_the_key_exchange_is_no_banner(payload):
    # the identification line alone no longer counts: only a received host key does
    server, port = await _serve(_greet(payload))
    try:
        assert (await tcp_connect_fault("127.0.0.1", port, timeout=2.0)).result is PodSshResult.NO_BANNER
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        (b"SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13\r\n", True),
        (b"SSH-2.0-dropbear_2024.85\n", True),
        (b"SSH-2.0-" + b"x" * 245 + b"\r\n", True),
        (b"SSH-2.0-" + b"x" * 246 + b"\r\n", False),
        (b"SSH-1.5-Cisco-1.25\r\n", False),
        (b"ssh-2.0-OpenSSH_9.6p1\r\n", False),
        (b"", False),
    ],
)
def test_is_ssh2_identification(line, ok):
    assert is_ssh2_identification(line) is ok


@pytest.mark.parametrize("port", [0, -1, 65536, 70000])
def test_a_mapped_port_outside_1_65535_is_read_as_no_mapped_port(port):
    # asyncio.open_connection raises OverflowError, not OSError, on such a port
    assert RentedPod(pod_id="p", container_name="c", ssh_port=port).ssh_port is None


# --- the cycle's probe ------------------------------------------------------------------------------------------


def _pod(pod_id: str, *, ssh_port: int | None = 40100, status: str | None = "RUNNING") -> RentedPod:
    return RentedPod(pod_id=pod_id, container_name=f"c-{pod_id}", ssh_port=ssh_port, status=status)


def _rented(
    executors: dict[str, list[RentedPod]], *, manual: tuple[str, ...] = ()
) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            uuid: RentedExecutor(
                miner_hotkey=f"hk-{uuid}",
                executor_ip_address=f"198.51.100.{i + 1}",
                executor_ip_port="9001",
                pods=pods,
            )
            for i, (uuid, pods) in enumerate(executors.items())
        },
        manual_rental_executors={
            uuid: ManualRentalInfo(gpu_model="H100", gpu_count=1) for uuid in manual
        },
    )


def _probe_with(outcomes: dict[tuple[str, int], ConnectOutcome]):
    calls: list[tuple[str, int]] = []

    async def fake(host: str, port: int, timeout: float) -> ConnectOutcome:
        calls.append((host, port))
        return outcomes.get((host, port), ConnectOutcome(PodSshResult.BANNER))

    return patch.object(pod_ssh_probe, "tcp_connect_fault", new=fake), calls


@pytest.mark.asyncio
async def test_every_pod_with_a_port_on_non_manual_nodes_is_probed_once_whatever_its_status(context_factory):
    rented = _rented(
        {
            "E1": [_pod("p1"), _pod("p2", ssh_port=40101, status="REBOOT_FAILED"), _pod("p3", ssh_port=None)],
            "E2": [_pod("p4", ssh_port=40200)],
            "MANUAL": [_pod("p5")],
        },
        manual=("MANUAL",),
    )
    fake, calls = _probe_with(
        {("198.51.100.2", 40200): ConnectOutcome(PodSshResult.REFUSED, errno.ECONNREFUSED)}
    )
    ctx = context_factory(ssh=AsyncMock())
    ctx.executor.address = rented.executors["E1"].executor_ip_address
    healthy = rented.executors["E1"].pods[0]
    pod_ssh_probe.cycle_ssh_probes.set({})
    with fake, patch.object(pod_ssh_probe, "datetime") as clock:
        clock.now.return_value = OBSERVED_AT
        observations = await probe_rented_pods(
            rented, timeout=1, concurrency=4, job_batch_id=JOB_BATCH_ID
        )
        await rented_machine._reopen_closed_ssh(ctx, healthy, healthy.container_name)

    ctx.ssh.run.assert_not_awaited()
    assert sorted(calls) == [("198.51.100.1", 40100), ("198.51.100.1", 40101), ("198.51.100.2", 40200)]
    assert observations == {
        "e1": [
            PodSshObservation(pod_id="p1", result=PodSshResult.BANNER, observed_at=OBSERVED_AT),
            PodSshObservation(pod_id="p2", result=PodSshResult.BANNER, observed_at=OBSERVED_AT),
        ],
        "e2": [
            PodSshObservation(pod_id="p4", result=PodSshResult.REFUSED, errno=111, observed_at=OBSERVED_AT)
        ],
    }


@pytest.mark.asyncio
async def test_one_ssh_probe_when_the_miner_and_rental_addresses_differ(context_factory, monkeypatch):
    monkeypatch.setattr(rented_machine.settings, "RENTED_POD_SSH_PROBE_ENABLED", True)
    server, port = await _serve(_greet(b""))
    token = pod_ssh_probe.cycle_ssh_probes.set({})
    try:
        pod = _pod("p1", ssh_port=port)
        rented = _rented({"e1": [pod]})
        rental = rented.executors["e1"]
        rental.executor_ip_address = "127.0.0.1"
        ctx = context_factory(ssh=AsyncMock(), miner_hotkey=rental.miner_hotkey, state=build_state(rented_data=rented))
        ctx.executor.uuid = "e1"
        ctx.executor.address = "127.0.0.2"
        with patch.object(rented_pod_ssh, "dial_public", wraps=rented_pod_ssh.dial_public) as dial:
            _, observations = await asyncio.gather(
                rented_machine._reopen_closed_ssh(ctx, pod, pod.container_name),
                probe_rented_pods(rented, timeout=2, concurrency=1, job_batch_id=JOB_BATCH_ID),
            )
    finally:
        pod_ssh_probe.cycle_ssh_probes.reset(token)
        server.close()
        await server.wait_closed()

    dial.assert_awaited_once_with("127.0.0.1", port)
    assert observations["e1"][0].result is PodSshResult.NO_BANNER
    ctx.ssh.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_most_of_the_fleet_silent_marks_every_observation_as_our_outage():
    rented = _rented({f"E{i}": [_pod(f"p{i}", ssh_port=40100 + i)] for i in range(6)})
    silent = {
        (f"198.51.100.{i + 1}", 40100 + i): ConnectOutcome(PodSshResult.TIMEOUT) for i in range(3)
    }
    fake, _ = _probe_with(silent)
    with fake:
        observations = await probe_rented_pods(
            rented, timeout=1, concurrency=2, job_batch_id=JOB_BATCH_ID
        )

    assert {o.fleet_ok for obs in observations.values() for o in obs} == {False}
    assert observations["e5"][0].result is PodSshResult.BANNER


@pytest.mark.asyncio
async def test_silent_pods_that_are_not_running_do_not_mark_our_outage():
    rented = _rented(
        {
            "E0": [_pod(f"r{i}", ssh_port=40100 + i) for i in range(5)],
            "E1": [_pod(f"s{i}", ssh_port=40200 + i, status="STOPPED") for i in range(6)],
        }
    )
    refused = {
        ("198.51.100.2", 40200 + i): ConnectOutcome(PodSshResult.REFUSED, errno.ECONNREFUSED)
        for i in range(6)
    }
    fake, calls = _probe_with(refused)
    with fake:
        observations = await probe_rented_pods(
            rented, timeout=1, concurrency=4, job_batch_id=JOB_BATCH_ID
        )

    assert len(calls) == 11
    assert {o.fleet_ok for obs in observations.values() for o in obs} == {True}
    assert {o.result for o in observations["e1"]} == {PodSshResult.REFUSED}


@pytest.mark.parametrize(
    ("results", "ok"),
    [
        ([PodSshResult.TIMEOUT] * 4, True),  # too few pods for a share to mean anything
        ([PodSshResult.BANNER] * 3 + [PodSshResult.REFUSED] * 2, True),
        (
            [PodSshResult.BANNER] * 3
            + [PodSshResult.REFUSED, PodSshResult.NO_BANNER, PodSshResult.TIMEOUT],
            False,
        ),
        ([], True),
    ],
)
def test_fleet_is_ok(results, ok):
    assert fleet_is_ok(results) is ok


@pytest.mark.asyncio
async def test_concurrency_bounds_the_probes_in_flight():
    rented = _rented({f"E{i}": [_pod(f"p{i}", ssh_port=40100 + i)] for i in range(10)})
    in_flight = peak = 0

    async def fake(host, port, timeout):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return ConnectOutcome(PodSshResult.BANNER)

    with patch.object(pod_ssh_probe, "tcp_connect_fault", new=fake):
        observations = await probe_rented_pods(
            rented, timeout=1, concurrency=3, job_batch_id=JOB_BATCH_ID
        )

    assert peak == 3
    assert len(observations) == 10


@pytest.mark.asyncio
async def test_no_rented_list_probes_nothing():
    assert await probe_rented_pods(None, timeout=1, concurrency=1, job_batch_id=JOB_BATCH_ID) == {}


# --- the results --------------------------------------------------------------------------------------------------


def _result(uuid: str, score: float = 1.0) -> JobResult:
    return JobResult(
        executor_info=ExecutorSSHInfo(
            uuid=uuid,
            address="198.51.100.9",
            port=9001,
            ssh_username="u",
            ssh_port=22,
            python_path="",
            root_dir="",
        ),
        score=score,
        job_score=score,
        job_batch_id=JOB_BATCH_ID,
        log_status="info",
        log_text="ok",
    )


def _obs(pod_id: str, result: PodSshResult = PodSshResult.BANNER) -> PodSshObservation:
    return PodSshObservation(pod_id=pod_id, result=result)


def test_observations_ride_on_the_nodes_result_whatever_the_uuids_case():
    with_pods, without = _result("E1-UPPER"), _result("e2")
    reported = attach_pod_ssh({"hk": [with_pods, without]}, {"e1-upper": [_obs("p1")]})

    assert with_pods.pod_ssh == [_obs("p1")]
    assert without.pod_ssh is None
    assert reported == {"e1-upper", "e2"}


def test_the_newer_observation_of_each_pod_stays_on_the_result():
    earlier, later = datetime(2026, 12, 29, 10, 0, tzinfo=UTC), datetime(2026, 12, 29, 10, 5, tzinfo=UTC)
    by_check = [
        PodSshObservation(pod_id="p1", result=PodSshResult.REFUSED, observed_at=later),
        PodSshObservation(pod_id="p2", result=PodSshResult.REFUSED, observed_at=earlier),
    ]
    by_cycle = [
        PodSshObservation(pod_id="p1", result=PodSshResult.BANNER, observed_at=earlier),
        PodSshObservation(pod_id="p2", result=PodSshResult.BANNER, observed_at=later),
    ]
    result = _result("e1")
    result.pod_ssh = by_check

    attach_pod_ssh({"hk": [result]}, {"e1": by_cycle})

    assert {seen.pod_id: seen.result for seen in result.pod_ssh} == {
        "p1": PodSshResult.REFUSED,
        "p2": PodSshResult.BANNER,
    }


def test_a_probed_node_without_a_result_gets_one_carrying_only_its_observations():
    rented = _rented({"E1": [_pod("p1")], "E2": [_pod("p2")], "E3": [_pod("p3")]})
    observations = {"e1": [_obs("p1")], "e2": [_obs("p2", PodSshResult.TIMEOUT)]}

    by_hotkey = pod_ssh_only_results(
        rented, observations, reported={"e1"}, job_batch_id=JOB_BATCH_ID
    )

    (result,) = by_hotkey["hk-E2"]
    assert list(by_hotkey) == ["hk-E2"]
    assert result.executor_info.uuid == "e2"
    assert (result.executor_info.address, result.executor_info.port) == ("198.51.100.2", 9001)
    assert (result.score, result.job_score, result.spec, result.gpu_count) == (0, 0, None, 0)
    assert result.validation_event.reason_code == EXECUTOR_RESULT_MISSING
    assert result.failure_reason_code == EXECUTOR_RESULT_MISSING
    assert result.availability_errors is None  # [] would clear the node's stored errors
    assert result.scored_at is None and result.is_successful is False
    assert result.pod_ssh == [_obs("p2", PodSshResult.TIMEOUT)]


def test_a_node_that_left_the_rented_list_gets_nothing():
    assert (
        pod_ssh_only_results(
            _rented({}), {"e9": [_obs("p9")]}, reported=set(), job_batch_id=JOB_BATCH_ID
        )
        == {}
    )


@pytest.mark.asyncio
async def test_a_later_node_check_preserves_each_pods_ssh_observation_time():
    rented = _rented({"E1": [_pod("p1"), _pod("p2", ssh_port=40101)]})
    result = _result("e1")
    result.check_started_at = OBSERVED_AT.replace(minute=19)
    result.host_runtime_fault = True
    service = MachineSpecPublisher(AsyncMock())

    async def answer(host, port, timeout):
        clock.now.return_value = OBSERVED_AT if port == 40100 else OBSERVED_AT.replace(minute=18)
        return ConnectOutcome(PodSshResult.BANNER)

    with patch.object(pod_ssh_probe, "datetime") as clock, patch.object(
        pod_ssh_probe, "tcp_connect_fault", new=answer
    ):
        observations = await probe_rented_pods(rented, timeout=1, concurrency=1, job_batch_id=JOB_BATCH_ID)
    attach_pod_ssh({"hk": [result]}, observations)
    with patch("services.machine_spec_publisher.settings.DRY_RUN", False):
        await service.publish_machine_specs([result], "hk", "ck")

    payload = service.redis_service.publish.call_args.args[1]
    assert payload["check_started_at"] == result.check_started_at.isoformat()
    assert [obs["observed_at"] for obs in payload["pod_ssh"]] == [
        "2026-09-25T10:16:00Z",
        "2026-09-25T10:18:00Z",
    ]


@pytest.mark.asyncio
async def test_the_published_spec_carries_the_observations_and_the_backend_reads_them():

    result = pod_ssh_only_results(
        _rented({"E2": [_pod("p2")]}),
        {
            "e2": [
                _obs("p2", PodSshResult.REFUSED).model_copy(
                    update={"errno": 111, "fleet_ok": False}
                )
            ]
        },
        reported=set(),
        job_batch_id=JOB_BATCH_ID,
    )["hk-E2"]
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(
            service, result, "hk-E2", "ck-E2", is_whole_miner_batch=False
        )

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["pod_ssh"] == [
        {"pod_id": "p2", "result": "refused", "errno": 111, "fleet_ok": False, "observed_at": None}
    ]
    assert payload["batch_total"] is None and payload["scored_at"] is None
    spec = ExecutorSpecRequest(
        **{k: v for k, v in payload.items() if k in ExecutorSpecRequest.model_fields},
        validator_hotkey="v",
    )
    assert spec.pod_ssh[0].result is PodSshResult.REFUSED
    assert spec.validation_event.reason_code == EXECUTOR_RESULT_MISSING


@pytest.mark.asyncio
async def test_the_published_spec_carries_the_ssh_host_key():

    results = pod_ssh_only_results(
        _rented({"E2": [_pod("p2")]}),
        {"e2": [_obs("p2")]},
        reported=set(),
        job_batch_id=JOB_BATCH_ID,
    )["hk-E2"]
    results[0].executor_info.ssh_host_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey root@node"
    results[0].ssh_host_key_verified = True
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(
            service, results, "hk-E2", "ck-E2", is_whole_miner_batch=False
        )

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["ssh_host_key"] == "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey root@node"
    spec = ExecutorSpecRequest(
        **{k: v for k, v in payload.items() if k in ExecutorSpecRequest.model_fields},
        validator_hotkey="v",
    )
    assert spec.ssh_host_key == payload["ssh_host_key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [True, False])
async def test_the_published_spec_carries_host_runtime_fault(fault):
    # DAH-5651: JobResult -> the published payload -> both the validator's and lium_protocol's ExecutorSpecRequest
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lium_protocol"))
    from lium_protocol.validator_to_backend import ExecutorSpecRequest as WireExecutorSpecRequest

    result = _result("e3").model_copy(update={"host_runtime_fault": fault})
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(service, [result], "hk-E3", "ck-E3", is_whole_miner_batch=False)

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["host_runtime_fault"] is fault
    for model in (ExecutorSpecRequest, WireExecutorSpecRequest):
        spec = model(**{k: v for k, v in payload.items() if k in model.model_fields}, validator_hotkey="v")
        assert spec.host_runtime_fault is fault


@pytest.mark.asyncio
@pytest.mark.parametrize("down", [True, False])
async def test_the_published_spec_carries_sysbox_daemon_down_apart_from_host_runtime_fault(down):
    # JobResult -> the published payload -> both ExecutorSpecRequest models; it never turns into host_runtime_fault
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lium_protocol"))
    from lium_protocol.validator_to_backend import ExecutorSpecRequest as WireExecutorSpecRequest

    result = _result("e4").model_copy(update={"sysbox_daemon_down": down})
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(service, [result], "hk-E4", "ck-E4", is_whole_miner_batch=False)

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["sysbox_daemon_down"] is down
    assert payload["host_runtime_fault"] is False
    for model in (ExecutorSpecRequest, WireExecutorSpecRequest):
        spec = model(**{k: v for k, v in payload.items() if k in model.model_fields}, validator_hotkey="v")
        assert spec.sysbox_daemon_down is down
        assert spec.host_runtime_fault is False


@pytest.mark.asyncio
async def test_an_unverified_ssh_host_key_is_not_forwarded():

    results = pod_ssh_only_results(
        _rented({"E2": [_pod("p2")]}),
        {"e2": [_obs("p2")]},
        reported=set(),
        job_batch_id=JOB_BATCH_ID,
    )["hk-E2"]
    results[0].executor_info.ssh_host_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey root@node"
    assert results[0].ssh_host_key_verified is False
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(
            service, results, "hk-E2", "ck-E2", is_whole_miner_batch=False
        )

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["ssh_host_key"] is None
