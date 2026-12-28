import asyncio
import re
from types import SimpleNamespace

import pytest

from services.executor_connectivity.models import ContainerStartResult, PortPair
from services.executor_connectivity.port_verifiers import FallbackVerifier, SemiBatchVerifier


CONTAINER_STARTED = ContainerStartResult(ok=True, container_id="c", status="Up")


@pytest.mark.asyncio
async def test_semi_batch_fails_a_chunk_that_does_not_answer_in_time(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(20)]

    async def slow_then_ok(_ssh, name, *_args):
        if runner.run.await_count == 1:
            await asyncio.sleep(5)
        return CONTAINER_STARTED

    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(side_effect=slow_then_ok)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda _h, chunk, *_a: (chunk, []))
    verifier = SemiBatchVerifier(port_tester, runner)
    mocker.patch.object(SemiBatchVerifier, "CHUNK_TIMEOUT_SEC", 0.1)

    successful, failed = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert failed == ports[:10]
    assert successful == ports[10:]


@pytest.mark.asyncio
async def test_semi_batch_publishes_a_mapped_port_on_the_host_port_the_router_forwards_to(mocker):
    # port_mappings: the router forwards external 40000 to host port 9000, where a rental pod binds
    ports = [PortPair(9000, 40000)]
    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(return_value=CONTAINER_STARTED)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda _h, chunk, *_a: (chunk, []))

    await SemiBatchVerifier(port_tester, runner).verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert runner.run.await_args.args[3] == "-p 9000:9000"



@pytest.mark.asyncio
async def test_semi_batch_one_busy_host_port_fails_only_itself(mocker):
    # review: a rental started after selection holds host port 9003; docker refused its whole chunk and the
    # cycle kept one verified port of eleven
    ports = [PortPair(9000 + i, 40000 + i) for i in range(11)]

    async def run(_ssh, _name, _script, publish_flags, _timeout):
        if "-p 9003:" in publish_flags:
            return ContainerStartResult(
                ok=False,
                container_id=None,
                status="docker: Error response from daemon: driver failed programming external connectivity on "
                "endpoint port_test_pub_x: Bind for 0.0.0.0:9003 failed: port is already allocated.",
            )
        return CONTAINER_STARTED

    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(side_effect=run)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda _h, chunk, *_a: (chunk, []))

    successful, failed = await SemiBatchVerifier(port_tester, runner).verify(
        ports, ssh_client=mocker.Mock(), host="1.2.3.4"
    )

    assert failed == [ports[3]]
    assert set(successful) == set(ports) - {ports[3]} and len(successful) == 10


@pytest.mark.asyncio
async def test_semi_batch_a_start_failure_naming_no_chunk_port_fails_the_chunk(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(3)]
    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(
        return_value=ContainerStartResult(ok=False, container_id=None, status="Bind for 0.0.0.0:9500 failed")
    )
    port_tester = mocker.Mock()

    successful, failed = await SemiBatchVerifier(port_tester, runner).verify(
        ports, ssh_client=mocker.Mock(), host="1.2.3.4"
    )

    assert (successful, failed) == ([], ports)
    assert runner.run.await_count == 1

@pytest.mark.asyncio
async def test_fallback_stops_when_a_container_start_hangs(mocker):
    # DAH-5419: a stuck docker daemon held the start until the task was dropped with no result
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]

    async def ok_then_hang(*_args):
        if runner.run.await_count > 1:
            await asyncio.sleep(5)
        return CONTAINER_STARTED

    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(side_effect=ok_then_hang)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_one = mocker.AsyncMock(return_value=True)
    mocker.patch.object(FallbackVerifier, "START_TIMEOUT_SEC", 0.1)

    successful, failed = await FallbackVerifier(port_tester, runner).verify(
        ports, ssh_client=mocker.Mock(), host="1.2.3.4"
    )

    assert successful == ports[:1]
    assert failed == ports[1:]
    assert runner.run.await_count == 2


@pytest.mark.asyncio
async def test_dind_probe_fails_when_its_container_start_hangs(mocker):
    # DAH-5419: the DinD start runs on the same daemon right after the fallback, so it needs its own bound
    from services.executor_connectivity import dind_probe

    commands = []

    async def run(cmd):
        commands.append(cmd)
        if "docker run" in cmd:
            await asyncio.sleep(5)
        return mocker.Mock(exit_status=0, stdout="", stderr="")

    ssh_service = mocker.Mock()
    ssh_service.generate_keypair = mocker.Mock(return_value=("private", "public"))
    mocker.patch.object(dind_probe, "DIND_RUN_TIMEOUT_SECONDS", 0.1)
    mocker.patch.object(dind_probe, "DIND_RUN_SSH_GRACE_SECONDS", 0)

    result = await asyncio.wait_for(  # without the bound the start would hold the probe for the full 5 s
        dind_probe.DindVerifier(ssh_service).verify(
            PortPair(9000, 9000),
            ssh_client=mocker.Mock(run=run),
            host="1.2.3.4",
            container_name_prefix="container_x",
            sysbox=False,
        ),
        2,
    )

    assert result.success is False
    assert any("docker run" not in c for c in commands)  # the probe container is still removed


@pytest.mark.asyncio
async def test_dind_start_is_killed_on_the_node_before_the_container_is_removed(mocker):
    # DAH-5419 review: a late remote start must not create the container after the removal, so the node's
    # own `timeout` ends the CLI and the removal runs only once that command has returned
    from services.executor_connectivity import dind_probe

    commands = []

    async def run(cmd):
        commands.append(cmd)
        if "docker run" in cmd:
            return mocker.Mock(exit_status=137, stdout="", stderr="")  # killed by timeout -s KILL
        return mocker.Mock(exit_status=0, stdout="", stderr="")

    ssh_service = mocker.Mock()
    ssh_service.generate_keypair = mocker.Mock(return_value=("private", "public"))

    result = await dind_probe.DindVerifier(ssh_service).verify(
        PortPair(9000, 9000),
        ssh_client=mocker.Mock(run=run),
        host="1.2.3.4",
        container_name_prefix="container_x",
        sysbox=False,
    )

    assert result.success is False
    assert commands[0].startswith(f"timeout -s KILL {dind_probe.DIND_RUN_TIMEOUT_SECONDS} /usr/bin/docker run ")
    assert re.search(r"docker rm -fv container_x_9000_[0-9a-f]{8}$", commands[-1])
    # the name the run created is the one removed
    assert re.search(r"--name (container_x_9000_[0-9a-f]{8}) ", commands[0]).group(1) in commands[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_exit", "connect_error", "fault"),
    [
        (0, ConnectionRefusedError(), True),  # started, sshd never answered
        (0, TimeoutError(), True),
        (125, None, False),  # dockerd refused the run
        (0, RuntimeError("ours"), False),  # the validator's own error
        (0, None, False),  # sshd answered
    ],
    ids=["sshd_refused", "sshd_timeout", "run_refused", "validator_error", "ok"],
)
async def test_host_runtime_fault_only_when_the_started_container_never_answers(
    mocker, run_exit, connect_error, fault
):
    # DAH-5651 review: a refused `docker run` or our own error is not a failing host runtime
    from contextlib import asynccontextmanager

    from services.executor_connectivity import dind_probe

    async def run(cmd):
        return mocker.Mock(exit_status=run_exit if "docker run" in cmd else 0, stdout="", stderr="")

    @asynccontextmanager
    async def answered():
        yield mocker.Mock()

    async def connect(*args, **kwargs):
        if connect_error is not None:
            raise connect_error
        return answered()

    ssh_service = mocker.Mock()
    ssh_service.generate_keypair = mocker.Mock(return_value=("private", "public"))
    mocker.patch.object(dind_probe.asyncssh, "import_private_key")
    verifier = dind_probe.DindVerifier(ssh_service)
    mocker.patch.object(verifier, "_connect_retrying_until_sshd_answers", side_effect=connect)

    result = await verifier.verify(
        PortPair(9000, 9000),
        ssh_client=mocker.Mock(run=run),
        host="1.2.3.4",
        container_name_prefix="container_x",
        sysbox=False,
    )

    assert result.success is (connect_error is None and run_exit == 0)
    assert result.sshd_never_answered is fault


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_to_deadline, expected", [(60.5, 60), (-100, 30), (1000, 180)])
async def test_dind_start_ends_within_the_cycle_time_budget(mocker, seconds_to_deadline, expected):
    # 5bf1770f 3 Nov: a 180 s create after the port fallback left the cycle no time to report, so it was dropped
    import time

    from services.executor_connectivity import dind_probe

    commands = []

    async def run(cmd):
        commands.append(cmd)
        return mocker.Mock(exit_status=137 if "docker run" in cmd else 0, stdout="", stderr="")

    ssh_service = mocker.Mock()
    ssh_service.generate_keypair = mocker.Mock(return_value=("private", "public"))

    await dind_probe.DindVerifier(ssh_service).verify(
        PortPair(9000, 9000),
        ssh_client=mocker.Mock(run=run),
        host="1.2.3.4",
        container_name_prefix="container_x",
        sysbox=False,
        deadline_monotonic=time.monotonic() + seconds_to_deadline,
    )

    assert commands[0].startswith(f"timeout -s KILL {expected} /usr/bin/docker run ")


def _batch_verifier(mocker, test_many, external=None):
    from services.executor_connectivity.port_verifiers import BatchVerifier

    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(return_value=CONTAINER_STARTED)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=test_many)
    mocker.patch.object(BatchVerifier, "REPROBE_DELAY_SEC", 0)
    # Yield between simulated attempts without waiting for the two-second retry delay.
    verifier_asyncio = SimpleNamespace(**vars(asyncio))
    verifier_asyncio.sleep = lambda delay: asyncio.sleep(0 if delay == 2 else delay)
    mocker.patch("services.executor_connectivity.port_verifiers.asyncio", verifier_asyncio)
    return BatchVerifier(port_tester, runner, external), port_tester


@pytest.mark.asyncio
async def test_batch_reprobes_missed_ports_once_when_most_fail(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    calls = []

    def late_listeners(_h, probed, *_a):
        calls.append(list(probed))
        return (probed[:1], probed[1:]) if len(calls) == 1 else (probed, [])

    verifier, _ = _batch_verifier(mocker, late_listeners)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert calls == [ports, ports[1:]]
    assert sorted(result.successful, key=lambda p: p.internal) == ports
    assert result.failed == []


@pytest.mark.asyncio
async def test_batch_does_not_reprobe_when_most_ports_pass(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    verifier, port_tester = _batch_verifier(mocker, lambda _h, probed, *_a: (probed[:8], probed[8:]))

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert port_tester.test_many.await_count == 1
    assert result.failed == ports[8:]


@pytest.mark.asyncio
async def test_batch_late_bind_with_enforced_outside_prober_is_not_externally_blocked(mocker):
    from core.config import settings

    mocker.patch.object(settings, "EXTERNAL_PORT_PROBE_ENFORCE", True)
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    calls = []

    def late_listeners(_h, probed, *_a):
        calls.append(list(probed))
        return (probed[:1], probed[1:]) if len(calls) == 1 else (probed, [])

    external = mocker.Mock()
    # the outside prober is refused: the listeners were not bound yet
    external.reached = mocker.AsyncMock(return_value=[])
    sample_late_ports = lambda ps, k: ps[1 : 1 + k]  # noqa: E731
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", sample_late_ports)
    verifier, _ = _batch_verifier(mocker, late_listeners, external)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external != "blocked"
    assert sorted(result.successful, key=lambda p: p.internal) == ports


@pytest.mark.asyncio
async def test_batch_reprobes_two_of_three_below_the_port_floor(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(3)]
    calls = []

    def late_listeners(_h, probed, *_a):
        calls.append(list(probed))
        return (probed[:2], probed[2:]) if len(calls) == 1 else (probed, [])

    verifier, _ = _batch_verifier(mocker, late_listeners)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert calls == [ports, ports[2:]]
    assert sorted(result.successful, key=lambda p: p.internal) == ports


@pytest.mark.asyncio
async def test_batch_reprobe_gives_up_after_its_budget(mocker):
    from services.executor_connectivity.port_verifiers import BatchVerifier

    ports = [PortPair(9000 + i, 9000 + i) for i in range(3)]
    verifier, port_tester = _batch_verifier(mocker, lambda _h, probed, *_a: ([], probed))

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    # each of the 2 attempts: one probe plus REPROBE_ROUNDS re-probes, then the attempt fails
    assert port_tester.test_many.await_count == 2 * (1 + BatchVerifier.REPROBE_ROUNDS)
    assert result.successful == [] and result.failed == ports


@pytest.mark.asyncio
async def test_batch_reprobes_late_host_listeners_when_only_the_published_sample_answered(mocker):
    # DAH-5699: the 3 sampled ports answered on the published container, which met the floor and skipped the
    # re-probe, then the attempt failed because no host listener had answered yet
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    external = mocker.Mock()
    external.reached = mocker.AsyncMock(return_value=ports[:3])
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    calls = []

    def late_listeners(_h, probed, *_a):
        calls.append(list(probed))
        return ([], probed) if len(calls) == 1 else (probed, [])

    verifier, _ = _batch_verifier(mocker, late_listeners, external)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert verifier.runner.run.await_count == 2  # one attempt: its published and host-listener containers
    assert calls == [ports[3:], ports[3:]]
    assert sorted(result.successful, key=lambda p: p.internal) == ports


@pytest.mark.asyncio
async def test_batch_caps_the_reprobe_when_only_the_published_sample_answers(mocker):
    # a host that drops its host ports (ufw default deny) never answers the host listener: it gets a short
    # re-probe, not the full below-floor budget, before the semi-batch tier
    from services.executor_connectivity.port_verifiers import BatchVerifier

    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    external = mocker.Mock()
    external.reached = mocker.AsyncMock(return_value=ports[:3])
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    verifier, port_tester = _batch_verifier(mocker, lambda _h, probed, *_a: ([], probed), external)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    # the first probe of each attempt comes from the outside prober
    assert port_tester.test_many.await_count == 2 * BatchVerifier.SAMPLE_ONLY_REPROBE_ROUNDS
    assert result.successful == []


@pytest.mark.asyncio
async def test_batch_retries_locally_when_the_prober_loses_the_host_replies(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    consumed = set()

    def reached(_host, asked, token):
        if asked == ports[:3]:
            return asked
        consumed.add(token)  # the host listeners answered once before the request failed
        return None

    def local(_host, asked, token, _log_ctx):
        return ([], asked) if token in consumed else (asked, [])

    external = mocker.Mock(reached=mocker.AsyncMock(side_effect=reached))
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    verifier, _ = _batch_verifier(mocker, local, external)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == ports and result.external == "passed"
    assert [c.args[1] for c in external.reached.await_args_list] == [ports[:3], ports[3:], ports[:3]]


@pytest.mark.parametrize("deadline", [False, True])
@pytest.mark.asyncio
async def test_batch_keeps_finished_chunks_when_one_reply_is_lost(mocker, deadline):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(3 + 64 + 64)]

    async def reached(_host, asked, token):
        if asked != ports[67:]:
            return asked[:3]  # the published sample and three host ports
        if deadline:
            await asyncio.Event().wait()
        return None

    def local(_host, asked, token, _log_ctx):
        # Only the fresh listener can answer after the outside prober consumed the first one.
        return (asked, []) if verifier.runner.run.await_count == 3 else ([], asked)

    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    verifier, _ = _batch_verifier(mocker, local, mocker.Mock(reached=reached))
    verifier.ATTEMPT_TIMEOUT_SEC = 0.2

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=6 if deadline else 9)

    assert result.successful == ports[:6] + ([] if deadline else ports[67:])
    assert result.failed == (ports[6:] if deadline else ports[6:67])
    assert result.external == "passed" and verifier.runner.run.await_count == (2 if deadline else 3)


@pytest.mark.asyncio
async def test_batch_runs_attempt_2_when_the_deadline_fires_below_min_ports(mocker):
    # DAH-5699: ports that answered before the deadline are kept only when they meet min_ports;
    # one of the 3 needed would fail the port check, so attempt 2 and the slower tiers still run
    from services.executor_connectivity.port_verifiers import BatchVerifier

    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]

    async def one_then_past_the_deadline(_h, probed, *_a):
        if port_tester.test_many.await_count > 1:
            await asyncio.sleep(5)
        return probed[:1], probed[1:]

    verifier, port_tester = _batch_verifier(mocker, one_then_past_the_deadline)
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.2)

    await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=3)

    assert verifier.runner.run.await_count == 2  # attempt 2 started its own container


@pytest.mark.asyncio
async def test_batch_reprobes_past_the_floor_up_to_the_ports_a_split_node_needs(mocker):
    ports = [PortPair(9000 + i, 9000 + i) for i in range(24)]
    calls = []

    def late_listeners(_h, probed, *_a):
        calls.append(list(probed))
        return (probed[:20], probed[20:]) if len(calls) == 1 else (probed, [])

    verifier, _ = _batch_verifier(mocker, late_listeners)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=24)

    assert calls == [ports, ports[20:]]
    assert len(result.successful) == 24


@pytest.mark.asyncio
async def test_batch_is_start_hung_only_when_every_attempt_times_out_inside_the_container_start(mocker):
    # DAH-5682: a stuck Docker never returns `docker run`; both 60 s attempts end there
    from services.executor_connectivity.port_verifiers import BatchVerifier

    async def hang(*_args):
        await asyncio.sleep(5)

    verifier, _ = _batch_verifier(mocker, lambda _h, probed, *_a: ([], probed))
    verifier.runner.run.side_effect = hang
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.1)
    mocker.patch.object(BatchVerifier, "HUNG_START_MIN_SEC", 0.05)

    result = await verifier.verify([PortPair(9000, 9000)], ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.start_hung
    assert verifier.runner.run.await_count == 2


@pytest.mark.asyncio
async def test_batch_is_not_start_hung_when_the_container_started_and_the_ports_timed_out(mocker):
    from services.executor_connectivity.port_verifiers import BatchVerifier

    async def slow_ports(_h, probed, *_a):
        await asyncio.sleep(5)

    verifier, _ = _batch_verifier(mocker, slow_ports)
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.1)

    result = await verifier.verify([PortPair(9000, 9000)], ssh_client=mocker.Mock(), host="1.2.3.4")

    assert not result.start_hung
    assert result.successful == []


@pytest.mark.asyncio
async def test_batch_is_not_start_hung_when_a_slow_outside_start_left_the_batch_start_no_time(mocker):
    # DAH-5682: the outside probe's container used most of each attempt; the batch start was cut off seconds in
    from services.executor_connectivity.port_verifiers import BatchVerifier

    async def slow_then_hang(_ssh, name, *_args):
        await asyncio.sleep(0.08 if name.startswith("port_test_out_") else 5)
        return CONTAINER_STARTED

    external = mocker.Mock()
    external.reached = mocker.AsyncMock(return_value=None)
    verifier, _ = _batch_verifier(mocker, lambda _h, probed, *_a: ([], probed), external)
    verifier.runner.run.side_effect = slow_then_hang
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.1)
    mocker.patch.object(BatchVerifier, "HUNG_START_MIN_SEC", 0.05)

    result = await verifier.verify([PortPair(9000 + i, 9000 + i) for i in range(5)], ssh_client=mocker.Mock(), host="1.2.3.4")

    assert not result.start_hung


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            TimeoutError(),
            "ssh to port 20000: connect timed out; check the forwarding of that port, and that "
            "no router or firewall flood protection blocks our checks",
        ),
        (ConnectionRefusedError(), "ssh to port 20000: ConnectionRefusedError"),
        (OSError("Connection lost"), "ssh to port 20000: Connection lost"),
    ],
)
def test_the_provider_sees_the_port_and_why_ssh_failed(error, expected):
    # a provider report: a connect timeout has no text, so the notice read "(ssh: )"
    from services.executor_connectivity.dind_probe import describe_ssh_error

    assert describe_ssh_error(error, PortPair(22, 20000)) == expected


@pytest.mark.asyncio
async def test_batch_keeps_verified_ports_when_cleanup_passes_the_attempt_timeout(mocker):
    # DAH-5868: 297 of 300 ports answered near the end of the 60 s, then the cleanup crossed it
    from services.executor_connectivity.port_verifiers import BatchVerifier

    ports = [PortPair(9000 + i, 9000 + i) for i in range(10)]
    verifier, _ = _batch_verifier(mocker, lambda _h, probed, *_a: (probed[:7], probed[7:]))
    cleanup_calls = []

    async def slow_cleanup(*_args):
        cleanup_calls.append(1)
        await asyncio.sleep(0.3)  # longer than the attempt timeout below

    verifier.runner.cleanup.side_effect = slow_cleanup
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.1)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == ports[:7]
    assert verifier.runner.run.await_count == 1  # no second attempt, no fallback tier
    assert len(cleanup_calls) == 1  # the batch container is removed once, after the attempt


@pytest.mark.asyncio
async def test_two_probes_on_one_port_never_share_a_container_name(mocker):
    # a second probe on the same host and port (another validator or lane) removed a live probe's container by its
    # shared name, so the first probe's sshd "never answered" and its log read said "No such container"
    from services.executor_connectivity import dind_probe

    names = []

    async def run(cmd):
        if "docker run" in cmd:
            names.append(re.search(r"--name (\S+) ", cmd).group(1))
            return mocker.Mock(exit_status=125, stdout="", stderr="refused")
        return mocker.Mock(exit_status=0, stdout="", stderr="")

    ssh_service = mocker.Mock()
    ssh_service.generate_keypair = mocker.Mock(return_value=("private", "public"))
    for _ in range(2):
        await dind_probe.DindVerifier(ssh_service).verify(
            PortPair(9000, 9000), ssh_client=mocker.Mock(run=run), host="1.2.3.4", container_name_prefix="container_x", sysbox=False
        )

    assert len(names) == 2 and names[0] != names[1]
    assert all(name.startswith("container_x_9000_") for name in names)  # rentals still clear probes by the prefix
