import asyncio
import importlib.util
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from services.executor_connectivity.external_probe import ExternalPortProbe
from services.executor_connectivity.models import (
    BatchResult,
    ContainerStartResult,
    DindProbeResult,
    PortPair,
    PortProbeResult,
)
from services.executor_connectivity.orchestrator import ConnectivityOrchestrator
from services.executor_connectivity.port_probe import PortProbe
from services.executor_connectivity.port_verifiers import BatchVerifier, ContainerStartWatch
from services.node_host import NodeHostError

from core.config import settings

PORTS = [PortPair(9000 + i, 9000 + i) for i in range(5)]


def _verifier(mocker, reached):
    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(return_value=ContainerStartResult(ok=True, container_id="c", status="Up"))
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda host, tested, token, log_ctx=None: (tested, []))
    external = mocker.Mock(spec=ExternalPortProbe)
    external.reached = mocker.AsyncMock(side_effect=lambda host, sample, token: reached(sample))
    return BatchVerifier(port_tester, runner, external), port_tester


@pytest.mark.parametrize("enforce", [True, False])
@pytest.mark.asyncio
async def test_batch_reports_ports_that_answer_only_the_validator_whatever_the_flag(mocker, enforce):
    # the verdict is PortConnectivityCheck's; the batch only reports the reading and keeps the validator's ports
    mocker.patch.object(settings, "EXTERNAL_PORT_PROBE_ENFORCE", enforce)
    verifier, _ = _verifier(mocker, lambda sample: [])

    result = await verifier.verify(PORTS, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external == "blocked"
    assert result.successful == PORTS


@pytest.mark.asyncio
async def test_batch_counts_ports_the_outside_prober_reached_without_fetching_them_again(mocker):
    verifier, port_tester = _verifier(mocker, lambda sample: sample)

    result = await verifier.verify(PORTS, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external == "passed"
    assert sorted(result.successful, key=lambda p: p.internal) == PORTS
    port_tester.test_many.assert_not_called()


@pytest.mark.asyncio
async def test_the_validator_tests_only_the_ports_whose_outside_request_failed(mocker):
    # a home router blocks the address that opens about 15 ports; an outside miss is not tried again from ours
    ports = [PortPair(9000 + i, 9000 + i) for i in range(3 + 64 + 10)]

    def reached(asked):
        if len(asked) == 10:
            return None  # the prober itself failed for this request
        return asked[1:] if len(asked) == 64 else asked

    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    verifier, port_tester = _verifier(mocker, reached)

    result = await verifier.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert [call.args[1] for call in port_tester.test_many.await_args_list] == [ports[67:]]
    assert result.failed == [ports[3]]
    assert result.successful == ports[:3] + ports[4:]


@pytest.mark.asyncio
async def test_queued_chunks_leave_room_for_a_published_sample(mocker):
    from services.executor_connectivity import port_verifiers

    slots = asyncio.Semaphore(2)
    mocker.patch.object(port_verifiers, "_PROBE_SLOTS", slots)
    mocker.patch.object(port_verifiers, "_CHUNK_SLOTS", asyncio.Semaphore(1))
    ports = [PortPair(9000 + i, 9000 + i) for i in range(3 + 64 + 10)]
    other, _ = _verifier(mocker, lambda sample: sample if slots.locked() else None)
    samples = []

    async def reached(host, asked, token):
        if len(asked) > 3:
            # A second node needs its sample while this chunk is still in flight and the next is queued.
            result = await other.verify(PORTS[:3], ssh_client=mocker.Mock(), host="5.6.7.8")
            samples.append(result.external)
        return asked

    batch, _ = _verifier(mocker, None)
    batch.external_probe.reached.side_effect = reached
    await asyncio.wait_for(batch.verify(ports, ssh_client=mocker.Mock(), host="1.2.3.4"), 1)

    assert samples == ["passed", "passed"]


@pytest.mark.asyncio
async def test_batch_skips_the_validator_fetch_when_the_prober_reached_every_port(mocker):
    verifier, port_tester = _verifier(mocker, lambda sample: sample)

    result = await verifier.verify(PORTS[:3], ssh_client=mocker.Mock(), host="1.2.3.4")

    assert sorted(result.successful, key=lambda p: p.internal) == PORTS[:3]
    port_tester.test_many.assert_not_called()


@pytest.mark.asyncio
async def test_outside_prober_fetches_ports_published_through_docker_not_the_host_network(mocker):
    # DAH-5597: a renter's pod port goes through docker's DNAT/FORWARD path, a --network=host listener does not
    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(return_value=ContainerStartResult(ok=True, container_id="c", status="Up"))
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda host, tested, token, log_ctx=None: (tested, []))
    external = mocker.Mock(spec=ExternalPortProbe)

    async def reached(host, sample, token):
        if sample != PORTS[:3]:
            return sample  # the later request, to the host listener
        # the published listener is the only one up while the prober fetches
        assert [call.args[3] for call in runner.run.await_args_list] == [
            " ".join(f"-p {p.internal}:{p.internal}" for p in sample)
        ]
        return sample

    external.reached = mocker.AsyncMock(side_effect=reached)
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])

    result = await BatchVerifier(port_tester, runner, external).verify(PORTS, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external == "passed" and result.successful == PORTS
    (_, out_name, _, _, _), (_, host_name, host_script, network, _) = (c.args for c in runner.run.await_args_list)
    assert network == "host"
    assert "for port in 9003 9004;" in host_script  # the sampled ports are not bound twice
    assert [c.args[1] for c in runner.cleanup.await_args_list] == [out_name, host_name]


@pytest.mark.parametrize("outside", ["passed", "blocked"])
@pytest.mark.asyncio
async def test_a_host_that_answers_only_published_ports_still_reaches_the_semi_batch_tier(mocker, outside):
    # DAH-5597: INPUT dropped, published ports forwarded: the host batch verifies nothing, the published sample answers
    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(return_value=ContainerStartResult(ok=True, container_id="c", status="Up"))
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(
        side_effect=lambda host, tested, token, log_ctx=None: (tested, []) if tested == PORTS[:3] else ([], tested)
    )
    external = mocker.Mock(spec=ExternalPortProbe)
    external.reached = mocker.AsyncMock(
        side_effect=lambda host, sample, token: sample if outside == "passed" and sample == PORTS[:3] else []
    )
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    semi, fallback = mocker.Mock(), mocker.Mock()
    semi.verify = mocker.AsyncMock(return_value=(PORTS, []))

    mocker.patch.object(BatchVerifier, "REPROBE_DELAY_SEC", 0)
    # Yield between simulated attempts without waiting for the two-second retry delay.
    verifier_asyncio = SimpleNamespace(**vars(asyncio))
    verifier_asyncio.sleep = lambda delay: asyncio.sleep(0 if delay == 2 else delay)
    mocker.patch("services.executor_connectivity.port_verifiers.asyncio", verifier_asyncio)
    result = await PortProbe(BatchVerifier(port_tester, runner, external), semi, fallback).probe(
        PORTS, ssh_client=mocker.Mock(), host="1.2.3.4"
    )

    semi.verify.assert_awaited_once()
    assert semi.verify.await_args.args[0] == PORTS  # the sample is published again with every other port
    assert (result.tier, result.external, result.successful) == ("semi_batch", outside, tuple(PORTS))


@pytest.mark.asyncio
async def test_a_failed_prober_never_flags_the_node(mocker):
    verifier, _ = _verifier(mocker, lambda sample: None)

    result = await verifier.verify(PORTS, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external is None
    assert result.successful == PORTS


@pytest.mark.asyncio
async def test_port_probe_does_not_fall_back_to_validator_only_tiers_when_blocked(mocker):
    batch = mocker.Mock()
    batch.verify = mocker.AsyncMock(return_value=BatchResult(PORTS, [], external="blocked"))
    semi, fallback = mocker.Mock(), mocker.Mock()

    result = await PortProbe(batch, semi, fallback).probe(PORTS, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert (result.tier, result.external) == ("batch", "blocked")
    assert result.successful == tuple(PORTS)
    semi.verify.assert_not_called()


@pytest.mark.asyncio
async def test_orchestrator_passes_the_outside_reading_on_for_the_check_to_judge(
    sample_executor_info, mock_ssh_client, mocker
):
    selector = mocker.Mock()
    selector.select.return_value = PORTS
    probe = mocker.Mock()
    probe.probe = mocker.AsyncMock(return_value=PortProbeResult(tuple(PORTS), (), "batch", external="blocked"))
    dind = mocker.Mock()
    dind.verify = mocker.AsyncMock(
        return_value=DindProbeResult(success=True, sysbox_runtime=True, port=PORTS[0], log_text="ok")
    )

    result = await ConnectivityOrchestrator(selector, probe, dind).verify(
        executor_info=sample_executor_info,
        miner_hotkey="miner",
        sysbox_runtime=True,
        unavailable_ports=[],
        ssh_client=mock_ssh_client,
    )

    assert (result.status, result.external_probe) == ("ok", "blocked")
    assert sorted(result.successful_ports, key=lambda p: p.internal) == PORTS
    assert result.sysbox_runtime is True


@pytest.mark.asyncio
async def test_external_probe_counts_only_answers_carrying_the_token():
    async def prober(request):
        assert request.headers["Authorization"] == "Bearer secret"
        targets = (await request.json())["targets"]
        bodies = ["tok:9000", "tok:other", None]
        return web.json_response({"results": [{**t, "body": b} for t, b in zip(targets, bodies)]})

    app = web.Application()
    app.router.add_post("/", prober)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        reached = await ExternalPortProbe(f"http://127.0.0.1:{port}/", "secret").reached("1.2.3.4", PORTS[:3], "tok")
    finally:
        await runner.cleanup()

    assert reached == [PORTS[0]]


def _infos(*addresses):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in addresses]


@pytest.mark.asyncio
async def test_external_probe_sends_a_dns_named_node_only_at_its_single_public_address(mocker):
    sent = []

    async def prober(request):
        targets = (await request.json())["targets"]
        sent.extend(t["host"] for t in targets)
        return web.json_response({"results": [{**t, "body": "tok:9000"} for t in targets]})

    async def resolve(host, port):
        if host == "refused.example":
            raise NodeHostError("refused.example resolves to a non-public address: 10.0.0.1")
        return _infos("5.6.7.8", "5.6.7.8") if host == "one.example" else _infos("5.6.7.8", "5.6.7.9")

    resolver = mocker.patch(
        "services.executor_connectivity.external_probe.resolve_node_host", side_effect=resolve
    )
    app = web.Application()
    app.router.add_post("/", prober)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        probe = ExternalPortProbe(f"http://127.0.0.1:{port}/", "secret")
        reached = await probe.reached("one.example", PORTS[:1], "tok")
        two_addresses = await probe.reached("two.example", PORTS[:1], "tok")
        refused = await probe.reached("refused.example", PORTS[:1], "tok")
    finally:
        await runner.cleanup()

    assert sent == ["5.6.7.8"]
    assert reached == [PORTS[0]]
    assert two_addresses is None
    assert refused is None
    assert resolver.call_count == 3


@pytest.mark.asyncio
async def test_external_probe_returns_none_when_the_prober_is_down():
    assert await ExternalPortProbe("http://127.0.0.1:9", "secret").reached("1.2.3.4", PORTS[:1], "tok") is None


def _lambda_handler(monkeypatch):
    monkeypatch.setenv("PROBE_TOKEN", "secret")
    path = Path(__file__).parents[2] / "external_prober" / "handler.py"
    spec = importlib.util.spec_from_file_location("external_prober_handler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handler


def test_lambda_refuses_a_wrong_token_and_non_public_targets(monkeypatch):
    handler = _lambda_handler(monkeypatch)

    def call(auth, host):
        event = {"headers": {"Authorization": auth}, "body": json.dumps({"targets": [{"host": host, "port": 22}]})}
        return handler(event, None)["statusCode"]

    assert call("Bearer wrong", "8.8.8.8") == 401
    assert call("Bearer secret", "10.0.0.1") == 400
    assert call("Bearer secret", "169.254.169.254") == 400
    assert call("Bearer secret", "example.com") == 400


TEN = [PortPair(9000 + i, 9000 + i) for i in range(10)]


def _parallel_verifier(mocker, reached, answer=lambda tested: (tested, [])):
    async def docker_run(*_args):
        await asyncio.sleep(0)  # an SSH round trip: the other start runs meanwhile
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner = mocker.Mock()
    runner.run = mocker.AsyncMock(side_effect=docker_run)
    runner.cleanup = mocker.AsyncMock()
    port_tester = mocker.Mock()
    port_tester.test_many = mocker.AsyncMock(side_effect=lambda host, tested, token, log_ctx=None: answer(tested))
    external = mocker.Mock(spec=ExternalPortProbe)

    async def sample_only(host, ports, token):
        # the request for the other ports fails, so the validator tests them itself
        return await reached(host, ports, token) if ports == TEN[:3] else None

    external.reached = mocker.AsyncMock(side_effect=sample_only)
    mocker.patch("services.executor_connectivity.port_verifiers.random.sample", lambda ps, k: ps[:k])
    return BatchVerifier(port_tester, runner, external), runner


@pytest.mark.asyncio
async def test_the_host_listener_starts_alongside_the_outside_reading_without_the_sampled_ports(mocker):
    # DAH-6133: run one after the other, the two `docker run`s used most of a busy host's 60 s attempt
    async def reached(host, sample, token):
        host_starts = [c.args for c in runner.run.await_args_list if c.args[3] == "host"]
        assert len(host_starts) == 1  # already started while the prober fetches
        assert "for port in 9003 9004 9005 9006 9007 9008 9009;" in host_starts[0][2]  # no sampled port bound twice
        return sample

    verifier, runner = _parallel_verifier(mocker, reached)

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.external == "passed" and result.successful == TEN
    assert runner.run.await_count == 2


@pytest.mark.asyncio
async def test_a_sampled_port_the_outside_reading_missed_gets_its_host_listener_after_it(mocker):
    async def reached(host, sample, token):
        return sample[:2]

    # the validator's own first try on the published listener misses the third sampled port too
    tries = []

    def answer(tested):
        tries.append(tested)
        return ([], tested) if tries.count(TEN[2:3]) == 1 and tested == TEN[2:3] else (tested, [])

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == TEN
    (_, missed_name, missed_script, network, _) = runner.run.await_args_list[-1].args
    assert network == "host" and "for port in 9002;" in missed_script
    assert missed_name in [c.args[1] for c in runner.cleanup.await_args_list]


@pytest.mark.asyncio
async def test_a_split_node_needing_every_port_starts_its_host_listener_after_the_outside_reading(mocker):
    async def reached(host, sample, token):
        assert all(c.args[3] != "host" for c in runner.run.await_args_list)
        return sample

    verifier, runner = _parallel_verifier(mocker, reached)

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=10)

    assert result.successful == TEN
    assert "for port in 9003 9004 9005 9006 9007 9008 9009;" in runner.run.await_args_list[1].args[2]


@pytest.mark.asyncio
async def test_a_refused_host_port_is_re_probed_while_the_missed_ports_listener_still_starts(mocker):
    # a loaded host binds late: the refused port's re-probe must not wait for the missed port's `docker run`
    tries = []
    reprobed = asyncio.Event()

    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        tries.append(tested)
        if tested == TEN[2:3] and tries.count(TEN[2:3]) == 1:
            return [], tested  # the validator's own first try misses the third sampled port too
        if TEN[3] not in tested:
            return tested, []
        if sum(TEN[3] in t for t in tries) == 1:
            return [], tested  # no host listener bound yet
        reprobed.set()
        return tested, []

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)
    verifier.REPROBE_DELAY_SEC = 0

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.wait_for(reprobed.wait(), 1)  # starts only once the refused port was re-probed
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == TEN
    assert runner.run.await_count == 3  # one attempt: outside, host and missed-port starts, none timed out


@pytest.mark.asyncio
async def test_a_missed_port_whose_listener_starts_after_the_re_probes_still_gets_its_own(mocker):
    # its start ends once the other ports' re-probes are spent, and its first probe is refused too
    tries = []
    budget_spent = asyncio.Event()

    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        tries.append(tested)
        if TEN[6] in tested and sum(TEN[6] in t for t in tries) > verifier.REPROBE_ROUNDS:
            budget_spent.set()
        if tested == TEN[2:3]:
            return ([], tested) if tries.count(TEN[2:3]) < 3 else (tested, [])  # own try, then the late bind
        return [p for p in tested if p.external < 9006], [p for p in tested if p.external >= 9006]

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)
    verifier.REPROBE_DELAY_SEC = 0

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.wait_for(budget_spent.wait(), 1)
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=7)

    assert TEN[2] in result.successful
    assert tries.count(TEN[2:3]) == 3


@pytest.mark.asyncio
async def test_a_missed_port_joining_the_last_re_probe_round_still_gets_retried(mocker):
    # its start ends just before the last round, and its first probe there is refused too
    tries = []
    last_round_next = asyncio.Event()

    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        tries.append(tested)
        if TEN[6] in tested and sum(TEN[6] in t for t in tries) == verifier.REPROBE_ROUNDS:
            last_round_next.set()
        if TEN[2] in tested and sum(TEN[2] in t for t in tries) < 3:
            ok = [p for p in tested if p != TEN[2] and p.external < 9006]
            return ok, [p for p in tested if p not in ok]  # own try, then the late bind
        return [p for p in tested if p.external < 9006], [p for p in tested if p.external >= 9006]

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)
    verifier.REPROBE_DELAY_SEC = 0.01

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.wait_for(last_round_next.wait(), 1)
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=7)

    joined = next(i for i, t in enumerate(tries) if TEN[2] in t and t != TEN[2:3])
    assert sum(TEN[6] in t for t in tries[: joined + 1]) == verifier.REPROBE_ROUNDS + 1  # joined the last round
    assert TEN[2] in result.successful


@pytest.mark.asyncio
async def test_a_missed_port_joining_a_re_probe_round_gets_as_many_retries_as_any_refused_port(mocker):
    # joined on the second round, it answers only on its fifth retry, like a slow listener on the first probe
    tries = []
    second_round_next = asyncio.Event()

    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        tries.append(tested)
        if TEN[6] in tested and sum(TEN[6] in t for t in tries) == 2:
            second_round_next.set()
        missed_probes = sum(TEN[2] in t for t in tries) - 1  # minus the validator's own first try
        if TEN[2] in tested and missed_probes <= verifier.REPROBE_ROUNDS:
            ok = [p for p in tested if p != TEN[2] and p.external < 9006]
            return ok, [p for p in tested if p not in ok]
        return [p for p in tested if p.external < 9006], [p for p in tested if p.external >= 9006]

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)
    verifier.REPROBE_DELAY_SEC = 0.01

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.wait_for(second_round_next.wait(), 1)
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=7)

    assert TEN[2] in result.successful
    assert sum(TEN[2] in t for t in tries) == verifier.REPROBE_ROUNDS + 2  # own try, first probe, 5 retries


@pytest.mark.parametrize(
    "missed_start",
    [
        ContainerStartResult(ok=False, container_id=None, status="Exited (1)"),  # refused
        RuntimeError("SSH channel open failed"),  # raised
        asyncio.TimeoutError(),  # timed out
    ],
    ids=["refused", "raised", "timed_out"],
)
@pytest.mark.asyncio
async def test_a_failed_missed_port_start_keeps_the_ports_that_already_answered(mocker, missed_start):
    # the main listener's ports already meet the minimum; the missed port's extra start must not void them
    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        return ([], tested) if tested == TEN[2:3] else (tested, [])

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            if isinstance(missed_start, Exception):
                raise missed_start
            return missed_start
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == [p for p in TEN if p != TEN[2]]
    assert runner.run.await_count == 3  # one attempt: no retry of the whole verification


@pytest.mark.asyncio
async def test_a_pending_missed_port_start_at_the_deadline_is_not_a_hung_start(mocker):
    # both attempts start the main listeners, fewer than min_ports answer, and the deadline fires while only the
    # missed port's extra start is still pending past HUNG_START_MIN_SEC: semi-batch and fallback must stay open
    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        ok = [p for p in tested if 9002 < p.external < 9006]  # the missed sampled port and 9006+ stay refused
        return ok, [p for p in tested if p not in ok]

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)
    verifier.REPROBE_DELAY_SEC = 0
    mocker.patch.object(BatchVerifier, "ATTEMPT_TIMEOUT_SEC", 0.2)
    mocker.patch.object(BatchVerifier, "HUNG_START_MIN_SEC", 0.05)

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.Event().wait()  # never returns: cancelled at the deadline
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4", min_ports=7)

    assert result.successful == []
    assert not result.start_hung
    assert [c.args[1] for c in runner.cleanup.await_args_list if c.args[1].endswith("_s")]  # the extra start cleaned up


@pytest.mark.asyncio
async def test_the_ready_host_ports_are_probed_while_the_missed_ports_listener_still_starts(mocker):
    # a slow start of the missed sampled port's listener must not spend the deadline the ready ports need
    rest_probed = asyncio.Event()

    async def reached(host, sample, token):
        return sample[:2]

    def answer(tested):
        if tested == TEN[3:]:
            rest_probed.set()
        return ([], tested) if tested == TEN[2:3] and not rest_probed.is_set() else (tested, [])

    verifier, runner = _parallel_verifier(mocker, reached, answer=answer)

    async def docker_run(_ssh, name, *_args):
        if name.endswith("_s"):
            await asyncio.wait_for(rest_probed.wait(), 1)  # starts only once the ready ports were probed
        return ContainerStartResult(ok=True, container_id="c", status="Up")

    runner.run.side_effect = docker_run

    result = await verifier.verify(TEN, ssh_client=mocker.Mock(), host="1.2.3.4")

    assert result.successful == TEN


def _failing_host_start_with_slow_outside_cleanup(mocker, cleanup_sec=0.05):
    # the host start fails while the outside reading waits on the prober; its container removal takes a while
    async def reached(host, sample, token):
        await asyncio.Event().wait()

    verifier, runner = _parallel_verifier(mocker, reached)
    cleaned = []

    async def docker_run(_ssh, name, *_args):
        await asyncio.sleep(0)
        if name.startswith("port_test_out_"):
            return ContainerStartResult(ok=True, container_id="c", status="Up")
        raise RuntimeError("ssh dropped")

    async def cleanup(_ssh, name):
        await asyncio.sleep(cleanup_sec)
        cleaned.append(name)

    runner.run.side_effect = docker_run
    runner.cleanup.side_effect = cleanup
    attempt = verifier._attempt(TEN, "a" * 32, "port_test_aaaaaaaa", mocker.Mock(), "1.2.3.4", ContainerStartWatch())
    return attempt, cleaned


@pytest.mark.asyncio
async def test_a_failed_host_start_waits_for_the_outside_container_removal_before_the_retry(mocker):
    attempt, cleaned = _failing_host_start_with_slow_outside_cleanup(mocker)

    with pytest.raises(RuntimeError):
        await attempt

    assert cleaned == ["port_test_out_aaaaaaaa"]  # gone before attempt 2 publishes the same ports


@pytest.mark.asyncio
async def test_the_deadline_during_the_outside_container_removal_does_not_cut_it_short(mocker):
    attempt, cleaned = _failing_host_start_with_slow_outside_cleanup(mocker)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(attempt, timeout=0.02)  # fires while the failed attempt waits for the removal

    await asyncio.sleep(0.1)
    assert cleaned == ["port_test_out_aaaaaaaa"]  # the deadline ended the wait, not the removal


@pytest.mark.asyncio
async def test_a_hung_outside_container_removal_does_not_hold_the_failed_attempt(mocker):
    mocker.patch.object(BatchVerifier, "CLEANUP_WAIT_SEC", 0.05)
    attempt, cleaned = _failing_host_start_with_slow_outside_cleanup(mocker, cleanup_sec=3600)

    with pytest.raises(RuntimeError):
        await asyncio.wait_for(attempt, timeout=1)  # the bounded wait gives up long before this

    assert cleaned == []


@pytest.mark.asyncio
async def test_a_host_start_failing_during_the_outside_removal_does_not_cut_the_removal_short(mocker):
    # the outside reading is already in its own cleanup (not cancelling) when the host start raises
    async def reached(host, sample, token):
        return sample

    verifier, runner = _parallel_verifier(mocker, reached)
    cleaned = []

    async def docker_run(_ssh, name, *_args):
        if name.startswith("port_test_out_"):
            return ContainerStartResult(ok=True, container_id="c", status="Up")
        await asyncio.sleep(0.01)
        raise RuntimeError("ssh dropped")

    async def cleanup(_ssh, name):
        await asyncio.sleep(0.05)
        cleaned.append(name)

    runner.run.side_effect = docker_run
    runner.cleanup.side_effect = cleanup

    with pytest.raises(RuntimeError):
        await verifier._attempt(TEN, "a" * 32, "port_test_aaaaaaaa", mocker.Mock(), "1.2.3.4", ContainerStartWatch())

    assert cleaned == ["port_test_out_aaaaaaaa"]  # removed before attempt 2 publishes the same ports
