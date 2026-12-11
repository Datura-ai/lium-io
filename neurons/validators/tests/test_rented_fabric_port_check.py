"""RENTED_FABRIC_PORT_DOWN: a rented node that loses a fabric port it had ACTIVE is reported once, and its recovery."""

import pytest
import redis.exceptions
from neurons.validators.src.services.task.checks import RentedFabricPortCheck
from neurons.validators.src.services.task.checks.rented_fabric_port import (
    MARK_TTL_SECONDS,
    RENTED_FABRIC_PORT_KEY_PREFIX,
)
from neurons.validators.src.services.task.messages import RentedFabricPortMessages as Msg
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    FabricPort,
    RentedExecutorsResponse,
    RentedFabricPortResponse,
    RentedPod,
)

from tests.helpers import FakeRedis, build_services, build_state, default_executor

POD_IDS = ["00000000-0000-4000-8000-000000000001", "00000000-0000-4000-8000-000000000002"]
RECORDED = RentedFabricPortResponse(recorded=True, delivery="notified")


def _port(device: str, state: str = "4: ACTIVE") -> dict:
    return {"device": device, "port": "1", "link_layer": "InfiniBand", "state": state, "phys_state": "5: LinkUp"}


def _ctx(context_factory, services, ports, *, rented=True, scrape_error=None, pods=POD_IDS, miner_hotkey="miner-hotkey"):
    executor = default_executor()
    specs: dict = {"infiniband_ports": ports}
    if scrape_error:
        specs["infiniband_scrape_error"] = scrape_error
    rented_data = RentedExecutorsResponse(
        executors={
            executor.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8001",
                pods=[RentedPod(pod_id=pod_id, container_name=f"c{pod_id[-1]}", status="RUNNING") for pod_id in pods],
            )
        }
    ) if rented else RentedExecutorsResponse(executors={})
    state = build_state(specs=specs, rented_data=rented_data)
    return context_factory(services=services, state=state, executor=executor, miner_hotkey=miner_hotkey)


def _services(answer=RECORDED):
    services = build_services(redis=FakeRedis())
    services.backend.report_rented_fabric_port.return_value = answer
    return services


def _posts(services) -> list[tuple[str, str, list[str]]]:
    return [
        (call.args[0], call.kwargs["state"], [p.device for p in call.kwargs["down_ports"]])
        for call in services.backend.report_rented_fabric_port.await_args_list
    ]


async def _run(context_factory, services, ports, **kwargs):
    return await RentedFabricPortCheck().run(_ctx(context_factory, services, ports, **kwargs))


@pytest.mark.asyncio
async def test_port_down_is_posted_once_per_pod_then_recovered(context_factory):
    services = _services()
    up = [_port("mlx5_0"), _port("mlx5_1")]
    result = await _run(context_factory, services, up)
    assert result.passed and result.event.reason_code == Msg.OK.reason and _posts(services) == []

    down = [_port("mlx5_0"), _port("mlx5_1", "1: DOWN")]
    result = await _run(context_factory, services, down)
    assert result.passed and result.event.reason_code == Msg.DOWN.reason
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_1"]), (POD_IDS[1], "down", ["mlx5_1"])]

    await _run(context_factory, services, down)  # same fault: no repeat
    assert len(_posts(services)) == 2

    await _run(context_factory, services, up)
    assert _posts(services)[2:] == [(POD_IDS[0], "recovered", []), (POD_IDS[1], "recovered", [])]
    await _run(context_factory, services, up)
    assert len(_posts(services)) == 4


@pytest.mark.asyncio
async def test_port_gone_from_scrape_is_down(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1")])
    await _run(context_factory, services, [_port("mlx5_0")])
    call = services.backend.report_rented_fabric_port.await_args_list[0]
    assert call.kwargs["down_ports"] == [FabricPort(device="mlx5_1", port="1", state="gone")]
    assert call.kwargs["active_port_count"] == 1


@pytest.mark.asyncio
async def test_a_second_port_going_is_posted_again(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1", "1: DOWN")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN"), _port("mlx5_1", "1: DOWN")], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_1"]), (POD_IDS[0], "down", ["mlx5_0", "mlx5_1"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, RentedFabricPortResponse(recorded=False, delivery="notify_failed")])
async def test_no_answer_is_posted_again(context_factory, answer):
    services = _services(answer)
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    assert len(_posts(services)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        None,  # the backend recorded the fault but its answer never came back
        RentedFabricPortResponse(recorded=True, delivery="notify_failed"),
        RentedFabricPortResponse(recorded=False, delivery="notify_failed"),
    ],
)
async def test_a_port_back_before_the_retry_is_still_posted_its_recovery(context_factory, answer):
    """Review on 111a3a41 (Critical): a fault the backend may have recorded (and alerted Lium about) without an answer
    reaching us must still get its recovery post when the port comes back before the retry, or the alert never clears."""
    services = _services(answer)
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    services.backend.report_rented_fabric_port.return_value = RECORDED
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"]), (POD_IDS[0], "recovered", [])]
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    assert len(_posts(services)) == 2  # the answered recovery is not posted again


@pytest.mark.asyncio
async def test_the_same_ports_failing_again_after_a_lost_recovery_answer_are_posted_down(context_factory):
    # review on 2c215b48: a lost `recovered` answer must not leave the old down ports, or the repeat fault is skipped
    services = _services()
    up, down = [_port("mlx5_0")], [_port("mlx5_0", "1: DOWN")]
    await _run(context_factory, services, up, pods=POD_IDS[:1])
    await _run(context_factory, services, down, pods=POD_IDS[:1])
    services.backend.report_rented_fabric_port.return_value = None
    await _run(context_factory, services, up, pods=POD_IDS[:1])
    services.backend.report_rented_fabric_port.return_value = RECORDED
    await _run(context_factory, services, down, pods=POD_IDS[:1])
    assert _posts(services) == [
        (POD_IDS[0], "down", ["mlx5_0"]),
        (POD_IDS[0], "recovered", []),
        (POD_IDS[0], "down", ["mlx5_0"]),
    ]


@pytest.mark.asyncio
async def test_a_second_miner_reporting_the_same_executor_keeps_the_rented_nodes_mark(context_factory):
    # review on 2c215b48: that miner has no pods here; deleting the mark would lose the rented node's baseline
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    result = await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1], miner_hotkey="other-hotkey")
    assert result.event.reason_code == Msg.NOT_RENTED.reason
    await _run(context_factory, services, [], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"])]


@pytest.mark.asyncio
async def test_port_down_before_the_rental_is_no_fault(context_factory):
    services = _services()
    result = await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1", "1: DOWN")])
    assert result.event.reason_code == Msg.OK.reason and _posts(services) == []


@pytest.mark.asyncio
async def test_unread_scrape_gives_no_verdict_and_keeps_the_baseline(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    result = await _run(context_factory, services, [], scrape_error="ibstat failed", pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.UNREAD.reason and _posts(services) == []
    await _run(context_factory, services, [], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"])]


@pytest.mark.asyncio
async def test_a_port_whose_state_was_not_read_is_never_reported_lost(context_factory):
    # review: a failed sysfs read leaves the state empty; that is no verdict, not a lost port
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1")], pods=POD_IDS[:1])
    result = await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1", "")], pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.UNREAD.reason and _posts(services) == []
    # a port read as down beside it is still reported, alone
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN"), _port("mlx5_1", "")], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"])]


@pytest.mark.asyncio
async def test_an_unread_port_never_posts_a_recovery(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    result = await _run(context_factory, services, [_port("mlx5_0", "")], pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.DOWN.reason  # posted down, so it stays down until it reads ACTIVE
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"])]


@pytest.mark.asyncio
async def test_a_down_port_read_empty_once_stays_down_and_posts_nothing_new(context_factory):
    # review: one empty read of one of two down ports must not post a smaller fault, then the full one again
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1")], pods=POD_IDS[:1])
    both_down = [_port("mlx5_0", "1: DOWN"), _port("mlx5_1", "1: DOWN")]
    await _run(context_factory, services, both_down, pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", ""), _port("mlx5_1", "1: DOWN")], pods=POD_IDS[:1])
    await _run(context_factory, services, both_down, pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0", "mlx5_1"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("since", ["5", '"2026-12-08T00:00:00+00:00", "pods": 1', '"x"}garbage'])
async def test_a_mark_that_does_not_validate_reads_as_empty(context_factory, since):
    # read as stored, mlx5_9 would be a lost baseline port; a mark that fails validation carries no baseline
    services = _services()
    key = f"{RENTED_FABRIC_PORT_KEY_PREFIX}:{default_executor().uuid}"
    await services.redis.set(key, f'{{"pods": ["{POD_IDS[0]}"], "active_port_keys": ["mlx5_9/1"], "since": {since}}}')
    result = await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.OK.reason and _posts(services) == []


@pytest.mark.asyncio
async def test_rental_end_drops_the_baseline(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")])
    result = await _run(context_factory, services, [], rented=False)
    assert result.event.reason_code == Msg.NOT_RENTED.reason
    await _run(context_factory, services, [])  # a new rental starts from its own ports
    assert _posts(services) == []


@pytest.mark.asyncio
async def test_last_device_gone_loses_every_port(context_factory):
    services = _services()
    no_devices = "/sys/class/infiniband lists no devices"
    result = await _run(context_factory, services, [], scrape_error=no_devices, pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.UNREAD.reason  # no baseline yet: nothing to lose
    await _run(context_factory, services, [_port("mlx5_0"), _port("mlx5_1")], pods=POD_IDS[:1])
    result = await _run(context_factory, services, [], scrape_error=no_devices, pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.DOWN.reason
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0", "mlx5_1"])]


@pytest.mark.asyncio
async def test_dry_run_reads_the_mark_but_writes_and_posts_nothing(context_factory, monkeypatch):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    stored = dict(services.redis.store)
    monkeypatch.setattr("core.config.settings.DRY_RUN", True)
    result = await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    assert result.event.reason_code == Msg.DOWN.reason
    assert _posts(services) == [] and services.redis.store == stored


@pytest.mark.asyncio
async def test_a_new_rental_does_not_inherit_the_old_baseline(context_factory):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    # the first rental ended and another started between two cycles: its port was never seen ACTIVE by it
    result = await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[1:])
    assert result.event.reason_code == Msg.OK.reason and _posts(services) == []


@pytest.mark.asyncio
async def test_mark_is_refreshed_every_cycle_so_an_outage_longer_than_the_ttl_still_recovers(context_factory):
    services = _services()
    key = f"{RENTED_FABRIC_PORT_KEY_PREFIX}:{default_executor().uuid}"
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    down = [_port("mlx5_0", "1: DOWN")]
    # each cycle is a day: without a write per cycle the 7-day TTL would run out under the fault
    for _ in range(MARK_TTL_SECONDS // 86400 + 2):
        services.redis.ttl.pop(key)
        await _run(context_factory, services, down, pods=POD_IDS[:1])
        assert services.redis.ttl[key] == MARK_TTL_SECONDS
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    assert _posts(services) == [(POD_IDS[0], "down", ["mlx5_0"]), (POD_IDS[0], "recovered", [])]


@pytest.mark.asyncio
async def test_a_failed_read_writes_nothing(context_factory, monkeypatch):
    services = _services()
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    stored = dict(services.redis.store)

    async def unreadable(key):
        raise redis.exceptions.ConnectionError("Error 111 connecting to redis:6379")

    with monkeypatch.context() as patch:
        patch.setattr(services.redis, "get", unreadable)
        result = await _run(context_factory, services, [_port("mlx5_0", "1: DOWN")], pods=POD_IDS[:1])
    # review: no baseline read, no verdict (it logged OK before)
    assert result.event.reason_code == Msg.UNREAD.reason
    assert services.redis.store == stored  # the baseline and the pods owed a recovery survive
    await _run(context_factory, services, [_port("mlx5_0")], pods=POD_IDS[:1])
    assert _posts(services)[0] == (POD_IDS[0], "down", ["mlx5_0"])
    assert _posts(services)[-1] == (POD_IDS[0], "recovered", [])
