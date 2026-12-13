import asyncio
import math
from types import SimpleNamespace

import pytest

from services import roce_link_probe
from services.task.models import JobResult


def _host(index: int) -> JobResult:
    gid = f"::ffff:10.20.30.{index + 1}"
    port = {"state": "4: ACTIVE", "link_layer": "Ethernet", "gids": [gid]}
    return JobResult.model_construct(
        spec={"infiniband_ports": [port]},
        executor_info=SimpleNamespace(uuid=f"executor-{index:02d}"),
        is_rented=False,
    )


@pytest.mark.asyncio
async def test_a_budget_short_of_the_segment_still_reaches_every_pair_within_ceil_n_over_k_cycles(
    monkeypatch,
):
    # A segment of 6 hosts has 15 pairs; the budget fits 4 a cycle, so all 15 must be reached in 4 cycles.
    hosts = [_host(index) for index in range(6)]
    pairs_per_cycle = 4
    measured: set[tuple[str, str]] = set()
    in_this_cycle = 0

    async def fake_measure_pair(server, client, decrypted_private_key, log_extra):
        nonlocal in_this_cycle
        if in_this_cycle == pairs_per_cycle:
            await asyncio.sleep(60)  # the budget's wait_for cancels here
        in_this_cycle += 1
        measured.add(roce_link_probe._pair_key(server, client))
        return 9.0

    monkeypatch.setattr(roce_link_probe, "_last_measured", {})
    monkeypatch.setattr(roce_link_probe, "_last_attempted", {})
    monkeypatch.setattr(roce_link_probe, "_measure_pair", fake_measure_pair)
    monkeypatch.setattr(roce_link_probe, "budget_left_for_probe", lambda job_started_at: 0.2)
    monkeypatch.setattr(roce_link_probe, "PROBE_MINIMUM_BUDGET_SECONDS", 0)
    pair_count = len(roce_link_probe.pairs_to_measure(hosts))

    for _ in range(math.ceil(pair_count / pairs_per_cycle)):
        in_this_cycle = 0
        await roce_link_probe.measure_and_attach(hosts, "key", {}, job_started_at=0.0)

    assert pair_count == 15
    assert len(measured) == pair_count


@pytest.mark.asyncio
async def test_a_pair_that_always_outlasts_the_budget_does_not_starve_the_fast_pairs(monkeypatch):
    # 4 hosts give 6 pairs; one pair's probe takes 1 s against a 0.22 s budget, the budget fits 4 fast pairs a sweep.
    hosts = [_host(index) for index in range(4)]
    pairs = roce_link_probe.pairs_to_measure(hosts)
    slow_pair = roce_link_probe._pair_key(*pairs[-1])
    fast_pairs = {roce_link_probe._pair_key(*pair) for pair in pairs} - {slow_pair}
    pairs_per_sweep = 4
    measured_in_sweep: list[set[tuple[str, str]]] = []

    async def fake_measure_pair(server, client, decrypted_private_key, log_extra):
        key = roce_link_probe._pair_key(server, client)
        if key == slow_pair:
            await asyncio.sleep(1)
        if len(measured_in_sweep[-1]) == pairs_per_sweep:
            await asyncio.sleep(60)  # the budget's wait_for cancels here
        measured_in_sweep[-1].add(key)
        return 9.0

    monkeypatch.setattr(roce_link_probe, "_last_measured", {})
    monkeypatch.setattr(roce_link_probe, "_last_attempted", {})
    monkeypatch.setattr(roce_link_probe, "_measure_pair", fake_measure_pair)
    monkeypatch.setattr(roce_link_probe, "budget_left_for_probe", lambda job_started_at: 0.22)
    monkeypatch.setattr(roce_link_probe, "PROBE_MINIMUM_BUDGET_SECONDS", 0)

    for _ in range(10):
        measured_in_sweep.append(set())
        await roce_link_probe.measure_and_attach(hosts, "key", {}, job_started_at=0.0)

    # Every fast pair is re-measured within ceil(n/k)+1 sweeps: the slow pair takes at most one whole sweep a round.
    window = math.ceil(len(pairs) / pairs_per_sweep) + 1
    for start in range(len(measured_in_sweep) - window + 1):
        in_window = set().union(*measured_in_sweep[start : start + window])
        assert fast_pairs <= in_window, (
            f"sweeps {start + 1}-{start + window} missed {fast_pairs - in_window}"
        )
