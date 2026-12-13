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
    monkeypatch.setattr(roce_link_probe, "_measure_pair", fake_measure_pair)
    monkeypatch.setattr(roce_link_probe, "budget_left_for_probe", lambda job_started_at: 0.2)
    monkeypatch.setattr(roce_link_probe, "PROBE_MINIMUM_BUDGET_SECONDS", 0)
    pair_count = len(roce_link_probe.pairs_to_measure(hosts))

    for _ in range(math.ceil(pair_count / pairs_per_cycle)):
        in_this_cycle = 0
        await roce_link_probe.measure_and_attach(hosts, "key", {}, job_started_at=0.0)

    assert pair_count == 15
    assert len(measured) == pair_count
