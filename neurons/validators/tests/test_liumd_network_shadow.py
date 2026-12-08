"""The network collection-parity shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging

import pytest
import services.task.checks.liumd_network_shadow as network_shadow
from services.executor_api_client import LiumdUnavailable
from services.liumd_exec_client import LiumdCollectSnapshot, LiumdRefusal
from services.task.checks.liumd_network_shadow import (
    LiumdNetworkShadowCheck,
    compare_network_snapshot,
)

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

SNAPSHOT = {
    "hostname": "lium-gpu-01",
    "domain": "example.internal",
    "interfaces": [
        {
            "name": "enp1s0",
            "mac_address": "0c:42:a1:03:9f:1e",
            "mtu": 9000,
            "operstate": "up",
            "speed_mbps": 100000,
            "duplex": "full",
            "flags": ["up", "broadcast", "running", "lower_up", "multicast"],
            "addresses": [
                {"family": "ipv4", "address": "10.20.30.40", "prefix_len": 24},
                {"family": "ipv6", "address": "2001:db8:20:30::40", "prefix_len": 64},
            ],
        },
        {
            "name": "lo",
            "mac_address": "00:00:00:00:00:00",
            "mtu": 65536,
            "operstate": "unknown",
            "speed_mbps": None,
            "duplex": None,
            "flags": ["up", "loopback"],
            "addresses": [{"family": "ipv4", "address": "127.0.0.1", "prefix_len": 8}],
        },
    ],
    "routes": {
        "ipv4": [
            {"destination": "0.0.0.0", "prefix_len": 0, "gateway": "10.20.30.1", "device": "enp1s0", "metric": 100},
            {"destination": "10.20.30.0", "prefix_len": 24, "gateway": None, "device": "enp1s0", "metric": 100},
        ],
        "ipv6": [
            {"destination": "::", "prefix_len": 0, "gateway": "fe80::1", "device": "enp1s0", "metric": 1024},
        ],
        "default_ipv4": {"gateway": "10.20.30.1", "device": "enp1s0", "metric": 100},
        "default_ipv6": {"gateway": "fe80::1", "device": "enp1s0", "metric": 1024},
    },
    "dns": {
        "source": "/etc/resolv.conf",
        "nameservers": ["10.20.30.2", "1.1.1.1"],
        "search": ["cluster.local", "example.internal"],
        "domain": None,
        "options": ["ndots:5"],
        "error": None,
    },
    "egress": {
        "destination": "1.1.1.1:53",
        "local_address": "10.20.30.40",
        "family": "ipv4",
        "is_private": True,
        "device": "enp1s0",
        "error": None,
    },
    "infiniband": {
        "ports": [
            {
                "device": "mlx5_0",
                "port": "1",
                "node_guid": "0c42:a103:00b2:1c9e",
                "sys_image_guid": "0c42:a103:00b2:1c9e",
                "link_layer": "InfiniBand",
                "state": "4: ACTIVE",
                "phys_state": "5: LinkUp",
                "rate": "200 Gb/sec (4X HDR)",
                "lid": "0x4a",
                "sm_lid": "0x1",
                "pkey": "0xffff",
                "gids": ["fe80:0000:0000:0000:0e42:a1ff:fe03:9f1e"],
                "driver": "mlx5_core",
            }
        ],
        "error": None,
    },
    "errors": [],
}

SPECS = {
    "egress_ip": "10.20.30.40",
    "infiniband_ports": [
        {
            "device": "mlx5_0",
            "port": "1",
            "node_guid": "0c42:a103:00b2:1c9e",
            "sys_image_guid": "0c42:a103:00b2:1c9e",
            "link_layer": "InfiniBand",
            "state": "4: ACTIVE",
            "phys_state": "5: LinkUp",
            "rate": "200 Gb/sec (4X HDR)",
            "lid": "0x4a",
            "sm_lid": "0x1",
            "pkey": "0xffff",
            "gids": ["fe80:0000:0000:0000:0e42:a1ff:fe03:9f1e"],
            "driver": "mlx5_core",
        }
    ],
    "infiniband_scrape_error": "",
    "network": {},
}


class _Redis:
    def __init__(self, counter: int = 1):
        self.counter = counter

    async def incr(self, key, ex=None):
        return self.counter


class _Client:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def collect_network(self, ssh, intent):
        self.calls.append(intent)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _collected(snapshot=None) -> LiumdCollectSnapshot:
    return LiumdCollectSnapshot(
        nonce="0123456789abcdef0123456789abcdef",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=3,
        snapshot=json.loads(json.dumps(snapshot or SNAPSHOT)),
        build_sha="abc1234",
        round_trip_ms=410,
    )


def _context(*, redis=None, specs=SPECS):
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=build_state(specs=specs),
        ssh=object(),
    )


def _check(answer) -> tuple[LiumdNetworkShadowCheck, _Client]:
    client = _Client(answer)
    return LiumdNetworkShadowCheck(client_factory=lambda ctx, timeout: client), client


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_TIMEOUT_SECONDS", 60)


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == network_shadow.__name__ and record.getMessage().startswith("{")
    ]


def _fields(caplog) -> dict[str, dict]:
    return {record["field"]: record for record in _records(caplog) if "field" in record}


@pytest.mark.asyncio
async def test_a_matching_snapshot_logs_one_line_per_field_and_never_fails(caplog):
    caplog.set_level(logging.INFO, logger=network_shadow.__name__)
    check, client = _check(_collected())
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}
    assert client.calls and client.calls[0]["domain"] == "network"
    fields = _fields(caplog)
    assert fields["specs.egress_ip"]["status"] == "match"
    assert fields["infiniband.ports.mlx5_0.1.rate"]["status"] == "match"
    assert fields["infiniband.ports.mlx5_0.1.rate"]["scope"] == "parity"
    assert fields["infiniband.ports.mlx5_0.1.state"]["status"] == "match"
    assert fields["infiniband.ports.mlx5_0.1.state"]["scope"] == "live"
    assert fields["interfaces.enp1s0.mtu"]["scope"] == "new"
    assert fields["interfaces.enp1s0.mtu"]["status"] == "missing_old"
    assert fields["interfaces.names"]["new"] == ["enp1s0", "lo"]
    assert fields["routes.default_ipv4.gateway"]["new"] == "10.20.30.1"
    assert fields["dns.nameservers"]["new"] == ["10.20.30.2", "1.1.1.1"]
    summary = [record for record in _records(caplog) if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0
    assert summary["summary"]["new"]["total"] > 0


@pytest.mark.asyncio
async def test_a_changed_port_rate_is_logged_and_never_fails_the_node(caplog):
    caplog.set_level(logging.INFO, logger=network_shadow.__name__)
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["infiniband"]["ports"][0]["rate"] = "100 Gb/sec (4X EDR)"
    check, _ = _check(_collected(changed))
    result = await check.run(_context())
    assert result.passed is True
    fields = _fields(caplog)
    assert fields["infiniband.ports.mlx5_0.1.rate"]["status"] == "different"
    assert fields["infiniband.ports.mlx5_0.1.rate"]["old"] == "200 Gb/sec (4X HDR)"
    assert fields["infiniband.ports.mlx5_0.1.rate"]["new"] == "100 Gb/sec (4X EDR)"


@pytest.mark.asyncio
async def test_a_private_local_address_is_not_the_public_address_the_probe_saw(caplog):
    caplog.set_level(logging.INFO, logger=network_shadow.__name__)
    specs = {**SPECS, "egress_ip": "203.0.113.9"}
    check, _ = _check(_collected())
    result = await check.run(_context(specs=specs))
    assert result.passed is True
    fields = _fields(caplog)
    assert fields["specs.egress_ip"]["status"] == "different"
    assert fields["specs.egress_ip"]["scope"] == "uncollected"
    assert "probe container" in fields["specs.egress_ip"]["note"]
    assert fields["egress.is_private"]["new"] is True
    assert fields["egress.device"]["new"] == "enp1s0"


@pytest.mark.asyncio
async def test_a_public_local_address_is_a_parity_fact(caplog):
    caplog.set_level(logging.INFO, logger=network_shadow.__name__)
    public = json.loads(json.dumps(SNAPSHOT))
    public["egress"].update({"local_address": "203.0.113.9", "is_private": False})
    specs = {**SPECS, "egress_ip": "203.0.113.9"}
    check, _ = _check(_collected(public))
    await check.run(_context(specs=specs))
    fields = _fields(caplog)
    assert fields["specs.egress_ip"]["status"] == "match"
    assert fields["specs.egress_ip"]["scope"] == "parity"


def test_a_port_only_one_side_lists_is_missing_on_the_other_and_marked_new():
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["infiniband"]["ports"].append(
        {
            "device": "mlx5_1",
            "port": "1",
            "state": "1: DOWN",
            "link_layer": "Ethernet",
            "gids": [],
        }
    )
    specs = json.loads(json.dumps(SPECS))
    specs["infiniband_ports"].append(
        {
            "device": "mlx5_9",
            "port": "1",
            "state": "4: ACTIVE",
            "link_layer": "InfiniBand",
            "gids": [],
        }
    )
    by_field = {
        comparison.field: comparison
        for comparison in compare_network_snapshot(changed, specs=specs)
    }
    assert by_field["infiniband.ports.mlx5_1.1.state"].scope == "new"
    assert by_field["infiniband.ports.mlx5_1.1.state"].status == "missing_old"
    assert by_field["infiniband.ports.mlx5_9.1.state"].status == "missing_new"
    assert by_field["infiniband.ports.mlx5_9.1.state"].scope == "parity"


def test_the_cycles_speed_readings_are_live_and_not_compared_as_network_facts():
    specs = {**SPECS, "network": {"ema_verifyx_download_speed": 412.5}}
    by_field = {
        comparison.field: comparison
        for comparison in compare_network_snapshot(SNAPSHOT, specs=specs)
    }
    assert by_field["specs.network.ema_verifyx_download_speed"].scope == "live"
    assert by_field["specs.network.ema_verifyx_download_speed"].status == "missing_new"
    assert by_field["specs.network.ema_verifyx_download_speed"].old == 412.5


def test_an_empty_snapshot_still_compares_against_the_scrape():
    by_field = {
        comparison.field: comparison
        for comparison in compare_network_snapshot({}, specs=SPECS)
    }
    assert by_field["specs.egress_ip"].status == "missing_new"
    assert by_field["infiniband.ports.mlx5_0.1.rate"].status == "missing_new"
    assert by_field["interfaces.names"].new == []


@pytest.mark.asyncio
async def test_no_snapshot_logs_a_skip_and_never_fails():
    check, _ = _check(LiumdUnavailable("timeout", "no exit status"))
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_a_refused_intent_is_a_skip_and_never_fails():
    check, _ = _check(
        LiumdRefusal(
            exit_status=2,
            error="invalid_intent",
            detail="unknown domain",
            echoed=True,
            round_trip_ms=3,
        )
    )
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=network_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_EVERY_N_CYCLES", 4)
    check, client = _check(_collected())
    result = await check.run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []
    assert client.calls == []


@pytest.mark.asyncio
async def test_no_scraped_specs_is_a_skip():
    check, client = _check(_collected())
    result = await check.run(_context(specs={}))
    assert result.passed is True
    assert client.calls == []


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _network_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_ENABLED", False)
    assert _network_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_NETWORK_SHADOW_ENABLED", True)
    assert len(_network_shadow_checks()) == 1


def test_the_sample_sits_after_the_network_checks_and_before_the_rented_halt():
    from services.task.pipeline_factory import PipelineFactory

    for build in (PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks):
        names = [type(check).__name__ for check in build()]
        assert (
            names.index("RentedPodNetworkCheck")
            < names.index("LiumdNetworkShadowCheck")
            < names.index("TenantEnforcementCheck")
        )
    dry_run = [type(check).__name__ for check in PipelineFactory.build_dry_run_checks()]
    assert "LiumdNetworkShadowCheck" not in dry_run
