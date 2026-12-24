from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock

import pytest
from clients.subtensor_client import (
    OptedInMinerSnapshot,
    SubtensorClient,
)
from clients.validator_portal_api import OptedInMiner, ValidatorPortalAPI


@dataclass
class _AxonInfo:
    ip: str = "0.0.0.0"
    port: int = 0

    @property
    def is_serving(self) -> bool:
        return self.ip != "0.0.0.0"


@dataclass
class _Neuron:
    uid: int
    hotkey: str
    axon_info: _AxonInfo = field(default_factory=_AxonInfo)


def _opted_in_miner(hotkey: str = "portal-provider") -> OptedInMiner:
    return OptedInMiner(
        miner_hotkey=hotkey,
        central_miner_ip="192.0.2.10",
        central_miner_port=8091,
    )


def _make_subtensor_client(
    *,
    miners: list[_Neuron] | None = None,
) -> SubtensorClient:
    client = SubtensorClient.__new__(SubtensorClient)
    client.debug_miner = None
    client.default_extra = {}
    client.miners = miners or []
    client.redis_service = AsyncMock()
    client.redis_service.get.return_value = None
    client._has_alerted_for_stale_portal_snapshot = False
    return client


def _cached_miners_json(*miners: OptedInMiner, cached_at: float) -> str:
    return OptedInMinerSnapshot(
        cached_at=cached_at,
        miners=list(miners),
    ).model_dump_json()


@pytest.mark.asyncio
async def test_failed_portal_refresh_uses_redis_snapshot_after_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _Neuron(uid=100, hotkey="portal-provider")
    client = _make_subtensor_client()
    client.get_metagraph = MagicMock(return_value=MagicMock(neurons=[provider]))
    client.redis_service.get.return_value = _cached_miners_json(
        _opted_in_miner(),
        cached_at=1_000,
    )
    monkeypatch.setattr(
        ValidatorPortalAPI,
        "get_opted_in_miners",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr("clients.subtensor_client.time.time", lambda: 1_100)

    await client.fetch_miners()

    assert client.miners == [provider]
    assert provider.axon_info.ip == "192.0.2.10"
    client.redis_service.set.assert_not_awaited()
