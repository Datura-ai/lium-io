"""DAH-6782: MinerRestClient.request sends only to a public address and never follows a redirect.

Outside test_node_host.py the conftest lets loopback stand in for a public node, so the local servers here are "public";
0.0.0.0 and a unique-local IPv6 address stay non-public."""

import aiohttp
import pytest
from clients.miner_rest import MinerRestClient
from services.node_host import NodeHostError


async def _request(url):
    return await MinerRestClient().request(
        "POST", url, {"a": 1}, {}, 5, {}, "test"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["0.0.0.0", "[fd00::5]"])
async def test_a_non_public_axon_is_refused_with_nothing_sent(monkeypatch, host):
    def no_session(*args, **kwargs):
        raise AssertionError("a session was opened")

    monkeypatch.setattr(aiohttp, "ClientSession", no_session)
    with pytest.raises(NodeHostError):
        await _request(f"http://{host}:8080/executors")
