"""The miner's requests to a node never reach its own network (services/node_address.py)."""
import socket

import pytest
from aiohttp import web
from services import node_address
from services.node_address import (
    NonPublicNodeAddress,
    executor_session,
)


def _answers(*hosts, port=0):
    return [
        {"hostname": "node.example.com", "host": host, "port": port, "family": socket.AF_INET, "proto": 0, "flags": 0}
        for host in hosts
    ]


@pytest.fixture
async def local_node():
    """An HTTP server on 127.0.0.1 that records the requests it gets; the stand-in for a node."""
    seen = []

    async def handle(request):
        seen.append(request.path)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield port, seen
    await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [["127.0.0.1"], ["fc00::1"], ["169.254.169.254"], ["::1"], ["1.2.3.4", "127.0.0.1"]])
async def test_a_name_resolving_inside_is_refused_without_a_connection(monkeypatch, local_node, answers):
    port, seen = local_node

    async def resolve(self, host, port=0, family=socket.AF_INET):
        return _answers(*answers)

    monkeypatch.setattr(node_address.DefaultResolver, "resolve", resolve)
    async with executor_session() as session:
        with pytest.raises(NonPublicNodeAddress):
            await session.post(f"http://node.example.com:{port}/upload_ssh_key", json={}, allow_redirects=False)
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "[::1]", "[fec0::1]", "[64:ff9b::7f00:1]", "[::ffff:127.0.0.1]"])
async def test_a_central_miner_never_dials_a_stored_non_public_ip_literal(monkeypatch, local_node, host):
    """sergej-bot 18:57Z: aiohttp dials an IP literal without the resolver, and the central miner's addresses come
    from the portal snapshot. Every request's host is checked before it is sent; nothing reaches the node."""
    port, seen = local_node
    monkeypatch.setattr(node_address.settings, "CENTRAL_MODE", True)
    async with executor_session() as session:
        for method in (session.get, session.post):
            with pytest.raises(NonPublicNodeAddress):
                await method(f"http://{host}:{port}/upload_ssh_key", allow_redirects=False)
    assert seen == []
