"""Central SSH key distribution with synthetic peers and no wallet on disk."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import aiohttp
import bittensor
import pytest

from models.executor import Executor
from services import executor_service as es


def _nodes(count: int) -> list[Executor]:
    return [
        Executor(uuid=uuid4(), validator="v", address="node.test", port=8000 + index)
        for index in range(count)
    ]


def _answer(status=200, body=b'{"ssh_username":"root","ssh_port":22,"python_path":"/p","root_dir":"/r"}'):
    async def chunks(_size):
        yield body

    return SimpleNamespace(status=status, content_length=len(body), content=SimpleNamespace(iter_chunked=chunks))


@pytest.fixture
def central(monkeypatch):
    monkeypatch.setattr(es.settings, "CENTRAL_MODE", True)
    monkeypatch.setattr(es.settings, "RENTAL_REQUEST_HOOK", None)
    monkeypatch.setattr(es, "_executor_own_hotkeys", {})
    signer = Mock(wraps=bittensor.Keypair.create_from_uri("//CentralTest"))
    load_wallet = Mock(side_effect=AssertionError("wallet read after startup"))
    monkeypatch.setattr(type(es.settings), "get_bittensor_wallet", load_wallet)
    yield es.ExecutorService(Mock(), Mock(), signer=signer)
    load_wallet.assert_not_called()


async def test_overlapping_operations_each_sign_once_and_keep_node_payloads_separate(central, monkeypatch):
    first, second = _nodes(2)
    central.get_executors_for_validator = AsyncMock(return_value=[first, second])
    es._executor_own_hotkeys.update({str(first.uuid): "a", str(second.uuid): "b"})
    signatures = {"a": "signed-a", "b": "signed-b"}
    sent = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        sent.append((session, url, kwargs))
        await asyncio.sleep(0)
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    registration, unconfirmed = await asyncio.gather(
        central.register_pubkey("v", "m", b"new", "upload", owner_hotkey_signatures=signatures),
        central.deregister_pubkey("v", "m", b"old", "remove"),
    )

    assert len(registration.accepted) == 2
    assert unconfirmed == []
    assert central.signer.sign.call_count == 2
    central.signer.sign.assert_has_calls([call("new"), call("old")], any_order=True)
    assert len(sent) == 4
    assert len({session for session, _, _ in sent}) == 2
    assert len({(session, kwargs["json"]["public_key"]) for session, _, kwargs in sent}) == 2
    for session, url, kwargs in sent:
        assert session.closed
        assert isinstance(session.cookie_jar, aiohttp.DummyCookieJar)
        assert kwargs["allow_redirects"] is False
        payload = kwargs["json"]
        uploading = url.endswith("/upload_ssh_key")
        key = "new" if uploading else "old"
        assert payload["public_key"] == payload["data_to_sign"] == key
        assert central.signer.verify(key, bytes.fromhex(payload["signature"][2:]))
        assert payload["validator_signature"] == ("upload" if uploading else "remove")
        owner = "a" if ":8000/" in url else "b"
        assert payload.get("owner_hotkey_signatures") == ({owner: signatures[owner]} if uploading else None)


async def test_missing_target_never_signs_or_confirms_removal(central):
    central.get_executors_for_validator = AsyncMock(return_value=[])
    target = str(uuid4())

    registration = await central.register_pubkey("v", "m", b"key", "sig", target)
    with pytest.raises(LookupError, match=target):
        await central.deregister_pubkey("v", "m", b"key", "sig", target)

    assert registration.known_executor_ids == []
    central.signer.sign.assert_not_called()


async def test_silent_first_hundred_do_not_block_the_rest_of_a_large_group(central, monkeypatch):
    nodes = _nodes(503)
    central.get_executors_for_validator = AsyncMock(return_value=nodes)
    silent = {f"http://node.test:{node.port}/upload_ssh_key" for node in nodes[:100]}
    attempts = []
    all_started = asyncio.Event()
    limits = set()

    @asynccontextmanager
    async def post(session, url, **kwargs):
        limits.add(session.connector.limit)
        attempts.append(url)
        if len(attempts) == len(nodes):
            all_started.set()
        if url in silent:
            await all_started.wait()
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    async with asyncio.timeout(3):
        registration = await central.register_pubkey("v", "m", b"key", "sig")

    assert len(set(attempts)) == len(attempts) == len(nodes)
    assert all(limit == 0 or limit >= len(nodes) for limit in limits)
    assert sorted(info.uuid for info in registration.accepted) == sorted(str(node.uuid) for node in nodes)


@pytest.mark.parametrize("operation", ["register_pubkey", "deregister_pubkey"])
async def test_cancelling_a_group_drains_all_active_calls_before_returning(central, monkeypatch, operation):
    central.get_executors_for_validator = AsyncMock(return_value=_nodes(3))
    expected_requests = 3
    sessions = []
    all_waiting = asyncio.Event()
    drained = []

    @asynccontextmanager
    async def wait_for_cancel(session, url, **kwargs):
        sessions.append(session)
        if len(sessions) == expected_requests:
            all_waiting.set()
        try:
            await asyncio.Event().wait()
            yield _answer()
        finally:
            await asyncio.sleep(0)
            drained.append(url)

    monkeypatch.setattr(aiohttp.ClientSession, "post", wait_for_cancel)

    pending = asyncio.create_task(getattr(central, operation)("v", "m", b"key", "sig"))
    await asyncio.wait_for(all_waiting.wait(), timeout=2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert len(drained) == expected_requests
    assert all(session.closed for session in sessions)
