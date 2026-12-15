"""Central SSH key distribution with synthetic peers and no wallet on disk."""

import asyncio
import json
import time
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


@pytest.mark.parametrize("operation", ["register_pubkey", "deregister_pubkey"])
async def test_lookup_deadline_stops_work_before_signing(central, monkeypatch, operation):
    async def stalled_lookup(*args, **kwargs):
        await asyncio.Event().wait()

    central.get_executors_for_validator = stalled_lookup
    monkeypatch.setattr(es, "UPLOAD_SSH_KEY_BUDGET_SECONDS", 0.05)
    monkeypatch.setattr(es, "REMOVE_SSH_KEY_BUDGET_SECONDS", 0.05)

    async with asyncio.timeout(2):
        with pytest.raises(TimeoutError):
            await getattr(central, operation)("v", "m", b"key", "sig")

    central.signer.sign.assert_not_called()


async def test_removal_returns_exact_unconfirmed_ids_and_drains_silent_peer(central, monkeypatch):
    removed, refused, silent = _nodes(3)
    central.get_executors_for_validator = AsyncMock(return_value=[removed, refused, silent])
    monkeypatch.setattr(es, "REMOVE_SSH_KEY_BUDGET_SECONDS", 0.15)
    attempts = []
    drained = asyncio.Event()

    @asynccontextmanager
    async def post(session, url, **kwargs):
        attempts.append(url)
        if ":8002/" in url:
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        yield _answer(409 if ":8001/" in url else 200)

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    async with asyncio.timeout(2):
        unconfirmed = await central.deregister_pubkey("v", "m", b"key", "sig")

    assert len(attempts) == 3
    assert unconfirmed == [str(refused.uuid), str(silent.uuid)]
    assert drained.is_set()


@pytest.mark.parametrize(
    "signed_age, local_age, rental, remaining",
    [(16, 16, False, 9), (16, 16, True, 4), (-2, 6, False, 19), (8, 3, False, 17)],
)
async def test_delay_after_auth_counts_once_even_with_skew(
    central, monkeypatch, signed_age, local_age, rental, remaining
):
    monkeypatch.setattr(es.settings, "RENTAL_REQUEST_HOOK", "https://hook.test")
    central.get_executors_for_validator = AsyncMock(return_value=_nodes(1))
    central.send_pubkey_to_executor = AsyncMock(return_value=None)
    now = time.monotonic()

    await central.register_pubkey(
        "v", "m", b"key", "sig", requested_at=time.time() - signed_age,
        received_at=now - local_age, is_rental_request=rental,
    )

    deadline = central.send_pubkey_to_executor.call_args.kwargs["deadline"]
    assert deadline - now == pytest.approx(remaining, abs=0.1)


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
    upload = operation == "register_pubkey"
    expected_requests = 6 if upload else 3  # A cold owner lookup starts alongside each upload.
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
    monkeypatch.setattr(aiohttp.ClientSession, "get", wait_for_cancel)
    owner = {"owner_hotkey_signatures": {"owner": "signed"}} if upload else {}

    pending = asyncio.create_task(getattr(central, operation)("v", "m", b"key", "sig", **owner))
    await asyncio.wait_for(all_waiting.wait(), timeout=2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert len(drained) == expected_requests
    assert all(session.closed for session in sessions)


async def test_cutoff_keeps_prompt_results_and_separates_silence_from_refusal(central, monkeypatch, caplog):
    prompt, refused, timed_out, silent = _nodes(4)
    central.get_executors_for_validator = AsyncMock(return_value=[prompt, refused, timed_out, silent])
    monkeypatch.setattr(es, "UPLOAD_SSH_KEY_BUDGET_SECONDS", 16.2)
    attempts = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        attempts.append(url)
        if ":8002/" in url:
            raise TimeoutError
        if ":8003/" in url:
            await asyncio.Event().wait()
        yield _answer(409, b'{"detail":"busy"}') if ":8001/" in url else _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    with caplog.at_level("INFO", logger=es.__name__):
        async with asyncio.timeout(2):
            registration = await central.register_pubkey(
                "v", "m", b"marker-key", "marker-signature",
                requested_at=time.time() - 16, received_at=time.monotonic() - 16,
            )

    assert len(set(attempts)) == len(attempts) == 4
    assert registration.known_executor_ids == [str(node.uuid) for node in (prompt, refused, timed_out, silent)]
    assert [node.uuid for node in registration.accepted] == [str(prompt.uuid)]
    assert registration.refused == {str(refused.uuid): "HTTP 409: busy"}
    summaries = {record.msg.message: record.msg.extra for record in caplog.records if isinstance(record.msg, es._m)}
    operation = summaries["Executor key operation"]
    assert operation["timeouts"] == operation["retry_skipped_budget"] == operation["cutoffs"] == 1
    assert operation["elapsed_ms"] > 0 and "remaining_ms" in operation
    summary = summaries["Sent pubkey register to executors"]
    assert summary["accepted_executors"] == summary["refused"] == 1
    assert summary["unanswered"] == 2
    assert "marker-key" not in caplog.text
    assert "marker-signature" not in caplog.text


async def test_saturated_bulk_capacity_leaves_room_for_targeted_operations(central, monkeypatch):
    monkeypatch.setattr(es, "_bulk_slots", asyncio.BoundedSemaphore(1))
    blocked, rental, cleanup = _nodes(3)
    central.get_executors_for_validator = AsyncMock(return_value=[blocked])
    other = es.ExecutorService(Mock(), Mock(), signer=central.signer)
    other.get_executors_for_validator = AsyncMock(side_effect=[[rental], [cleanup], [rental], [rental]])
    occupied = asyncio.Event()
    attempts = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        attempts.append(url)
        if ":8000/" in url:
            occupied.set()
            await asyncio.Event().wait()
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    async with asyncio.timeout(2):
        bulk = asyncio.create_task(central.register_pubkey("v", "m", b"bulk", "sig"))
        try:
            await occupied.wait()
            monkeypatch.setattr(es, "UPLOAD_SSH_KEY_BUDGET_SECONDS", 0.15)
            leased = await other.register_pubkey("v", "n", b"rent", "sig", str(rental.uuid), is_rental_request=True)
            unconfirmed = await other.deregister_pubkey("v", "n", b"old", "sig", str(cleanup.uuid))
            queued = await other.register_pubkey("v", "n", b"bulk", "sig")
        finally:
            bulk.cancel()
            await asyncio.gather(bulk, return_exceptions=True)
        recovered = await other.register_pubkey("v", "n", b"next", "sig")

    assert [node.uuid for node in leased.accepted] == [str(rental.uuid)]
    assert unconfirmed == []
    assert queued.accepted == [] and queued.refused == {}
    assert [node.uuid for node in recovered.accepted] == [str(rental.uuid)]
    assert len(attempts) == 4


@pytest.mark.parametrize("cached_owner", [None, "previous"])
async def test_owner_retry_can_read_identity_with_a_single_bulk_slot(central, monkeypatch, cached_owner):
    monkeypatch.setattr(es, "_bulk_slots", asyncio.BoundedSemaphore(1))
    (node,) = _nodes(1)
    central.get_executors_for_validator = AsyncMock(return_value=[node])
    if cached_owner:
        es._executor_own_hotkeys[str(node.uuid)] = cached_owner
    signatures = {"previous": "old-signature", "current": "new-signature"}
    entries = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        entries.append(kwargs["json"].get("owner_hotkey_signatures"))
        yield _answer(403) if len(entries) == 1 else _answer()

    @asynccontextmanager
    async def get(session, url, **kwargs):
        identity = {"nonce": kwargs["params"]["nonce"], "miner_hotkey": "current"}
        yield _answer(200, json.dumps(identity).encode())

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)

    async with asyncio.timeout(2):
        registration = await central.register_pubkey("v", "m", b"key", "sig", owner_hotkey_signatures=signatures)

    assert [info.uuid for info in registration.accepted] == [str(node.uuid)]
    assert registration.refused == {}
    assert entries == [{"previous": "old-signature"} if cached_owner else None, {"current": "new-signature"}]
    assert es._executor_own_hotkeys[str(node.uuid)] == "current"
    central.signer.sign.assert_called_once_with("key")


@pytest.mark.parametrize("operation", ["register_pubkey", "deregister_pubkey"])
async def test_expired_request_never_starts_portal_lookup(central, operation):
    central.get_executors_for_validator = AsyncMock(return_value=_nodes(1))

    with pytest.raises(TimeoutError):
        await getattr(central, operation)("v", "m", b"key", "sig", received_at=time.monotonic() - 26)

    central.get_executors_for_validator.assert_not_awaited()
    central.signer.sign.assert_not_called()


async def test_cutoff_during_identity_lookup_preserves_explicit_refusal(central, monkeypatch):
    (node,) = _nodes(1)
    central.get_executors_for_validator = AsyncMock(return_value=[node])
    es._executor_own_hotkeys[str(node.uuid)] = "previous"
    monkeypatch.setattr(es, "UPLOAD_SSH_KEY_BUDGET_SECONDS", 0.15)

    @asynccontextmanager
    async def post(session, url, **kwargs):
        yield _answer(403, b'{"detail":"wrong owner"}')

    @asynccontextmanager
    async def get(session, url, **kwargs):
        await asyncio.Event().wait()
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)

    registration = await central.register_pubkey(
        "v", "m", b"key", "sig", owner_hotkey_signatures={"previous": "signed"},
    )

    assert registration.accepted == []
    assert registration.refused == {str(node.uuid): "HTTP 403: wrong owner"}


@pytest.mark.parametrize("budget, expected_attempts", [(3.999, 1), (4.0, 2)])
async def test_connection_retry_needs_room_for_delay_and_minimum_attempt(central, monkeypatch, budget, expected_attempts):
    central.get_executors_for_validator = AsyncMock(return_value=_nodes(1))
    now = time.monotonic()

    async def retry_delay(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(es.asyncio, "sleep", retry_delay)
    monkeypatch.setattr(es, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(es, "UPLOAD_SSH_KEY_BUDGET_SECONDS", budget)
    attempts = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        attempts.append(session)
        if len(attempts) == 1:
            raise aiohttp.ClientConnectionError
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    registration = await central.register_pubkey("v", "m", b"key", "sig")

    assert len(attempts) == expected_attempts and len(set(attempts)) == 1
    assert attempts[0].closed
    assert len(registration.accepted) == expected_attempts - 1
    assert registration.refused == {}
    central.signer.sign.assert_called_once_with("key")


@pytest.mark.parametrize("clock_offset", [-8, 8])
async def test_authenticated_cleanup_still_runs_with_clock_skew(central, monkeypatch, clock_offset):
    node, = _nodes(1)
    central.get_executors_for_validator = AsyncMock(return_value=[node])
    removed = []

    @asynccontextmanager
    async def post(session, url, **kwargs):
        removed.append(url)
        yield _answer()

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    monkeypatch.setattr(es, "time", SimpleNamespace(time=lambda: 1_800_000_000, monotonic=time.monotonic))
    unconfirmed = await central.deregister_pubkey(
        "v", "m", b"key", "sig", requested_at=1_800_000_000 + clock_offset,
        received_at=time.monotonic(),
    )

    assert unconfirmed == []
    assert removed == [f"http://{node.address}:{node.port}/remove_ssh_key"]


async def test_prompt_upload_can_learn_identity_after_reply(central, monkeypatch):
    node, = _nodes(1)
    central.get_executors_for_validator = AsyncMock(return_value=[node])
    release = asyncio.Event()

    @asynccontextmanager
    async def post(session, url, **kwargs):
        yield _answer()

    @asynccontextmanager
    async def get(session, url, **kwargs):
        await release.wait()
        identity = {"nonce": kwargs["params"]["nonce"], "miner_hotkey": "owner"}
        yield _answer(200, json.dumps(identity).encode())

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)

    async with asyncio.timeout(1):
        registration = await central.register_pubkey(
            "v", "m", b"key", "sig", owner_hotkey_signatures={"owner": "signed"}
        )
        release.set()
        await asyncio.gather(*es._identity_reads)

    assert len(registration.accepted) == 1
    assert es._executor_own_hotkeys[str(node.uuid)] == "owner"
