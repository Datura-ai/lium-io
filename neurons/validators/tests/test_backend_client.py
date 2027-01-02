"""Tests for BackendClient."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import bittensor
import pytest
from neurons.validators.src.clients import backend_client as backend_client_module
from neurons.validators.src.clients.backend_client import BackendClient, HealthCheckTimedOut
from pydantic import BaseModel
from tenacity import wait_none

from protocol.vc_protocol.compute_requests import (
    DefaultJobPauseResponse,
    FillerRunActiveResponse,
    PodRentalActiveResponse,
    RentedExecutorsResponse,
)


class SampleResponse(BaseModel):
    data: str
    count: int


@pytest.fixture
def reset_session():
    BackendClient._session = None
    yield
    BackendClient._session = None


@pytest.fixture
def mock_keypair():
    keypair = MagicMock()
    keypair.ss58_address = "5FakeValidatorHotkey"
    keypair.sign = MagicMock(return_value=b"\x00" * 64)
    return keypair


@pytest.fixture
def client(mock_keypair):
    return BackendClient(base_url="https://api.example.com", keypair=mock_keypair)


def create_mock_response(status: int, json_data: dict | None = None):
    mock_resp = AsyncMock()
    mock_resp.status = status
    mock_resp.json = AsyncMock(return_value=json_data)
    mock_resp.text = AsyncMock(return_value="error")
    mock_resp.content_type = "application/json"
    return mock_resp


def create_mock_session(mock_response):
    mock_session = AsyncMock()
    mock_session.closed = False
    mock_session.close = AsyncMock()

    async_cm = AsyncMock()
    async_cm.__aenter__ = AsyncMock(return_value=mock_response)
    async_cm.__aexit__ = AsyncMock(return_value=None)

    mock_session.request = MagicMock(return_value=async_cm)

    return mock_session


@pytest.mark.asyncio
async def test_get_success(reset_session, client):
    response_data = {"data": "test", "count": 42}
    mock_response = create_mock_response(200, response_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.get("/data", SampleResponse)

        assert result is not None
        assert result.data == "test"
        assert result.count == 42


@pytest.mark.asyncio
async def test_get_pod_rental_active_uses_internal_endpoint(client):
    expected = MagicMock()

    with patch.object(client, "_signed_request", AsyncMock(return_value=expected)) as mock_get:
        result = await client.get_pod_rental_active("pod-1")

    assert result is expected
    mock_get.assert_awaited_once_with(
        "GET",
        "/internal/pods/pod-1/rental-active",
        PodRentalActiveResponse,
        timeout=10,
    )


@pytest.mark.asyncio
async def test_get_filler_run_active_flags_missing_container(client):
    # container_missing=True must ride on the query string — the backend's zombie-run
    # reconciliation (DAH-2471) is fed by exactly this flag; a plain re-check sends none.
    expected = MagicMock()

    with patch.object(client, "_signed_request", AsyncMock(return_value=expected)) as mock_get:
        result = await client.get_filler_run_active("run-1", container_missing=True)

    assert result is expected
    mock_get.assert_awaited_once_with(
        "GET",
        "/internal/filler-runs/run-1/active?container_missing=true",
        FillerRunActiveResponse,
        timeout=10,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boot_id", "path"),
    [
        (
            "0f3a85d0-b861-4fca-a353-dc374fffa971",
            "/internal/filler-runs/run-1/active?container_missing=true&boot_id=0f3a85d0-b861-4fca-a353-dc374fffa971",
        ),
        ("not-a-boot-id&x=1", "/internal/filler-runs/run-1/active?container_missing=true"),
        (None, "/internal/filler-runs/run-1/active?container_missing=true"),
    ],
    ids=["boot_id", "malformed_dropped", "none"],
)
async def test_get_filler_run_active_sends_only_a_well_formed_boot_id_with_the_missing_report(client, boot_id, path):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as mock_get:
        await client.get_filler_run_active("run-1", container_missing=True, boot_id=boot_id)

    mock_get.assert_awaited_once_with("GET", path, FillerRunActiveResponse, timeout=10)


@pytest.mark.asyncio
async def test_get_filler_run_active_sends_the_gpu_set_move_and_the_check_start(client):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as mock_get:
        await client.get_filler_run_active(
            "run-1",
            container_missing=True,
            gpu_set_moved=True,
            check_started_at=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        )

    mock_get.assert_awaited_once_with(
        "GET",
        "/internal/filler-runs/run-1/active"
        "?container_missing=true&gpu_set_moved=true&check_started_at=2026-12-07T12:00:00%2B00:00",
        FillerRunActiveResponse,
        timeout=10,
    )


@pytest.mark.asyncio
async def test_a_check_start_without_the_move_flag_is_not_sent(client):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as mock_get:
        await client.get_filler_run_active(
            "run-1", container_missing=True, check_started_at=datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
        )

    mock_get.assert_awaited_once_with(
        "GET", "/internal/filler-runs/run-1/active?container_missing=true", FillerRunActiveResponse, timeout=10
    )


@pytest.mark.asyncio
async def test_the_re_check_reaches_the_server_with_the_query_it_signed(reset_session):
    # aiohttp normalises the query before sending, so the signature has to cover the target as it arrives
    from aiohttp import web

    keypair = bittensor.Keypair.create_from_uri("//recheck")
    received = {}

    async def handler(request: web.Request) -> web.Response:
        received["target"] = request.raw_path
        received["headers"] = dict(request.headers)
        return web.json_response({"active": True})

    app = web.Application()
    app.router.add_get("/api/internal/filler-runs/run-1/active", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        client = BackendClient(base_url=f"http://127.0.0.1:{port}/api", keypair=keypair)
        await client.get_filler_run_active(
            "run-1",
            container_missing=True,
            gpu_set_moved=True,
            check_started_at=datetime(2026, 12, 7, 12, 0, 5, 123456, tzinfo=UTC),
        )
    finally:
        await BackendClient.close_session()
        await runner.cleanup()

    target = received["target"].removeprefix("/api")
    assert "check_started_at=" in target
    headers = received["headers"]
    message = BackendClient.signed_request_message("GET", target, b"", headers["timestamp"])
    assert keypair.verify(message, bytes.fromhex(headers["signature"].removeprefix("0x")))


@pytest.mark.asyncio
async def test_get_filler_run_active_without_flag_keeps_plain_path(client):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as mock_get:
        await client.get_filler_run_active("run-1")

    mock_get.assert_awaited_once_with(
        "GET",
        "/internal/filler-runs/run-1/active",
        FillerRunActiveResponse,
        timeout=10,
    )


@pytest.mark.asyncio
async def test_get_non_200_status(reset_session, client):
    mock_response = create_mock_response(500)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.get("/data", SampleResponse)
        assert result is None


@pytest.mark.asyncio
async def test_get_validation_error(reset_session, client):
    invalid_data = {"wrong_field": "value"}
    mock_response = create_mock_response(200, invalid_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.get("/data", SampleResponse)
        assert result is None


@pytest.mark.asyncio
async def test_get_timeout(reset_session, client):
    mock_session = AsyncMock()
    async_cm = AsyncMock()
    async_cm.__aenter__ = AsyncMock(side_effect=TimeoutError())
    async_cm.__aexit__ = AsyncMock()
    mock_session.request = MagicMock(return_value=async_cm)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.get("/data", SampleResponse, timeout=1)
        assert result is None


@pytest.mark.asyncio
async def test_get_with_signature(reset_session, client):
    response_data = {"data": "test", "count": 42}
    mock_response = create_mock_response(200, response_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        await client.get("/data", SampleResponse, add_signature=True)

        call_args = mock_session.request.call_args
        headers = call_args.kwargs.get("headers", {})
        assert "hotkey" in headers
        assert "timestamp" in headers
        assert "signature" in headers


@pytest.mark.asyncio
async def test_post_success(reset_session, client):
    request_data = {"action": "create"}
    response_data = {"data": "created", "count": 1}
    mock_response = create_mock_response(200, response_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.post("/submit", SampleResponse, json_data=request_data)

        assert result is not None
        assert result.data == "created"


@pytest.mark.asyncio
async def test_check_executor_health_sends_loopback_plugin_only_when_given(client):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as post:
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001)
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, loopback_plugin="vloopback:v2")

    assert "loopback_plugin" not in post.await_args_list[0].kwargs["json_data"]
    assert post.await_args_list[1].kwargs["json_data"]["loopback_plugin"] == "vloopback:v2"


@pytest.mark.asyncio
async def test_check_executor_health_sends_the_host_port_only_when_given(client):
    # DAH-6946: the host port a mapped outside port is forwarded to
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as post:
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 5892)
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 5892, host_port=41002)

    assert "host_port" not in post.await_args_list[0].kwargs["json_data"]
    assert post.await_args_list[1].kwargs["json_data"]["host_port"] == 41002


@pytest.mark.asyncio
@pytest.mark.parametrize("nonce", [None, "4c545331" + "00" * 28])
async def test_check_executor_health_sends_owner_hotkeys_with_the_dated_nonce_it_was_given(client, nonce):
    """The backend signs owner hotkeys only with a dated nonce, so the health check sends the owner hotkeys next to the
    nonce the caller passes (upload_nonce_for_miner: none for a miner not proven to relay it)."""
    with (
        patch.object(backend_client_module, "portal_owner_hotkeys", return_value={"5OtherAccount"}),
        patch.object(client, "_signed_request", AsyncMock(return_value=None)) as post,
    ):
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, upload_nonce=nonce)

    sent = post.await_args.kwargs["json_data"]
    assert sent["owner_hotkeys"] == ["5OtherAccount"]
    assert sent.get("upload_nonce") == nonce


@pytest.mark.asyncio
async def test_check_executor_health_sends_the_upload_nonce_only_when_given(client):
    with patch.object(client, "_signed_request", AsyncMock(return_value=None)) as post:
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001)
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, upload_nonce="ab" * 32)

    assert "upload_nonce" not in post.await_args_list[0].kwargs["json_data"]
    assert post.await_args_list[1].kwargs["json_data"]["upload_nonce"] == "ab" * 32


@pytest.mark.asyncio
async def test_check_executor_health_bounds_the_whole_call_including_retries(reset_session, client):
    # the first attempt drops late, the retry would start a fresh full-length wait
    async def drop_late():
        await asyncio.sleep(0.15)
        raise aiohttp.ClientOSError(104, "Connection reset by peer")

    async def hang():
        await asyncio.sleep(10)

    attempts = []
    for enter in (drop_late, hang):
        async_cm = AsyncMock()
        async_cm.__aenter__ = AsyncMock(side_effect=enter)
        async_cm.__aexit__ = AsyncMock(return_value=None)
        attempts.append(async_cm)
    mock_session = AsyncMock()
    mock_session.closed = False
    mock_session.request = MagicMock(side_effect=attempts)
    client.CONNECTION_RETRY_BACKOFF_SECONDS = (0.0, 0.0)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        started = asyncio.get_running_loop().time()
        with pytest.raises(HealthCheckTimedOut):
            await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, timeout=0.2)

    assert asyncio.get_running_loop().time() - started < 0.35


@pytest.mark.asyncio
async def test_a_health_check_that_runs_out_its_wait_is_a_timeout_not_a_failed_request(reset_session, client):
    # the request's own timeout lies past the wait, so running out of time never reads as an API error (None)
    async def hang():
        await asyncio.sleep(10)

    async_cm = AsyncMock()
    async_cm.__aenter__ = AsyncMock(side_effect=hang)
    async_cm.__aexit__ = AsyncMock(return_value=None)
    mock_session = AsyncMock()
    mock_session.closed = False
    mock_session.request = MagicMock(return_value=async_cm)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        with pytest.raises(HealthCheckTimedOut) as raised:
            await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, timeout=0.2)

    assert raised.value.timeout == 0.2
    assert mock_session.request.call_args.kwargs["timeout"].total > 0.2


@pytest.mark.asyncio
async def test_url_construction(reset_session, client):
    response_data = {"data": "test", "count": 42}
    mock_response = create_mock_response(200, response_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        await client.get("/some/path", SampleResponse)

        call_args = mock_session.request.call_args
        assert call_args[0] == ("GET", "https://api.example.com/some/path")


@pytest.mark.asyncio
async def test_session_has_no_total_timeout_cap(reset_session):
    """Regression for DAH-1939: session-level total timeout must not cap per-request timeouts."""
    session = await BackendClient.get_session()
    try:
        assert session.timeout.total is None, (
            "Session-level total timeout must be None so per-request timeouts apply as authored"
        )
    finally:
        await BackendClient.close_session()


@pytest.mark.asyncio
async def test_per_request_timeout_outlives_old_session_cap(reset_session, mock_keypair):
    """Regression for DAH-1939: a request slower than the old 30s cap must complete.

    Spins up a local aiohttp server that delays response by ~1.5s, then issues a POST
    with explicit timeout=5. Before the fix, the 30s session cap would have allowed
    this; the analogous production case (35s response, 300s per-request timeout) was
    being killed at 30s. We use compressed durations here to keep the test fast, and
    additionally assert the session timeout is None (see the test above).
    """
    from aiohttp import web

    async def slow_handler(_request: web.Request) -> web.Response:
        await asyncio.sleep(1.5)
        return web.json_response({"data": "ok", "count": 1})

    app = web.Application()
    app.router.add_post("/slow", slow_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        client = BackendClient(base_url=f"http://127.0.0.1:{port}", keypair=mock_keypair)
        result = await client.post("/slow", SampleResponse, timeout=5)
        assert result is not None
        assert result.data == "ok"
    finally:
        await BackendClient.close_session()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_per_request_timeout_still_enforced(reset_session, mock_keypair):
    """Per-request timeout is honoured (returns None on timeout)."""
    from aiohttp import web

    assertion_complete = asyncio.Event()

    async def slow_handler(_request: web.Request) -> web.Response:
        try:
            await asyncio.wait_for(assertion_complete.wait(), timeout=2.0)
        except TimeoutError:
            pass
        return web.json_response({"data": "ok", "count": 1})

    app = web.Application()
    app.router.add_post("/slow", slow_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        client = BackendClient(base_url=f"http://127.0.0.1:{port}", keypair=mock_keypair)
        result = await client.post("/slow", SampleResponse, timeout=1)
        assert result is None
        assertion_complete.set()
    finally:
        await BackendClient.close_session()
        await runner.cleanup()


def test_rented_executors_response_defaults_filler_mapping():
    result = RentedExecutorsResponse.model_validate({"executors": {}})

    assert result.executors == {}
    assert result.filler_containers_by_executor == {}


def test_rented_executors_response_keeps_customer_rentals_separate_from_filler():
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {
                "executor-123": {
                    "miner_hotkey": "miner-hotkey",
                    "executor_ip_address": "127.0.0.1",
                    "executor_ip_port": "22",
                    "pods": [
                        {
                            "pod_id": "pod-1",
                            "container_name": "pod_pod-1",
                            "rented_ports": [8080],
                        }
                    ],
                }
            },
            "filler_containers_by_executor": {"executor-123": "filler_active"},
        }
    )

    assert result.executors["executor-123"].pods[0].container_name == "pod_pod-1"
    assert result.filler_containers_by_executor == {"executor-123": "filler_active"}
    assert result.get_filler_container("executor-123") == "filler_active"
    assert result.get_filler_container("executor-456") is None


def test_rented_executors_response_filters_non_filler_container_names():
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "filler_containers_by_executor": {
                "executor-123": "filler_active",
                "executor-456": "pod_customer-rental",
                "executor-789": "container_arbitrary",
            },
        }
    )

    assert result.filler_containers_by_executor == {"executor-123": "filler_active"}


@pytest.mark.asyncio
async def test_get_all_rented_executors_parses_filler_mapping(reset_session, client):
    response_data = {
        "executors": {},
        "filler_containers_by_executor": {
            "executor-123": "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a",
            "executor-456": "pod_customer-rental",
        },
    }
    mock_response = create_mock_response(200, response_data)
    mock_session = create_mock_session(mock_response)

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.get_all_rented_executors()

    assert result is not None
    assert result.executors == {}
    assert result.filler_containers_by_executor == {
        "executor-123": "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cycle_snapshot_block", "path"),
    [
        (7200, "/internal/executors/rented?snapshot_cycle=7200"),
        (None, "/internal/executors/rented"),
    ],
)
async def test_cycle_snapshot_read_adds_the_query_flag(
    reset_session, client, cycle_snapshot_block, path
):
    # DAH-6400: the backend counts only the cycle's read toward a resumed node's idle-pay hold
    mock_session = create_mock_session(create_mock_response(200, {"executors": {}}))

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        await client.get_all_rented_executors(cycle_snapshot_block=cycle_snapshot_block)

    call = mock_session.request.call_args
    url = str(call.args[1] if len(call.args) > 1 else call.kwargs.get("url"))
    assert url.endswith(path)


def create_mock_session_with_attempts(side_effects):
    """Session whose request yields one side effect per attempt (exception or response)."""
    mock_session = AsyncMock()
    mock_session.closed = False

    cms = []
    for effect in side_effects:
        async_cm = AsyncMock()
        if isinstance(effect, BaseException):
            async_cm.__aenter__ = AsyncMock(side_effect=effect)
        else:
            async_cm.__aenter__ = AsyncMock(return_value=effect)
        async_cm.__aexit__ = AsyncMock(return_value=None)
        cms.append(async_cm)

    mock_session.request = MagicMock(side_effect=cms)

    return mock_session


@pytest.mark.asyncio
async def test_get_session_bounds_keepalive_timeout(reset_session):
    """DAH-2360: pooled connections must not idle past the keepalive window."""
    session = await BackendClient.get_session()
    try:
        assert session.connector._keepalive_timeout == BackendClient.KEEPALIVE_TIMEOUT_SECONDS
    finally:
        await BackendClient.close_session()


# The backend API server's gunicorn --keep-alive (DAH-7300): it closes an idle connection after this long.
BACKEND_SERVER_KEEP_ALIVE_SECONDS = 120


def test_pooled_connections_idle_out_before_the_backend_closes_them():
    # a pooled connection the server already closed fails the request before it reaches the backend
    assert BackendClient.KEEPALIVE_TIMEOUT_SECONDS < BACKEND_SERVER_KEEP_ALIVE_SECONDS


@pytest.mark.asyncio
async def test_post_retries_connection_error_then_succeeds(reset_session, client):
    """DAH-2360: broken pipe on a stale pooled connection is retried, not surfaced."""
    ok_response = create_mock_response(200, {"data": "ok", "count": 1})
    mock_session = create_mock_session_with_attempts(
        [aiohttp.ClientOSError(32, "Broken pipe"), ok_response]
    )

    with (
        patch.object(BackendClient, "get_session", return_value=mock_session),
        patch("asyncio.sleep", new=AsyncMock()),
    ):
        result = await client.post("/submit", SampleResponse)

    assert result is not None
    assert result.data == "ok"
    assert mock_session.request.call_count == 2


@pytest.mark.asyncio
async def test_get_retries_server_disconnected_then_succeeds(reset_session, client):
    ok_response = create_mock_response(200, {"data": "ok", "count": 1})
    mock_session = create_mock_session_with_attempts(
        [aiohttp.ServerDisconnectedError(), ok_response]
    )

    with (
        patch.object(BackendClient, "get_session", return_value=mock_session),
        patch("asyncio.sleep", new=AsyncMock()),
    ):
        result = await client.get("/data", SampleResponse)

    assert result is not None
    assert result.data == "ok"
    assert mock_session.request.call_count == 2


@pytest.mark.asyncio
async def test_post_returns_none_when_connection_retries_exhausted(reset_session, client):
    attempts = 1 + BackendClient.CONNECTION_RETRY_ATTEMPTS
    mock_session = create_mock_session_with_attempts(
        [aiohttp.ClientOSError(32, "Broken pipe") for _ in range(attempts)]
    )
    sleep_mock = AsyncMock()

    with (
        patch.object(BackendClient, "get_session", return_value=mock_session),
        patch("asyncio.sleep", new=sleep_mock),
    ):
        result = await client.post("/submit", SampleResponse)

    assert result is None
    assert mock_session.request.call_count == attempts
    assert [c.args[0] for c in sleep_mock.await_args_list] == list(
        BackendClient.CONNECTION_RETRY_BACKOFF_SECONDS
    )


@pytest.mark.asyncio
async def test_post_timeout_is_not_retried(reset_session, client):
    """Timeouts may have reached the backend — retrying could double-run long operations."""
    mock_session = create_mock_session_with_attempts([TimeoutError()])

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.post("/submit", SampleResponse, timeout=1)

    assert result is None
    assert mock_session.request.call_count == 1


@pytest.mark.asyncio
async def test_post_generic_client_error_is_not_retried(reset_session, client):
    mock_session = create_mock_session_with_attempts([aiohttp.ClientError("boom")])

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        result = await client.post("/submit", SampleResponse)

    assert result is None
    assert mock_session.request.call_count == 1


def test_get_filler_containers_prefers_list_field_and_falls_back_to_legacy():
    # DAH-2465 additive protocol: the list field wins when present; an older backend that only sends
    # the single legacy map still yields its one filler (so deploy order never breaks protection).
    new_backend = RentedExecutorsResponse(
        executors={},
        filler_containers_by_executor={"exec-legacy-too": "filler_ignored"},
        all_filler_containers_by_executor={"exec-split": ["filler_a", "filler_b"]},
    )
    assert new_backend.get_filler_containers("exec-split") == ["filler_a", "filler_b"]

    old_backend = RentedExecutorsResponse(
        executors={},
        filler_containers_by_executor={"exec-single": "filler_only"},
    )
    assert old_backend.get_filler_containers("exec-single") == ["filler_only"]
    assert old_backend.get_filler_container("exec-single") == "filler_only"
    assert old_backend.get_filler_containers("exec-unknown") == []


@pytest.mark.asyncio
async def test_get_all_rented_executors_returns_none_after_three_empty_answers(client):
    """The retried read gives None after three empty answers."""
    rented_read_mock = AsyncMock(return_value=None)
    with patch.object(BackendClient, "get_rented_executors_now", rented_read_mock):
        result = await BackendClient.get_all_rented_executors.retry_with(wait=wait_none())(client)

    assert result is None
    assert rented_read_mock.await_count == 3


SIGNED_CALLS = [
    ("GET", "/internal/executors/rented", lambda c: c.get_rented_executors_now()),
    ("GET", "/internal/executors/rented?light=true", lambda c: c.get_rented_pod_targets()),
    ("GET", "/internal/pods/pod-1/rental-active", lambda c: c.get_pod_rental_active("pod-1")),
    (
        "POST",
        "/internal/pods/pod-1/host-reboot-recovered",
        lambda c: c.report_pod_host_reboot_recovered("pod-1", "2026-11-11T00:00:00Z"),
    ),
    (
        "POST",
        "/internal/pods/pod-1/gpu-drop",
        lambda c: c.report_rented_gpu_drop(
            "pod-1",
            state="fault",
            executor_id="e",
            first_seen_at="t0",
            consecutive_cycles=1,
            expected_gpu_count=8,
            visible_gpu_count=7,
            missing_uuids=["GPU-1"],
            nvml_error_code=None,
            faults=[],
            pod_gpu_count=8,
            rented_gpu_count=8,
            nvml_gpu_count=7,
        ),
    ),
    (
        "GET",
        "/internal/filler-runs/run-1/active?container_missing=true",
        lambda c: c.get_filler_run_active("run-1", container_missing=True),
    ),
    (
        "POST",
        "/validator/{hk}/executor-health-check",
        lambda c: c.check_executor_health("1.2.3.4", 8001, "hotkey", 9001),
    ),
    (
        "POST",
        "/validator/{hk}/verification-started",
        lambda c: c.report_verification_started(
            job_batch_id="b",
            miner_hotkey="5Miner",
            executor_uuids=["3f2504e0-4f89-11d3-9a0c-0305e82c3301"],
            started_at=datetime(2026, 11, 11, tzinfo=UTC),
        ),
    ),
    ("POST", "/v1/nvml-driver/report-unknown", lambda c: c.report_unknown_driver("580.1")),
    # calls through the plain get()/post() sign the whole request too (the 12 Nov storage-operations call did not)
    ("GET", "/internal/storage-operations/op-1/active", lambda c: c.get_storage_operation_active("op-1")),
    (
        "POST",
        "/internal/pods/pod-1/ssh-reachability",
        lambda c: c.report_pod_ssh_reachability(
            "pod-1", state="unreachable", since="t0", result="timeout", errno=None, observed_at="t1"
        ),
    ),
    ("GET", "/data?x=1", lambda c: c.get("/data?x=1", SampleResponse)),
    ("POST", "/submit", lambda c: c.post("/submit", SampleResponse, json_data={"b": 1, "a": 2})),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path", "call"), SIGNED_CALLS, ids=[p for _, p, _ in SIGNED_CALLS])
async def test_backend_calls_sign_the_whole_request(reset_session, method, path, call):
    # DAH-6169: the v1 signature covers method, path with query, body hash and timestamp, and the bytes sent are
    # the bytes signed, so the backend's whole-request check accepts every one of these calls
    keypair = bittensor.Keypair.create_from_uri("//DAH6169")
    client = BackendClient(base_url="https://api.example.com/api", keypair=keypair)
    mock_session = create_mock_session(create_mock_response(500))

    with patch.object(BackendClient, "get_session", return_value=mock_session):
        await call(client)

    kwargs = mock_session.request.call_args.kwargs
    path = path.format(hk=keypair.ss58_address)
    body = kwargs["data"] or b""
    assert mock_session.request.call_args.args == (method, f"https://api.example.com/api{path}")
    assert kwargs["json"] is None
    assert (method == "POST") == bool(body)
    headers = kwargs["headers"]
    message = BackendClient.signed_request_message(method, path, body, headers["timestamp"])
    assert headers["hotkey"] == keypair.ss58_address
    assert keypair.verify(message, bytes.fromhex(headers["signature"].removeprefix("0x")))


@pytest.mark.asyncio
async def test_check_executor_health_sends_the_portals_owner_hotkeys_for_the_listing(client, monkeypatch):
    # DAH-6740: the backend signs its health-check key for these, as the validator's own uploads do
    from clients import validator_portal_api

    monkeypatch.setattr(validator_portal_api, "_owner_hotkeys", {})
    monkeypatch.setattr(validator_portal_api, "_owner_hotkeys_read_at", None)
    validator_portal_api.remember_owner_hotkeys({"hotkey": ["5OwnerB", "5OwnerA"]})
    with patch.object(client, "_signed_request", new=AsyncMock(return_value=None)) as signed:
        await client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001)
        await client.check_executor_health("1.2.3.4", 8001, "another", 9001)

    owned, other = (call.kwargs["json_data"] for call in signed.await_args_list)
    assert owned["owner_hotkeys"] == ["5OwnerA", "5OwnerB"]
    assert "owner_hotkeys" not in other


@pytest.mark.asyncio
async def test_a_rented_list_read_carries_the_time_this_validator_asked_not_a_wire_value(client):
    """DAH-7071: the container cleanup measures a filler's age against the moment this validator asked."""
    answer = RentedExecutorsResponse.model_validate({"executors": {}, "read_at": 1.0})
    with (
        patch.object(backend_client_module.time, "time", return_value=123.0),
        patch.object(client, "_signed_request", AsyncMock(return_value=answer)),
    ):
        rented = await client.get_rented_executors_now()

    assert rented.read_at == 123.0


@pytest.mark.asyncio
async def test_a_short_read_does_not_wait_behind_the_health_checks(reset_session, mock_keypair):
    from aiohttp import web

    release = asyncio.Event()
    open_checks = 0

    async def health_check(_request: web.Request) -> web.Response:
        nonlocal open_checks
        open_checks += 1
        await release.wait()
        return web.json_response({})

    async def read(_request: web.Request) -> web.Response:
        return web.json_response({"data": "ok", "count": 1})

    app = web.Application()
    app.router.add_post("/{path:.*}", health_check)
    app.router.add_get("/read", read)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    client = BackendClient(base_url=f"http://127.0.0.1:{port}", keypair=mock_keypair)

    checks = [
        asyncio.create_task(client.check_executor_health("1.2.3.4", 8001, "hotkey", 9001, timeout=30))
        for _ in range(25)
    ]
    try:
        async with asyncio.timeout(5):
            while open_checks < 10:
                await asyncio.sleep(0.01)
        result = await client.get("/read", SampleResponse, timeout=2)
        assert result is not None and result.data == "ok"
        assert open_checks == 10
    finally:
        release.set()
        await asyncio.gather(*checks)
        await BackendClient.close_session()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_pause_default_job_posts_to_the_node_and_reads_the_answer(client):
    client._signed_request = AsyncMock(return_value=DefaultJobPauseResponse(paused=True))

    answer = await client.pause_default_job(
        miner_hotkey="5MinerA", executor_uuid="11111111-1111-1111-1111-111111111111"
    )

    assert answer.paused is True
    client._signed_request.assert_awaited_once_with(
        "POST",
        "/internal/executors/11111111-1111-1111-1111-111111111111/default-job/pause?miner_hotkey=5MinerA",
        DefaultJobPauseResponse,
        timeout=10,
    )
