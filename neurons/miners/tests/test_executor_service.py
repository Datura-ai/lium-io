"""
Tests for ExecutorService SSH key payload construction.

Focus: verify that validator_signature is correctly forwarded in the POST
body sent to the executor when registering or removing SSH public keys.
"""
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import bittensor
import pytest
import services.executor_service as es
from datura.requests.miner_requests import ExecutorSSHInfo
from services.executor_service import ExecutorService

_SSH_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey123456789abcdef user@host"


@pytest.fixture(scope="module")
def miner_keypair():
    return bittensor.Keypair.create_from_uri("//LiumTestMiner")


@pytest.fixture
def executor_service(miner_keypair, monkeypatch):
    """ExecutorService with mocked DAO and wallet — no real DB or wallet needed."""
    service = ExecutorService(MagicMock(), MagicMock())

    # Replace settings in executor_service with a mock (Pydantic Settings does not allow
    # setattr of non-fields like get_bittensor_wallet).
    import services.executor_service as es_module

    mock_wallet = MagicMock()
    mock_wallet.get_hotkey.return_value = miner_keypair
    mock_settings = MagicMock()
    mock_settings.get_bittensor_wallet.return_value = mock_wallet
    mock_settings.CENTRAL_MODE = False
    monkeypatch.setattr(es_module, "settings", mock_settings)

    return service


@pytest.fixture(autouse=True)
def _no_known_identities():
    es._executor_own_hotkeys.clear()
    yield
    es._executor_own_hotkeys.clear()


@pytest.mark.asyncio
async def test_central_miner_lists_each_node_with_its_registered_host_key_from_one_portal_read(executor_service):
    """DAH-5729: the host key comes from the portal read the node list came from. The snapshot expiring while the
    uploads run (the second read would then be a slow bulk refresh) must not cause another portal call."""

    from clients.miner_portal_api import MinerPortalAPI

    keyed_node, unkeyed_node = str(uuid4()), str(uuid4())
    portal_items = [
        {"id": keyed_node.upper(), "validator_hotkey": "v", "executor_ip_address": "node.example.com",
         "executor_ip_port": "8001", "ssh_host_key": "ssh-ed25519 AAAAregistered",
         "node_hotkeys": ["5Account", "5Pool"], "account_claim": "claim-1"},
        {"id": unkeyed_node, "validator_hotkey": "v", "executor_ip_address": "203.0.113.5", "executor_ip_port": "8001"},
    ]
    es.settings.CENTRAL_MODE = True
    es.settings.RENTAL_REQUEST_HOOK = None
    reads = AsyncMock(side_effect=[portal_items, RuntimeError("portal read after the uploads")])

    async def answered(executor, *_args, **_kwargs):
        MinerPortalAPI._snapshot_fetched_at = None  # the cache expires mid-gather
        return ExecutorSSHInfo(
            uuid=str(executor.uuid), address=executor.address, port=executor.port, ssh_username="root",
            ssh_port=22, python_path="/p", root_dir="/r",
        )

    executor_service.send_pubkey_to_executor = answered
    with patch.object(MinerPortalAPI, "fetch_executors", reads):
        registration = await executor_service.register_pubkey("v", "m", _SSH_KEY.encode(), "0xaa")

    assert reads.await_count == 1
    by_id = {info.uuid: info for info in registration.accepted}
    assert by_id[keyed_node.lower()].expected_ssh_host_key == "ssh-ed25519 AAAAregistered"
    assert by_id[unkeyed_node].expected_ssh_host_key is None
    # DAH-6539: the account binding from the same read; none for a node the portal lists without it
    assert by_id[keyed_node.lower()].expected_node_hotkeys == ["5Account", "5Pool"]
    assert by_id[keyed_node.lower()].expected_account_claim == "claim-1"
    assert by_id[unkeyed_node].expected_node_hotkeys is None
