import contextlib
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from lium_core.shared_config import DEFAULT_SHARED_CONFIG

from constants import TOTAL_BURN_EMISSION

# Settings is instantiated during test collection through app imports. These
# defaults keep unit tests self-contained without requiring a local validator env.
os.environ.setdefault("BITTENSOR_WALLET_NAME", "test-wallet")
os.environ.setdefault("BITTENSOR_WALLET_HOTKEY_NAME", "test-hotkey")
os.environ.setdefault("SQLALCHEMY_DATABASE_URI", "sqlite:///:memory:")
os.environ.setdefault("ASYNC_SQLALCHEMY_DATABASE_URI", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")

# Prevent network calls during module-level SharedConfigClient instantiation.
# core/config.py creates `shared_client = SharedConfigClient(...)` at import time, which
# otherwise performs a blocking HTTP fetch against the live API. We make _fetch return a
# hermetic config pinned to the production burn value (TOTAL_BURN_EMISSION) so tests
# exercise production behaviour, not the lium-core offline fallback (intentionally left
# stale at the old value). This patch must run before test collection.
_TEST_SHARED_CONFIG = DEFAULT_SHARED_CONFIG.model_copy(
    update={"total_burn_emission": TOTAL_BURN_EMISSION}
)
_shared_config_patcher = patch(
    "lium_core.shared_config.client.SharedConfigClient._fetch",
    return_value=_TEST_SHARED_CONFIG,
)
_shared_config_patcher.start()

from helpers import make_context

# Prevent wallet KeyFileError during module-level PriceProvider() instantiation in rental_price.py.
# rental_price.py creates PriceProvider() as a class variable at import time; after the
# price_provider.py update, PriceProvider.__init__ calls SubtensorClient.get_instance() which
# reads the wallet keypair file. This patch must run before test collection.
_subtensor_patcher = patch(
    "clients.subtensor_client.SubtensorClient.get_instance",
    return_value=MagicMock(),
)
_subtensor_patcher.start()


@pytest.fixture(autouse=True)
def _fresh_validator_process_idle_passes():
    """DAH-5933: idle passes live in the validator process (executor_rollout._idle_passes); each test is a new one."""
    from services.executor_rollout import _idle_passes

    _idle_passes.clear()


@pytest.fixture(autouse=True)
def _driver_branch_floors_not_yet_enforced():
    """The branch floors are on by default and their rental hold starts at a wall-clock time
    (NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM): a test that is not about them sees neither, and none changes its
    verdict when that time passes. A test of the floors sets the mode, and the start time to 0, itself."""
    from unittest import mock

    from core.config import settings

    # not monkeypatch: an autouse request would set it up first and so undo every test's own patches last, after the
    # other fixtures' teardowns (a test's patched time.monotonic then ran dry in a teardown)
    with (
        mock.patch.object(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "log"),
        mock.patch.object(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 2**62),
    ):
        yield


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-snapshot",
        action="store_true",
        default=False,
        help="Update expected_output in snapshot JSON instead of asserting",
    )


@pytest.fixture
def update_snapshot(request: pytest.FixtureRequest) -> bool:
    return request.config.getoption("--update-snapshot")


@pytest.fixture(autouse=True)
def _loopback_fakes_stand_in_for_public_nodes():
    """Tests run their fake nodes on loopback or on the documentation ranges (TEST-NET-1/2/3), which the validator
    refuses as a node address in production (services/node_host.py `_check_literal`). Here those stand in for a
    public node; every other non-public address is still refused."""
    import importlib
    import ipaddress

    # tests load the module as services.node_host and as neurons.validators.src.services.node_host: two module objects,
    # each with its own _check_literal, so both are patched
    modules = [importlib.import_module("services.node_host")]
    with contextlib.suppress(ImportError):
        modules.append(importlib.import_module("neurons.validators.src.services.node_host"))
    documentation = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]

    def allowing_stand_ins(real):
        def allow_stand_ins(host: str, port: int) -> None:
            h = host.strip("[]")
            if h == "localhost":
                return
            try:
                addr = ipaddress.ip_address(h.split("%", 1)[0])
            except ValueError:
                addr = None
            if addr is not None and (addr.is_loopback or any(addr in n for n in documentation)):
                return
            real(host, port)

        return allow_stand_ins

    with contextlib.ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "_check_literal", allowing_stand_ins(module._check_literal)))
        yield


@pytest.fixture(autouse=True)
def first_owner_hotkeys_read_already_done():
    """Signed uploads wait for the validator's first owner-hotkeys read (DAH-6740); tests start past it.
    test_ssh_key_signing.py covers the wait itself."""
    from clients import validator_portal_api

    with patch.object(validator_portal_api, "_owner_hotkeys_read_once", True), patch.object(
        validator_portal_api, "_owner_read", None
    ):
        yield


@pytest.fixture(autouse=True)
def _no_collateral_rpc():
    """CollateralStatusCheck never reaches a real RPC: no miner has an EVM address unless a test says so.

    Not monkeypatch: an autouse fixture that requests it moves its undo after the event loop's teardown,
    and a test that patched time.monotonic with a finite iterator then fails there."""
    from services import collateral_status

    async def _refuse(batch):
        raise AssertionError("collateral RPC called in a unit test")

    saved = collateral_status._reader
    collateral_status._reader = collateral_status.CollateralStatusReader(
        rpc=_refuse, evm_address_for_hotkey=lambda _hotkey: None
    )
    yield
    collateral_status._reader = saved


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


@pytest.fixture
def mock_aiohttp_session():
    """Mock aiohttp session for testing HTTP requests."""
    with patch("aiohttp.ClientSession") as mock_session_class:
        session = AsyncMock()
        mock_session_class.return_value.__aenter__.return_value = session

        response = AsyncMock()
        response.status = 200
        response.json = AsyncMock(return_value={"status": "ok"})
        session.get.return_value.__aenter__.return_value = response
        session.post.return_value.__aenter__.return_value = response

        yield session
