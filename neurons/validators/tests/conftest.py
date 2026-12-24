import contextlib
import logging
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from datura.requests.miner_requests import ExecutorSSHInfo
from lium_core.shared_config import DEFAULT_SHARED_CONFIG
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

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

if TYPE_CHECKING:
    from services.task_service import JobResult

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


@pytest.fixture
def make_pcc_job() -> Callable[..., "JobResult"]:
    """Factory for a rental-price `JobResult` (one node, one GPU model, N cards) with the fields the
    per-count-cap algorithm reads, for any rental-price test that needs one without importing another
    test module's private helper (a rename there would break collection)."""
    from services.task_service import JobResult  # after the subtensor patch above, like the flow test's helper

    def _make(
        executor_id: str,
        gpu_model: str,
        gpu_count: int,
        *,
        is_rented: bool = False,
        supports_gpu_splitting: bool = False,
        gpu_splitting_min_count: int | None = None,
    ) -> JobResult:
        return JobResult(
            executor_info=ExecutorSSHInfo(
                uuid=executor_id, address="10.0.0.1", port=8080,
                ssh_username="root", ssh_port=22,
                python_path="/usr/bin/python3", root_dir="/tmp",
            ),
            score=1.0, job_score=1.0, job_batch_id="pcc-batch",
            log_status="success", log_text="ok",
            gpu_model=gpu_model, gpu_count=gpu_count, is_rented=is_rented,
            collateral_deposited=True, sysbox_runtime=True,
            supports_gpu_splitting=supports_gpu_splitting,
            gpu_splitting_min_count=gpu_splitting_min_count,
        )

    return _make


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
def _loopback_fakes_stand_in_for_public_nodes(request):
    """Tests run their fake nodes on loopback or on the documentation ranges (TEST-NET-1/2/3), which the validator
    refuses as a node address in production (services/node_host.py `_check_literal`). Here those stand in for a
    public node; every other non-public address is still refused. test_node_host.py tests the real rule."""
    if request.module.__name__.endswith("test_node_host"):
        yield
        return
    import contextlib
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
def no_docker_hub_digest():
    """Keep both the rent path and the cached-image check offline."""
    async def no_digest(image: str) -> None:
        return None

    with (
        patch("services.docker_service.fetch_docker_hub_digest", no_digest),
        patch("services.task.checks.cached_template_verification.fetch_docker_hub_digest", no_digest),
    ):
        yield


@pytest.fixture(autouse=True)
def no_registry_lookup_for_executor_build():
    """The image check asks the registry whether an outdated digest is ours; no answer keeps tests offline."""
    with patch(
        "services.task.checks.executor_image.executor_build_published", AsyncMock(return_value=None)
    ) as lookup:
        yield lookup


@pytest.fixture(autouse=True)
def no_rental_start_record_on_fake_hosts():
    """A customer create records each GPU's power at rental start and fails when the host cannot report
    it; the create tests' fake hosts answer no nvidia-smi. test_gpu_power_limit.py tests the record
    through `neurons.validators.src.services.gpu_power_limit`, a module this patch does not touch."""
    async def skip_rental_start_record(*args, **kwargs) -> None:
        return None

    with patch("services.gpu_power_limit._record_rental_start_ratios", skip_rental_start_record):
        yield


@pytest.fixture(autouse=True)
def pod_ssh_answers_on_create_path(request):
    """create_container connects to the pod's mapped SSH port before ContainerCreated; tests have no pod there.
    test_pod_ssh_before_created.py covers the check itself (marker real_pod_ssh_check)."""
    if request.node.get_closest_marker("real_pod_ssh_check"):
        yield None
        return
    with patch("services.docker_service._raise_unless_pod_ssh_answers", AsyncMock(return_value=None)) as check:
        yield check


@pytest.fixture(autouse=True)
def host_docker_answers_on_stuck_filler_removal(request):
    """A filler rm that times out asks the host's dockerd for its version; the fake hosts answer no `docker version`.
    test_host_docker_liveness.py covers the read itself (marker real_docker_liveness)."""
    if request.node.get_closest_marker("real_docker_liveness"):
        yield None
        return
    with patch(
        "services.docker_service.DockerService._require_host_docker_answers", AsyncMock(return_value=None)
    ) as check:
        yield check


@pytest.fixture(autouse=True)
def pod_bridge_guarded_on_fake_hosts(request):
    """A pod starts only once its bridge has the host's egress drop (DAH-6737); fake hosts have no iptables.
    test_docker_service.py covers the guard itself (marker real_egress_guard). The create's first check writes an
    older executor's rules over SSH and reads them back (an edit refuses an unread one); test_rental_egress_guard.py
    covers that write and read (marker real_first_rules_read)."""
    with patch("services.docker_service.apply_rules", AsyncMock(return_value=({}, None))), patch(
        "services.docker_service.verify_rules",
        AsyncMock(return_value=({"missing": [], "boot": []}, None)),
    ) if not request.node.get_closest_marker("real_first_rules_read") else contextlib.nullcontext():
        if request.node.get_closest_marker("real_egress_guard"):
            # the host-side bridge reservation runs a host script; test_rental_egress_guard.py covers it
            with patch("services.task.checks.rental_egress_guard.reserve_pod_bridge", AsyncMock()), patch(
                "services.task.checks.rental_egress_guard.release_pod_bridge", AsyncMock()
            ), patch(
                # the read-back after a write (a test checking the read itself sets its own)
                "services.task.checks.rental_egress_guard.read_back_rental_egress",
                AsyncMock(return_value=({}, None)),
            ):
                yield None
            return
        with patch(
            "services.docker_service.DockerService._guard_pod_network_before_start", AsyncMock(return_value=None)
        ) as guard:
            yield guard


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
def no_leftover_clock_locks_on_create_path():
    """create_container resets leftover GPU clock locks (Redis + -rgc); test_gpu_clocks.py covers that step."""
    async def no_leftover_locks(*args, **kwargs) -> list[str]:
        return []

    with patch("services.docker_service.reset_leftover_clock_locks", no_leftover_locks):
        yield


@pytest.fixture(autouse=True)
def no_kept_upload_probes_carried_between_tests():
    """The VerifyX check counts kept upload probes per (hotkey, uuid) for the process; tests share both."""
    yield
    for name in ("services.task.checks.verifyx", "neurons.validators.src.services.task.checks.verifyx"):
        module = sys.modules.get(name)
        if module is not None:
            module._kept_upload_probes.clear()
            module._package_fallback_probes.clear()


@pytest.fixture(autouse=True)
def no_fault_probe_streak_carried_between_tests():
    """The fault probe counts no-verdict cycles per (hotkey, uuid) for the process; tests share both."""
    yield
    for name in (
        "services.task.checks.gpu_fault_probe",
        "neurons.validators.src.services.task.checks.gpu_fault_probe",
    ):
        module = sys.modules.get(name)
        if module is not None:
            module._unknown_streak.clear()


@pytest.fixture(scope="session", autouse=True)
def setup_sql_logging():
    """Enable SQL query logging for all tests."""
    # Configure root logging to show INFO level
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True)

    # Enable SQLAlchemy engine logging - just set level, let basicConfig handle output
    sql_logger = logging.getLogger('sqlalchemy.engine')
    sql_logger.setLevel(logging.INFO)

    # Also enable pool logging for connection monitoring
    pool_logger = logging.getLogger('sqlalchemy.pool')
    pool_logger.setLevel(logging.DEBUG)

    print("✅ SQL logging enabled for all tests")


class InMemoryUnmarkedRecoveryStops:
    """The validator DB table of unmarked recovery stops, in memory: survives a test's simulated restart."""

    def __init__(self) -> None:
        self.pod_ids: set[str] = set()

    async def all_pod_ids(self) -> set[str]:
        return set(self.pod_ids)

    async def add(self, pod_id: str) -> bool:
        self.pod_ids.add(pod_id)
        return True

    async def remove(self, pod_id: str) -> bool:
        self.pod_ids.discard(pod_id)
        return True


@pytest.fixture(autouse=True)
def unmarked_recovery_stop_db():
    """docker_service writes its unmarked recovery stops through to the validator DB; tests keep it in memory."""
    from services import docker_service

    store = InMemoryUnmarkedRecoveryStops()
    saved = docker_service._unmarked_recovery_stop_dao, docker_service._UNMARKED_RECOVERY_STOPS_LOADED
    docker_service._unmarked_recovery_stop_dao, docker_service._UNMARKED_RECOVERY_STOPS_LOADED = store, False
    docker_service._UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED.clear()
    yield store
    docker_service._unmarked_recovery_stop_dao, docker_service._UNMARKED_RECOVERY_STOPS_LOADED = saved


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
def mock_ssh_client():
    """Mock SSH client for testing Docker operations."""
    client = AsyncMock()
    client.run = AsyncMock(return_value=MagicMock(exit_status=0, stdout="", stderr=""))
    return client


@pytest.fixture
def mock_redis_service():
    """Mock Redis service for testing port storage operations."""
    service = AsyncMock()
    service.lpush = AsyncMock()
    service.lrem = AsyncMock()
    service.lrange = AsyncMock(return_value=[])
    service.rpop = AsyncMock()
    return service


@pytest.fixture
def sample_executor_info():
    """Sample ExecutorSSHInfo for testing."""
    port_mappings = [[9000 + i, 9000 + i] for i in range(1005)]
    return ExecutorSSHInfo(
        uuid="test-executor-123",
        address="192.168.1.100",
        port=8080,
        ssh_username="root",
        ssh_port=22,
        port_mappings=str(port_mappings),
        port_range="40000-50000",
        python_path="/usr/bin/python3",
        root_dir="/tmp",
    )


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


@pytest_asyncio.fixture(scope="session")
async def test_engine():
    """Create an async engine for testing with SQLite in-memory database."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=True,
        future=True,
    )

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture
async def test_db_session(test_engine):
    """Create a test database session for each test."""
    from sqlalchemy.orm import sessionmaker

    async_session_maker = sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_maker() as session:
        yield session
        await session.rollback()


@pytest.fixture
def mock_async_session_maker(test_db_session):
    """Mock the global AsyncSessionMaker to use test database."""

    class MockContextManager:
        def __init__(self, session):
            self._session = session

        async def __aenter__(self):
            return self._session

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            if exc_type:
                await self._session.rollback()

    with patch("daos.base.AsyncSessionMaker") as mock_maker:
        mock_maker.return_value = MockContextManager(test_db_session)
        yield mock_maker


@pytest.fixture
def port_mapping_dao(mock_async_session_maker):
    """Create PortMappingDao for testing with test database."""
    from daos.port_mapping_dao import PortMappingDao

    return PortMappingDao()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_rental_probe_proof: read the rental-probe proof from Redis instead of assuming a pass on record"
    )


@pytest.fixture(autouse=True)
def _a_rental_probe_pass_on_record(request):
    """Every node has a rental-probe pass on record unless a test asks for the real read (DAH-7229): VerifyX and the
    all-cards run defer on a node no probe has passed on, which tests of those checks are not about."""
    import importlib

    if request.node.get_closest_marker("real_rental_probe_proof"):
        # the proof and unrecorded-failure memos are process state: one test's node must not carry into the next
        memos = []
        for name in ("services.task.checks.rental_probe", "neurons.validators.src.services.task.checks.rental_probe"):
            try:
                module = importlib.import_module(name)
            except ImportError:
                continue
            memos += [module._PROVEN_SEEN, module._UNRECORDED_FAILURE]
        for memo in memos:
            memo.clear()
        yield
        for memo in memos:
            memo.clear()
        return

    async def proven(ctx):
        return None

    # its own MonkeyPatch, not the shared fixture: requesting that one in an autouse fixture sets it up before the
    # event loop, so a test's own patches (time.monotonic in test_docker_service.py) would outlive the loop's teardown
    with pytest.MonkeyPatch.context() as patch:
        for name in ("services.task.checks.rental_probe", "neurons.validators.src.services.task.checks.rental_probe"):
            try:
                module = importlib.import_module(name)
            except ImportError:
                continue
            patch.setattr(module, "_unproven_standing", proven)
        yield
