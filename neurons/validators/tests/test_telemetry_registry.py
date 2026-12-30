import asyncio
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import key_id
from redis.asyncio import Redis
from redis.exceptions import NoPermissionError

from core.validator import MINER_SCORES_KEY
from services.telemetry_registry import (
    LATEST_REPORT_TTL_SECONDS,
    READER,
    REGISTRY,
    REGISTRY_TTL_SECONDS,
    TelemetryRegistry,
    latest_report_key,
    read_host_keys,
)
from tests.test_incentive_flow import _run_sync_with_jobs

pytest_plugins = ["fixtures.incentive_fixtures"]

# Redis ACL digest for the literal "test" on the temporary Unix socket.
TEST_ACL_HASH = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"


def checked_node(key, *, executor=None, verified=True):
    public = key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
    return SimpleNamespace(
        executor_info=SimpleNamespace(uuid=str(executor or uuid4()), ssh_host_key=public),
        ssh_host_key_verified=verified,
        node_account_passed=True,
        node_account_mismatched=False,
        carried_for_renter_gpu_reset=False,
        carried_for_rental_change=False,
    )


def test_duplicate_key_excludes_both_registrations_even_with_comments():
    key = Ed25519PrivateKey.generate().public_key()
    first, second = checked_node(key), checked_node(key)
    second.executor_info.ssh_host_key += " optional-comment"

    assert read_host_keys({"a": [first], "b": [second]}).verified_bindings == {}


def test_ambiguous_executor_and_unverified_keys_are_not_bound():
    key = Ed25519PrivateKey.generate().public_key()
    executor = uuid4()
    rotated = checked_node(Ed25519PrivateKey.generate().public_key(), executor=executor)
    original = checked_node(key, executor=executor)
    unknown = checked_node(Ed25519PrivateKey.generate().public_key(), verified=False)

    assert read_host_keys({"miner": [original, rotated, unknown]}).verified_bindings == {}


def test_rejected_account_cannot_register_a_pinned_key():
    node = checked_node(Ed25519PrivateKey.generate().public_key())
    node.node_account_passed = False

    assert read_host_keys({"miner": [node]}).verified_bindings == {}


@pytest.mark.parametrize("flag", ["carried_for_rental_change", "carried_for_renter_gpu_reset"])
def test_carried_verdict_cannot_extend_a_key(flag):
    node = checked_node(Ed25519PrivateKey.generate().public_key())
    setattr(node, flag, True)

    assert not read_host_keys({"miner": [node]}).verified_bindings


def test_one_bad_or_multiline_key_does_not_discard_other_nodes():
    key = Ed25519PrivateKey.generate().public_key()
    valid, bad, multiple = checked_node(key), checked_node(key), checked_node(key)
    bad.executor_info.ssh_host_key = "ssh-ed25519 malformed"
    multiple.executor_info.ssh_host_key += "\n" + valid.executor_info.ssh_host_key

    bindings = read_host_keys({"miner": [bad, valid, multiple]}).verified_bindings

    assert list(bindings) == [key_id(key)]
    assert valid.executor_info.uuid in bindings[key_id(key)]


@pytest.mark.asyncio
async def test_registry_failure_does_not_stop_validation(
    validator_with_mocks, create_neuron_info, create_job_result, mock_settings, monkeypatch,
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    acl = validator.redis_service.redis.acl_setuser
    acl.side_effect = TimeoutError("unavailable")
    monkeypatch.setattr(mock_settings, "TELEMETRY_READER_PASSWORD_HASH", TEST_ACL_HASH)
    miner = create_neuron_info(uid=2, hotkey="miner")
    node = create_job_result(executor_id=str(uuid4()))

    await _run_sync_with_jobs(validator, [miner], {"miner": [node]})

    acl.assert_awaited_once()
    assert validator.completed_cycles_since_start == 1
    assert validator.last_completed_job_block is not None
    saved = validator.redis_service.mset.await_args.args[0]
    assert saved[validator.completed_job_block_key] == str(validator.last_completed_job_block)
    assert json.loads(saved[MINER_SCORES_KEY]) == validator.miner_scores
    assert validator.miner_scores["miner"] > 0


@pytest.fixture
def redis_socket(tmp_path, monkeypatch):
    server = shutil.which("redis-server")
    if not server:
        pytest.skip("local Redis required to verify ACL enforcement")
    # macOS limits Unix socket paths to 104 bytes.
    monkeypatch.chdir(tmp_path)
    socket = Path("test.sock")
    with subprocess.Popen(
        [server, "--port", "0", "--unixsocket", str(socket), "--save", "", "--appendonly", "no"],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
    ) as process:
        try:
            timeout = time.monotonic() + 5
            while not socket.exists():
                assert process.poll() is None and time.monotonic() < timeout
                time.sleep(0.01)
            yield str(socket)
        finally:
            process.terminate()


@pytest.mark.asyncio
async def test_rotation_and_scoped_reader_on_real_redis(redis_socket):
    key = Ed25519PrivateKey.generate().public_key()
    replacement = Ed25519PrivateKey.generate().public_key()
    executor = uuid4()
    async with (
        Redis(unix_socket_path=redis_socket) as writer,
        Redis(unix_socket_path=redis_socket, username=READER, password="test") as reader,
    ):
        registry = TelemetryRegistry(writer)
        resolver = TelemetryRegistry(reader)
        await registry.publish({"miner": [checked_node(key, executor=executor)]}, TEST_ACL_HASH)

        assert 0 < await writer.ttl(REGISTRY) <= REGISTRY_TTL_SECONDS
        assert await resolver.lookup(key_id(key)) == (executor, key)
        with pytest.raises(NoPermissionError):
            await reader.hget("another-key", "field")
        with pytest.raises(NoPermissionError):
            await reader.hset(REGISTRY, "field", "value")
        await registry.publish(
            {"miner": [checked_node(replacement, executor=executor)]}, TEST_ACL_HASH
        )
        assert await resolver.lookup(key_id(key)) is None
        assert await resolver.lookup(key_id(replacement)) == (executor, replacement)


async def seconds_left(redis, key):
    (seconds,) = await redis.httl(REGISTRY, key_id(key))
    return seconds


@pytest.mark.asyncio
async def test_a_host_the_wave_did_not_read_keeps_its_key_for_the_rest_of_its_hour(redis_socket):
    missed, present = (Ed25519PrivateKey.generate().public_key() for _ in range(2))
    missed_node, present_node = checked_node(missed), checked_node(present)
    unread_node = checked_node(missed, executor=missed_node.executor_info.uuid, verified=False)
    async with Redis(unix_socket_path=redis_socket) as writer:
        registry = TelemetryRegistry(writer)
        await registry.publish({"miner": [missed_node, present_node]}, TEST_ACL_HASH)
        await writer.hexpire(REGISTRY, 100, key_id(missed), key_id(present))

        await registry.publish({"miner": [unread_node, present_node]}, TEST_ACL_HASH)
        await registry.publish({}, TEST_ACL_HASH)

        assert await registry.lookup(key_id(missed))
        assert await seconds_left(writer, missed) <= 100
        assert await seconds_left(writer, present) > 3590
        await writer.hpexpire(REGISTRY, 1, key_id(missed))
        await asyncio.sleep(0.01)
        assert await registry.lookup(key_id(missed)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {"node_account_passed": False},
        {"carried_for_rental_change": True},
        {"carried_for_renter_gpu_reset": True},
    ],
    ids=["ended-before-the-account-check", "rental-change", "gpu-reset"],
)
async def test_a_run_without_a_verdict_neither_removes_nor_renews_a_key(redis_socket, state):
    key = Ed25519PrivateKey.generate().public_key()
    node = checked_node(key)
    async with Redis(unix_socket_path=redis_socket) as writer:
        registry = TelemetryRegistry(writer)
        await registry.publish({"miner": [node]}, TEST_ACL_HASH)
        await writer.hexpire(REGISTRY, 100, key_id(key))

        vars(node).update(state)
        await registry.publish({"miner": [node]}, TEST_ACL_HASH)

        assert 0 < await seconds_left(writer, key) <= 100


@pytest.mark.parametrize(
    "disproof",
    ["other-account", "shared-key", "two-keys", "rotated-in-an-unfinished-run", "moved-in-an-unfinished-run"],
)
def test_a_wave_contradicts_a_stored_key(disproof):
    key, another = (Ed25519PrivateKey.generate().public_key() for _ in range(2))
    node = checked_node(key)
    executor = node.executor_info.uuid
    rotated = checked_node(another, executor=executor)
    if disproof == "other-account":
        node.node_account_passed, node.node_account_mismatched = False, True
        wave = [node]
    elif disproof == "shared-key":
        wave = [node, checked_node(key)]
    elif disproof == "two-keys":
        wave = [node, rotated]
    elif disproof == "rotated-in-an-unfinished-run":
        rotated.node_account_passed = False
        wave = [rotated]
    else:
        moved = checked_node(key)
        moved.node_account_passed = False
        wave = [moved]

    host_keys = read_host_keys({"miner": wave})

    assert host_keys.verified_bindings == {}
    assert host_keys.contradict(key_id(key), UUID(executor))


def test_a_wave_does_not_contradict_a_host_it_did_not_judge():
    unread, unfinished = (Ed25519PrivateKey.generate().public_key() for _ in range(2))
    unread_node = checked_node(unread, verified=False)
    unfinished_node = checked_node(unfinished)
    unfinished_node.node_account_passed = False

    host_keys = read_host_keys({"miner": [unread_node, unfinished_node]})

    assert host_keys.verified_bindings == {}
    assert not host_keys.contradict(key_id(unread), UUID(unread_node.executor_info.uuid))
    assert not host_keys.contradict(key_id(unfinished), UUID(unfinished_node.executor_info.uuid))


@pytest.mark.asyncio
async def test_a_key_stored_without_its_own_expiry_gets_one(redis_socket):
    old, present = (Ed25519PrivateKey.generate().public_key() for _ in range(2))
    async with Redis(unix_socket_path=redis_socket) as writer:
        bindings = read_host_keys({"miner": [checked_node(old)]}).verified_bindings
        await writer.hset(REGISTRY, mapping=bindings)
        await writer.expire(REGISTRY, 100)

        await TelemetryRegistry(writer).publish({"miner": [checked_node(present)]}, TEST_ACL_HASH)

        assert 3590 < await seconds_left(writer, old) <= 3600
        assert await writer.ttl(REGISTRY) > 3590


def report(measured_at_ms):
    observation = json.loads(
        (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_text()
    )
    return json.dumps(
        dict(version=1, measured_at_ms=measured_at_ms, collection_ms=1000, observation=observation)
    ).encode()


@pytest.mark.asyncio
async def test_receiver_saves_the_latest_report_and_cannot_touch_other_keys(redis_socket, caplog):
    key = Ed25519PrivateKey.generate().public_key()
    executor = uuid4()
    caplog.set_level(logging.INFO, logger="services.telemetry_registry")
    async with (
        Redis(unix_socket_path=redis_socket) as writer,
        Redis(unix_socket_path=redis_socket, username=READER, password="test") as reader,
    ):
        validator = TelemetryRegistry(writer)
        receiver = TelemetryRegistry(reader)
        wave = {"miner": [checked_node(key, executor=executor)]}
        await validator.publish(wave, TEST_ACL_HASH)
        assert await validator.get_latest_report(executor) is None

        # the host's clock is wrong: only the time since we received the report counts
        now = time.time_ns() // 1_000_000
        await receiver.save_latest_report(executor, report(now + 300_000))
        await writer.expire(latest_report_key(executor), LATEST_REPORT_TTL_SECONDS - 95)
        caplog.clear()
        await validator.publish(wave, TEST_ACL_HASH)
        assert "0 of 1 verified executors have a fresh report" in caplog.text
        assert (await validator.get_latest_report(executor)).measured_at_ms == now + 300_000

        await receiver.save_latest_report(executor, report(now - 300_000))
        await validator.publish(wave, TEST_ACL_HASH)
        assert "1 of 1 verified executors have a fresh report" in caplog.text
        await receiver.save_latest_report(executor, report(now))

        latest = await validator.get_latest_report(executor)
        assert latest.measured_at_ms == now and latest.observation.ram_available_bytes == 2048
        assert 3595 < await writer.ttl(latest_report_key(executor)) <= 3600
        for forbidden in (REGISTRY, "another-key"):
            with pytest.raises(NoPermissionError):
                await reader.set(forbidden, "value")
        with pytest.raises(NoPermissionError):
            await receiver.get_latest_report(executor)


@pytest.mark.asyncio
async def test_last_report_times_of_a_fresh_an_old_and_an_expired_report(redis_socket):
    keys = {name: Ed25519PrivateKey.generate().public_key() for name in ("fresh", "old", "expired")}
    executors = {name: uuid4() for name in keys}
    async with Redis(unix_socket_path=redis_socket) as writer:
        registry = TelemetryRegistry(writer)
        wave = {"miner": [checked_node(key, executor=executors[name]) for name, key in keys.items()]}
        await registry.publish(wave, TEST_ACL_HASH)
        await registry.save_latest_report(executors["fresh"], report(0))
        await registry.save_latest_report(executors["old"], report(0))
        await writer.expire(latest_report_key(executors["old"]), LATEST_REPORT_TTL_SECONDS - 600)
        await registry.save_latest_report(uuid4(), report(0))  # not registered

        last_report_times = await registry.get_last_report_times()

        ages = {executor: time.monotonic() - received_at for executor, received_at in last_report_times.items()}
        assert ages == {
            str(executors["fresh"]): pytest.approx(0, abs=2),
            str(executors["old"]): pytest.approx(600, abs=2),
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run,configured", [(False, True), (True, True), (False, False)])
async def test_only_configured_live_wave_registers_its_verified_node(
    validator_with_mocks,
    create_neuron_info,
    create_job_result,
    mock_settings,
    monkeypatch,
    dry_run,
    configured,
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    miner = create_neuron_info(uid=2, hotkey="miner")
    node = create_job_result(executor_id=str(uuid4()))
    key = Ed25519PrivateKey.generate().public_key()
    node.executor_info.ssh_host_key = key.public_bytes(
        Encoding.OpenSSH, PublicFormat.OpenSSH
    ).decode()
    node.ssh_host_key_verified = True
    node.node_account_passed = True
    mock_settings.DRY_RUN = dry_run
    digest = TEST_ACL_HASH if configured else None
    monkeypatch.setattr(mock_settings, "TELEMETRY_READER_PASSWORD_HASH", digest)
    publish = AsyncMock()
    monkeypatch.setattr(TelemetryRegistry, "publish", publish)

    await _run_sync_with_jobs(validator, [miner], {"miner": [node]})

    if dry_run or not configured:
        publish.assert_not_awaited()
    else:
        publish.assert_awaited_once()
        wave, password_hash = publish.await_args.args
        assert password_hash == digest
        assert list(read_host_keys(wave).verified_bindings) == [key_id(key)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["carried_for_rental_change", "carried_for_renter_gpu_reset"])
async def test_carry_cannot_hide_a_shared_key_or_renew_a_binding(
    validator_with_mocks, create_neuron_info, create_job_result, mock_settings, monkeypatch, redis_socket, flag,
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    monkeypatch.setattr(mock_settings, "TELEMETRY_READER_PASSWORD_HASH", TEST_ACL_HASH)
    miner = create_neuron_info(uid=2, hotkey="miner")
    shared, single, fresh = (Ed25519PrivateKey.generate().public_key() for _ in range(3))
    nodes = []
    for key in (shared, shared, single, fresh):
        node = create_job_result(executor_id=str(uuid4()))
        node.executor_info.ssh_host_key = key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
        node.ssh_host_key_verified = True
        node.node_account_passed = True
        nodes.append(node)

    async def carry(wave, *args, **kwargs):
        for index in (1, 2):
            wave["miner"][index] = nodes[index].model_copy(update={flag: True, "ssh_host_key_verified": False})

    monkeypatch.setattr(validator, "carry_scores_over_renter_gpu_resets", carry)
    async with Redis(unix_socket_path=redis_socket) as writer:
        validator.redis_service.redis = writer
        # Machine specs omit both carried rows.
        await _run_sync_with_jobs(validator, [miner], {"miner": nodes}, expected_published_counts={"miner": 2})

        assert await writer.hkeys(REGISTRY) == [key_id(fresh).encode()]
