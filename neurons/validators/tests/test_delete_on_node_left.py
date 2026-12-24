"""DAH-6531: the delete for the node a moved pod left removes, by the inspected ID, only the pod's container that the
left placement's create made (labelled with the pod and its create command id)."""
# ruff: noqa: F811 — the docker_service fixture is imported from test_docker_service

import shlex
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest
from core.config import settings
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import (
    BaseServerRequest,
    ContainerDeleted,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    FailedContainerErrorCodes,
    FailedContainerRequest,
    WorkloadKind,
)
from services.container_service import _bypasses_renting_in_progress
from services.docker_service import _node_left_delete_command, inflight_creates

from tests.test_docker_service import (  # noqa: F401
    FAKE_SSH_HOST_KEY,
    DummySSHConnectionManager,
    _make_ssh_command_result,
    docker_service,
    mock_dependencies,
    ssh_client_answering_through_run,
)
from tests.test_storage_volume_lock import VolumeLockRedis


def _executor_info(payload: ContainerDeleteRequest) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=payload.executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
    )








def _delete_payload(
    local_volume: str | None = "volume_dirty",
    workload_kind: WorkloadKind = WorkloadKind.CUSTOMER_RENTAL,
) -> ContainerDeleteRequest:
    return ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=workload_kind,
        container_name="pod_dirty",
        local_volume=local_volume,
    )




def _wire_delete(docker_service, monkeypatch, ssh_answers) -> list:
    """Returns one ordered log shared with the fake docker client, so the test sees the ssh
    commands and the SDK calls in the order they ran. `ssh_answers` is a callable (command ->
    result), a list consumed in order, or an exception every ssh command raises."""
    client = docker_service.rental_docker_client_factory.client
    order = client.container_call_order
    answers = iter(ssh_answers) if isinstance(ssh_answers, list) else None

    async def run(command, **kwargs):
        order.append(("ssh", command))
        if callable(ssh_answers):
            return await ssh_answers(command)
        if answers is None:
            raise ssh_answers
        return next(answers)

    ssh_client = ssh_client_answering_through_run(AsyncMock(side_effect=run))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    lock_redis = VolumeLockRedis()
    for call in ("add_volume_hold", "remove_volume_hold"):
        setattr(docker_service.redis_service, call, getattr(lock_redis, call))
    monkeypatch.setattr(settings, "POD_VOLUME_WIPE_BEFORE_STOP_ENABLED", True)
    return order


async def _delete(docker_service, payload):
    return await docker_service.delete_container(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )



LEFT_PLACEMENT = "placement-left"


def _payload() -> ContainerDeleteOnNodeLeftRequest:
    delete = _delete_payload()
    return ContainerDeleteOnNodeLeftRequest(
        **delete.model_dump(exclude={"message_type", "container_name"}),
        container_name=f"pod_{delete.pod_id}",
        create_command_id=LEFT_PLACEMENT,
    )


def _daemon(tmp_path: Path, containers: dict[str, str], sticky: bool = False) -> Path:
    """A docker stub: each file under containers/ is a container named as the file, holding "<id> <pod label>
    <create command id label>". inspect prints it, ps lists ids (by exact name, or all), rm deletes by id."""
    store = tmp_path / "containers"
    store.mkdir()
    for name, fields in containers.items():
        (store / name).write_text(fields)
    cs, log = shlex.quote(str(store)), shlex.quote(str(tmp_path / "calls"))
    stub = tmp_path / "docker"
    stub.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> {log}\n'
        'eval "last=\\${$#}"\n'
        'case "$1" in\n'
        f'  inspect) [ -e {cs}/"$last" ] && cat {cs}/"$last";;\n'
        f'  ps) case "$last" in name=*) n=${{last#name=^}}; n=${{n%\\$}}; [ -e {cs}/"$n" ] && cut -d" " -f1 {cs}/"$n";; '
        f'*) for f in {cs}/*; do [ -e "$f" ] && cut -d" " -f1 "$f"; done;; esac; exit 0;;\n'
        + ("  rm) ;;\n" if sticky else
           f'  rm) for f in {cs}/*; do [ "$(cut -d" " -f1 "$f")" = "$last" ] && rm -f "$f"; done; exit 0;;\n')
        + "esac\n"
    )
    stub.chmod(0o755)
    return stub


def _run(tmp_path: Path, payload, containers: dict[str, str], **stub) -> tuple[int, set[str]]:
    docker = _daemon(tmp_path, containers, **stub)
    command = _node_left_delete_command(payload).replace("/usr/bin/docker", str(docker))
    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
    return done.returncode, {path.name for path in (tmp_path / "containers").iterdir()}


def test_only_the_left_placements_container_goes_and_edit_containers_stay(tmp_path):
    payload = _payload()
    name = payload.container_name
    edit_copies = {f"{name}__prev": f"pid {payload.pod_id} {LEFT_PLACEMENT}",
                   f"kept_unmounted_{payload.pod_id}_1": f"kid {payload.pod_id} {LEFT_PLACEMENT}"}

    status, left = _run(tmp_path, payload, {name: f"cid {payload.pod_id} {LEFT_PLACEMENT}", **edit_copies})

    assert (status, left) == (0, set(edit_copies))


@pytest.mark.parametrize(
    "labels",
    ["{pod} placement-later", "{pod} ", "other-pod placement-left", " "],
    ids=["placed-back-later", "made-before-the-label", "another-pods", "unlabelled"],
)
def test_any_other_container_under_the_name_is_kept_and_answered_not_the_node_left(tmp_path, labels):
    payload = _payload()
    containers = {payload.container_name: "cid " + labels.format(pod=payload.pod_id)}

    assert _run(tmp_path, payload, containers) == (97, {payload.container_name})


def test_no_container_under_the_name_is_done(tmp_path):
    assert _run(tmp_path, _payload(), {}) == (0, set())


def test_the_left_placements_removal_keeps_its_anonymous_volumes(tmp_path):
    # an image-declared VOLUME with no mount over it: `-v` would remove it with the container
    payload = _payload()

    status, _ = _run(tmp_path, payload, {payload.container_name: f"cid {payload.pod_id} {LEFT_PLACEMENT}"})

    removals = [call for call in (tmp_path / "calls").read_text().splitlines() if call.startswith("rm ")]
    assert status == 0 and removals == ["rm -f cid"]


def test_a_container_still_there_after_the_removal_fails_the_delete(tmp_path):
    payload = _payload()

    assert _run(tmp_path, payload, {payload.container_name: f"cid {payload.pod_id} {LEFT_PLACEMENT}"}, sticky=True)[0] == 1


@pytest.mark.parametrize(
    "update",
    [
        {"create_command_id": ""},
        {"container_name": "pod_another-pod"},
    ],
)
def test_a_delete_that_names_no_placement_or_another_pod_is_refused(update):
    with pytest.raises(ValueError):
        _node_left_delete_command(_payload().model_copy(update=update))


def test_the_backend_message_parses_to_the_checked_delete():
    assert type(BaseServerRequest.parse(_payload().model_dump_json())) is ContainerDeleteOnNodeLeftRequest


def _host_exits(status: int):
    async def answer(command: str):
        return _make_ssh_command_result(exit_status=status)

    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected"),
    [(97, FailedContainerErrorCodes.NotTheNodeLeft), (0, None), (1, FailedContainerErrorCodes.UnknownError)],
)
async def test_one_host_command_decides_and_no_sdk_call_is_made(docker_service, monkeypatch, status, expected):
    order = _wire_delete(docker_service, monkeypatch, _host_exits(status))

    result = await _delete(docker_service, _payload())

    assert len(order) == 1 and order[0][0] == "ssh"
    if expected is None:
        assert isinstance(result, ContainerDeleted)
    else:
        assert isinstance(result, FailedContainerRequest) and result.error_code is expected


@pytest.mark.asyncio
async def test_the_node_left_is_dialled_through_the_checked_public_address(docker_service, monkeypatch):
    pass

    _wire_delete(docker_service, monkeypatch, _host_exits(0))
    monkeypatch.setattr("services.node_host.public_host_sock", dial := AsyncMock(return_value={}))
    payload = _payload()
    executor = _executor_info(payload)

    assert isinstance(await _delete(docker_service, payload), ContainerDeleted)
    dial.assert_awaited_once()
    assert dial.await_args.args[:2] == (executor.address, executor.ssh_port)


@pytest.mark.asyncio
async def test_a_create_of_the_pod_running_on_the_node_left_refuses_the_delete_and_is_not_cancelled(
    docker_service, monkeypatch
):
    order = _wire_delete(docker_service, monkeypatch, _host_exits(0))
    payload = _payload()
    source = (payload.miner_hotkey, payload.executor_id)

    with inflight_creates.track(payload.pod_id, source):
        result = await _delete(docker_service, payload)

    assert isinstance(result, FailedContainerRequest) and order == []
    assert not inflight_creates.is_cancelled(payload.pod_id, source)


@pytest.mark.asyncio
async def test_the_replacements_create_on_another_registration_does_not_block_the_delete(docker_service, monkeypatch):
    # a late create from the node left is answered with this delete while the replacement creates;
    # the label, create id and inspected id checks keep the replacement's container
    _wire_delete(docker_service, monkeypatch, _host_exits(0))
    payload = _payload()
    replacement = ("miner-b", "replacement-executor")

    with inflight_creates.track(payload.pod_id, replacement):
        result = await _delete(docker_service, payload)

    assert isinstance(result, ContainerDeleted)
    assert not inflight_creates.is_cancelled(payload.pod_id, replacement)


@pytest.mark.asyncio
async def test_a_create_of_the_pod_registered_during_the_removal_is_never_answered_as_deleted(docker_service, monkeypatch):
    payload = _payload()
    tracked = inflight_creates.track(payload.pod_id, (payload.miner_hotkey, payload.executor_id))

    async def registers_meanwhile(command: str):
        tracked.__enter__()
        return _make_ssh_command_result(exit_status=0)

    _wire_delete(docker_service, monkeypatch, registers_meanwhile)
    try:
        result = await _delete(docker_service, payload)
    finally:
        tracked.__exit__(None, None, None)

    assert isinstance(result, FailedContainerRequest)


@pytest.mark.asyncio
async def test_a_create_that_started_and_ended_during_the_removal_is_never_answered_as_deleted(
    docker_service, monkeypatch
):
    # gone again when the removal returns, but it may have made its container after the removal ran
    payload = _payload()

    async def creates_meanwhile(command: str):
        with inflight_creates.track(payload.pod_id, (payload.miner_hotkey, payload.executor_id)):
            pass
        return _make_ssh_command_result(exit_status=0)

    _wire_delete(docker_service, monkeypatch, creates_meanwhile)

    assert isinstance(await _delete(docker_service, payload), FailedContainerRequest)
    assert isinstance(await _delete(docker_service, payload), FailedContainerRequest)  # each removal is watched
    _wire_delete(docker_service, monkeypatch, _host_exits(0))
    assert isinstance(await _delete(docker_service, payload), ContainerDeleted)


@pytest.mark.asyncio
async def test_the_removal_never_touches_the_rented_machine_record_the_replacement_shares(docker_service, monkeypatch):
    # the record is keyed by endpoint, and the container name is the pod's on both registrations
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis
    from services.redis_service import RedisService

    pass

    _wire_delete(docker_service, monkeypatch, _host_exits(0))
    redis = RedisService.__new__(RedisService)
    redis.redis = FakeRedis(server=FakeServer())
    docker_service.redis_service = redis
    payload = _payload()
    executor = _executor_info(payload)
    await redis.add_rented_pod(executor, payload.pod_id, payload.container_name)

    assert isinstance(await _delete(docker_service, payload), ContainerDeleted)
    assert [c["name"] for c in (await redis.get_rented_machine(executor))["containers"]] == [payload.container_name]


def test_a_node_left_delete_is_never_declined_as_renting_in_progress():
    # the source create's pending flag outlives its run while its receipt is processed

    assert _bypasses_renting_in_progress(_payload())
    assert not _bypasses_renting_in_progress(ContainerDeleteRequest(**_delete_payload().model_dump(exclude={"message_type"})))


@pytest.mark.asyncio
async def test_a_plain_delete_leaves_the_build_artifacts_while_another_registrations_create_of_the_pod_runs(
    docker_service, monkeypatch
):
    # named by the pod alone: a moved pod's create on a daemon both registrations share may be building under them
    _wire_delete(docker_service, monkeypatch, _host_exits(0))
    monkeypatch.setattr(docker_service, "_cleanup_custom_build_artifacts", cleaned := AsyncMock())
    payload = _delete_payload()

    await _delete(docker_service, payload)
    assert cleaned.await_args.kwargs["unless_create_runs"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("registers_after", [0, 1])
async def test_a_create_of_the_pod_registered_before_a_build_artifact_removal_keeps_it(docker_service, registers_after):
    # checked right before each removal: a create registering while the delete awaits keeps what it builds
    tracked = inflight_creates.track("pod-1", ("miner-b", "replacement-executor"))
    ran: list[str] = []

    async def run(command: str, check: bool = False):
        ran.append(command)

    ssh_client = MagicMock(run=run)
    if registers_after == 0:
        tracked.__enter__()
    else:
        async def registers_after_first(command: str, check: bool = False):
            ran.append(command)
            tracked.__enter__()

        ssh_client.run = registers_after_first
    try:
        await docker_service._cleanup_custom_build_artifacts(
            ssh_client=ssh_client, pod_id="pod-1", default_extra={}, unless_create_runs=True
        )
    finally:
        tracked.__exit__(None, None, None)

    assert len(ran) == registers_after
    await docker_service._cleanup_custom_build_artifacts(
        ssh_client=MagicMock(run=run), pod_id="pod-1", default_extra={}, unless_create_runs=True
    )
    assert len(ran) == registers_after + 2  # no create: both go


@pytest.mark.asyncio
async def test_a_create_the_delete_cancelled_never_keeps_the_build_artifacts(docker_service):
    # its abort may outlast the delete's wait and exit without its own removal: nothing else removes them
    executor = ("miner-a", "executor-a")
    ran: list[str] = []

    async def run(command: str, check: bool = False):
        ran.append(command)

    with inflight_creates.track("pod-1", executor):
        assert inflight_creates.cancel("pod-1", executor)
        await docker_service._cleanup_custom_build_artifacts(
            ssh_client=MagicMock(run=run), pod_id="pod-1", default_extra={}, unless_create_runs=True
        )

    assert len(ran) == 2


def test_overlapping_node_left_deletes_each_see_the_creates_started_in_their_block():
    # the lists start equal: the inner block leaving must not take the outer block's list with it
    executor = ("miner-a", "executor-a")
    with inflight_creates.watch_starts("pod-1", executor) as outer:
        with inflight_creates.watch_starts("pod-1", executor):
            pass
        with inflight_creates.track("pod-1", executor):
            pass
        assert outer
