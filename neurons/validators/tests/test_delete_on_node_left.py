"""DAH-6531: the delete for the node a moved pod left removes, by the inspected ID, only the pod's container that the
left placement's create made (labelled with the pod and its create command id)."""

# ruff: noqa: F811 — the docker_service fixture is imported from test_docker_service
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from services.container_service import _bypasses_renting_in_progress
from payload_models.payloads import (
    BaseServerRequest,
    ContainerDeleted,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    FailedContainerErrorCodes,
    FailedContainerRequest,
)
from services.docker_service import _node_left_delete_command, inflight_creates

from tests.test_delete_drops_dirty_volume import _delete, _delete_payload, _layer_commit_answers, _wire_delete
from tests.test_docker_service import (  # noqa: F401
    _make_ssh_command_result,
    docker_service,
    mock_dependencies,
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

    # a removal that answered 0 is followed by the listing of the pod's layer commits only
    assert all(kind == "ssh" for kind, _ in order) and len(order) == (2 if status == 0 else 1)
    if expected is None:
        assert isinstance(result, ContainerDeleted)
    else:
        assert isinstance(result, FailedContainerRequest) and result.error_code is expected


@pytest.mark.asyncio
async def test_the_node_left_loses_the_pods_layer_commits_too(docker_service, monkeypatch):
    # review: a platform recreate's commits on the node a pod moved away from would stay on that host's disk
    rm_seen: list[str] = []
    _wire_delete(docker_service, monkeypatch, _layer_commit_answers(["sha256:new\nsha256:old\n", ""], rm_seen))

    result = await _delete(docker_service, _payload())

    assert isinstance(result, ContainerDeleted)
    assert len(rm_seen) == 1 and "docker image rm sha256:new sha256:old" in rm_seen[0]


@pytest.mark.asyncio
async def test_a_layer_commit_left_on_the_node_left_is_never_answered_as_deleted(docker_service, monkeypatch):
    rm_seen: list[str] = []
    _wire_delete(docker_service, monkeypatch, _layer_commit_answers(["sha256:new\n", "sha256:new\n"], rm_seen))

    result = await _delete(docker_service, _payload())

    assert isinstance(result, FailedContainerRequest) and "layer commits" in result.msg
    # the backend holds the pod's removal on this code only, never on a delete that failed for another reason
    assert result.error_code == FailedContainerErrorCodes.KeptLayerCommitsNotRemoved
    assert len(rm_seen) == 1


@pytest.mark.asyncio
async def test_an_unread_layer_commit_listing_on_the_node_left_does_not_fail_the_delete(docker_service, monkeypatch):
    # review (2708, 11 Dec): any `image ls` failure failed the whole delete, also for a pod with no commits; the
    # normal delete treats it as non-fatal
    answers = _layer_commit_answers([], [])

    async def answer(command: str):
        if "docker image ls" in command and "label=lium.pod-layer=" in command:
            return _make_ssh_command_result(exit_status=1, stderr="error during connect")
        return await answers(command)

    _wire_delete(docker_service, monkeypatch, answer)

    result = await _delete(docker_service, _payload())

    assert isinstance(result, ContainerDeleted)


@pytest.mark.asyncio
async def test_the_node_left_is_dialled_through_the_checked_public_address(docker_service, monkeypatch):
    from tests.test_delete_drops_dirty_volume import _executor_info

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

    from tests.test_delete_drops_dirty_volume import _executor_info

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
