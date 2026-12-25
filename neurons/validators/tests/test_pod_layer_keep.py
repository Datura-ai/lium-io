"""DAH-8672: a recreate the platform started keeps the pod's files, or leaves the pod as it was."""

import asyncio
import contextlib
import json
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from helpers import FakeRedis, no_host_start_lock, shared_pod_start_stop_lock
from miner_jobs import pod_layer_swap
from payload_models.payloads import (
    ContainerCreated,
    ContainerWarningCode,
    CustomOptions,
    ExternalVolumeInfo,
    FailedContainerErrorCodes,
    FailedContainerRequest,
)
from services import docker_service, pod_layer_keep, rental_docker_sdk
from services.const import LIUM_IMAGE_LABEL
from services.container_cleanup import ContainerCleanup
from services.docker_service import DockerService, _CreateCancelledByDelete
from services.nvidia_devices import COUNTED_HOST_GPU_LIST_CMD
from services.pod_layer_keep import LayerNotKept, finish_layer_swap
from services.rental_docker_sdk import RENTAL_CREATE_TOKEN_LABEL, RentalDockerSdkClient
from test_container_cleanup import _real_rented_data
from test_dah2740_edit_park_then_swap import _run, _ssh_recording
from test_deploy_optimizations import _patch_happy, _payload, _ssh_result

OLD, NEW, IMAGE = "old-id", "new-id", "sha256:what-the-pod-runs"
SWAP = ["prepare", "park", "create", "exchange", "start"]


class Helper:
    """miner_jobs/pod_layer_swap.py as the validator sees it: a line in, a line out, a journal that outlives it."""

    disk_limit = "1g"

    def __init__(self, container=OLD, found_journal=False, answers=None):
        self.container = container
        self.journal = found_journal
        self.answers = answers or {}  # operation -> answers given before its ordinary one; None: the connection drops
        self.asked, self.events = [], []
        self.requests = {}

    def answer(self, do, **arguments):
        if do in ("undo", "commit", "delete"):
            self.journal = False
        if do == "prepare":
            self.journal = self.container is not None
            return {"container": self.container, **({"image": IMAGE, "disk_limit": self.disk_limit} if self.container else {})}
        return {"create": {"container": NEW}, "undo": {"pod": OLD}}.get(do, {})

    async def create_process(self, command):
        lines = asyncio.Queue()
        self.events.append("open")
        found = self.answers["recover"].pop(0) if "recover" in self.answers else OLD if self.journal else None
        lines.put_nowait(json.dumps({"ok": True, "pod": found}))
        self.journal = False

        def write(line):
            request = json.loads(line)
            do = request.pop("do")
            self.asked.append(do)
            self.events.append(do)
            self.requests[do] = request
            if queued := self.answers.get(do):
                scripted = queued.pop(0)
                refusal = {"ok": False, "detail": "", "retry": True, **(scripted or {})}
                lines.put_nowait("" if scripted is None else json.dumps(refusal))
            else:
                lines.put_nowait(json.dumps({"ok": True, **self.answer(do, **request)}))

        return Mock(
            stdin=Mock(write=write, write_eof=lambda: self.events.append("close")),
            stdout=Mock(readline=lines.get),
            wait_closed=AsyncMock(),
        )


@pytest.fixture
def recreate(monkeypatch):
    svc = DockerService(
        ssh_service=Mock(),
        redis_service=Mock(
            mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)),
            set=AsyncMock(),
            expire=AsyncMock(),
            delete=AsyncMock(),
            write_atomically=AsyncMock(),
            get_rented_machine=AsyncMock(return_value=None),
            rented_machines_synced=AsyncMock(return_value=True),
        ),
        attestation_service=Mock(),
    )
    svc.redis_service.pod_start_stop_lock = shared_pod_start_stop_lock({})
    svc._hold_pod_start_host_lock = no_host_start_lock
    svc._read_host_pid_max = AsyncMock(return_value=4_194_304)
    svc._read_host_ram_kib = AsyncMock(return_value=None)
    monkeypatch.setattr("services.docker_service.require_rental_egress_rules", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service._PORT_ALLOCATED_RETRY_SLEEP_SEC", 0)

    async def go(helper, after_undo="running", on_node="", start_error=None, start_takes=0, redis_set=None, volume_driver=None, stopped_pod_gpus=None, image_volumes=(), mounts=(), guard_refusal=None, capped=True, subpaths=True, volume_read=None, rented_since=None, **payload):
        svc.redis_service.set.side_effect = redis_set
        # a custom build: with the pod's container there, neither its build nor its tag is used
        defaults = {"local_volume": "volume_x", "keep_container_layer": True, "dockerfile_content": "FROM scratch"}
        payload = _payload(**{**defaults, **payload})
        ssh = _ssh_recording(after_undo=after_undo)
        answer = ssh.run.side_effect
        listed = SimpleNamespace(pod_id=payload.pod_id, created_at=rented_since)
        rented = SimpleNamespace(executors={payload.executor_id: SimpleNamespace(pods=[listed])})
        svc.backend_client = Mock(get_rented_executors_now=AsyncMock(return_value=rented))

        def run(cmd, *args, **kwargs):
            if "ls -A /v" in cmd:
                ssh.commands.append(cmd)
                return volume_read or _ssh_result(exit_status=125, stderr="docker: no answer")
            if cmd == f"/usr/bin/docker inspect -f '{{{{.Id}}}}' {NEW}":
                return _ssh_result(stdout=on_node, exit_status=0 if on_node else 1)
            if stopped_pod_gpus is not None:
                requested, node_gpus = stopped_pod_gpus
                if cmd.startswith("/usr/bin/docker ps -aq --no-trunc"):
                    return _ssh_result(stdout="the-stopped-pod\n")
                if "DeviceRequests" in cmd:
                    ssh.commands.append(cmd)
                    return _ssh_result(stdout=json.dumps([{"Capabilities": [["gpu"]], "DeviceIDs": requested}]))
                if cmd == COUNTED_HOST_GPU_LIST_CMD:
                    rows = [f"{uuid}, {minor}" for minor, uuid in enumerate(node_gpus or [])]
                    return _ssh_result(stdout="\n".join([str(len(rows)), *rows]), exit_status=0 if rows else 1)
            return answer(cmd, *args, **kwargs)

        ssh.run.side_effect = run
        run_with_retries = svc._run_rental_docker_create_with_port_retry
        _patch_happy(svc, monkeypatch, ssh)
        monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", run_with_retries)
        monkeypatch.setattr(svc, "_guard_pod_network_before_start", AsyncMock(return_value="net-id", side_effect=guard_refusal))
        monkeypatch.setattr(svc, "hold_node_until_probe_passes", AsyncMock())
        monkeypatch.setattr(svc, "_driver_of_reused_volume", AsyncMock(return_value=volume_driver))

        restart_key = f"stopped_by_recovery:{payload.pod_id}"

        def restart_on_record():
            redis = svc.redis_service
            written = [call for call in redis.set.await_args_list if call.args[0] == restart_key]
            # "renaming": the node check starts the pod, and a stop's own mark is not written over
            assert all(call.args[1] == "renaming" and call.kwargs["nx"] for call in written)
            return bool(written) and restart_key not in [call.args[0] for call in redis.delete.await_args_list]

        async def bring_up(**kwargs):
            helper.events.append(f"start {kwargs['container_name']}")
            helper.on_record_at_start = restart_on_record()
            helper.start_timeout = kwargs["start_timeout"]
            await asyncio.sleep(start_takes)
            if callable(start_error):
                start_error()
            if start_error:
                raise start_error

        monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock(side_effect=bring_up))
        # the real run on a Docker API double: what the helper gets is what Docker would have got
        api = Mock(
            api_version="1.45",
            create_host_config=dict,
            inspect_container=lambda container: {"Mounts": list(mounts)},
            create_container_config=lambda **config: {"Labels": config["labels"], **config},
        )
        sdk = RentalDockerSdkClient(api)
        monkeypatch.setattr(sdk, "_guarded_pod_network_sync", Mock(return_value={}))
        monkeypatch.setattr("services.rental_docker_sdk._require_icc_off", Mock())
        client = svc.rental_docker_client_factory.client
        client.run_container = sdk.run_container
        client.image_default_command = AsyncMock(return_value=((), ("sleep", "infinity")))
        client.image_volume_targets = AsyncMock(side_effect=lambda image: (image, image_volumes))
        client.supports_volume_subpath = lambda: subpaths
        monkeypatch.setattr(svc, "_reused_volume_is_capped", AsyncMock(return_value=capped))
        for step in ("_seed_fresh_workspace", "_make_image_volume_dirs"):
            monkeypatch.setattr(svc, step, AsyncMock())
        requested_image = payload.docker_image

        @contextlib.asynccontextmanager
        async def own_ssh(*args, **kwargs):
            yield Mock(
                create_process=helper.create_process, run=AsyncMock(return_value=_ssh_result()), is_closed=lambda: False
            )

        monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
        result = await asyncio.wait_for(_run(svc, payload), 20)
        # only the helper touches the pod's two containers
        assert not [c for c in ssh.commands if any(f"docker {verb}" in c for verb in ("rename", "stop", "rm", "start"))]
        assert not api.create_container.called and not api.start.called
        assert not client.pulled_images
        return SimpleNamespace(
            result=result,
            svc=svc,
            payload=payload,
            requested_image=requested_image,
            pod=f"pod_{payload.pod_id}",
            executor_id=payload.executor_id,
            restart_on_record=restart_on_record(),
            commands=ssh.commands,
        )

    return go


@pytest.mark.asyncio
async def test_the_replacement_gets_the_files_and_the_old_container_goes_before_the_reply(recreate):
    helper = Helper()
    done = await recreate(helper)

    assert isinstance(done.result, ContainerCreated)
    assert helper.events == ["open", *SWAP, "commit", "close"]
    prepared, created = helper.requests["prepare"], helper.requests["create"]
    # also under the name the recovery parks a pod it stopped (__stopped): the pod's only copy then
    assert prepared["names"] == [done.pod, f"{done.pod}__prev", f"{done.pod}__stopped"]
    own = f"kept_layer_swap:{done.executor_id}:{done.payload.pod_id}"
    assert own in [call.args[0] for call in done.svc.redis_service.set.await_args_list]
    done.svc.redis_service.delete.assert_any_await(own)  # this recreate is over
    assert not done.restart_on_record
    assert helper.requests["park"]["aside"].startswith(prepared["kept_prefix"])  # a name no sweep removes
    assert created["version"] == "1.45"
    assert created["config"]["image"] == IMAGE  # not the template's tag, and no build
    assert created["config"]["Labels"][RENTAL_CREATE_TOKEN_LABEL] == prepared["token"]
    assert ContainerWarningCode.ContainerLayerGone not in done.result.warnings


@pytest.mark.parametrize("requested, kept, reported, other", [
    (2, "1g", 1, {}),
    (None, "1g", 1, {}),
    (2, None, None, {}),
    (4, "1g", 3, {"is_sysbox": True, "volume_driver": "vloopback:v2"}),  # and 2 GB for its inner Docker
    (3, "2g", 4, {"is_sysbox": True, "volume_driver": "vloopback:v2"}),  # 2 + 1.5, the reply has whole GB
])
@pytest.mark.asyncio
async def test_the_reply_has_the_disk_limit_the_pod_kept(recreate, requested, kept, reported, other):
    helper = Helper()
    helper.disk_limit = kept
    done = await recreate(helper, storage_limit_gb=requested, **other)

    assert isinstance(done.result, ContainerCreated)
    assert done.result.storage_limit_gb == reported
    sent = helper.requests["create"]["config"]["host_config"].get("storage_opt")
    assert sent == ({"size": kept} if kept else None)


@pytest.mark.parametrize("requested", [2, None])  # None: only the kept container has a limit
@pytest.mark.asyncio
async def test_a_kept_pod_has_its_image_volumes_inside_the_workspace_volume(recreate, requested):
    helper = Helper()
    done = await recreate(helper, storage_limit_gb=requested, image_volumes=("/data",))

    assert isinstance(done.result, ContainerCreated)
    (mount,) = helper.requests["create"]["config"]["host_config"]["mounts"]
    assert (mount["Target"], mount["Source"]) == ("/data", "volume_x")
    # no copy at the pod's own create: the image's files are in the directory already, or none of them
    assert mount["VolumeOptions"] == {"Subpath": docker_service.image_volume_subpath("/data"), "NoCopy": True}


@pytest.mark.parametrize("refusal", ["uncapped workspace", "docker without subpaths"])
@pytest.mark.asyncio
async def test_a_recreate_its_image_volumes_refuse_never_stops_the_pod(recreate, refusal):
    helper = Helper()
    done = await recreate(
        helper, image_volumes=("/data",), capped=refusal != "uncapped workspace",
        subpaths=refusal != "docker without subpaths",
    )

    assert isinstance(done.result, FailedContainerRequest)
    assert done.result.failure_step == "image_volumes"
    assert "prepare" in helper.events and "park" not in helper.events


@pytest.fixture
def recreate_with_a_volume_at_the_quote_socket(recreate, monkeypatch):
    async def go(*, ready, started, **options):
        monkeypatch.setattr(docker_service, "_wants_quote_socket", lambda payload, in_cvm: True)
        monkeypatch.setattr(docker_service, "quote_broker_ready", AsyncMock(return_value=ready))
        start = AsyncMock(return_value=started)
        monkeypatch.setattr(docker_service.DockerService, "_ensure_pod_quote_socket", start)
        helper = Helper()
        socket = docker_service.quote_socket_pod_mount().target
        return helper, start, await recreate(helper, image_volumes=(socket,), capped=False, **options)

    return go


@pytest.mark.asyncio
async def test_an_image_volume_the_quote_socket_covers_does_not_refuse_the_recreate(
    recreate_with_a_volume_at_the_quote_socket,
):
    helper, _, done = await recreate_with_a_volume_at_the_quote_socket(ready=True, started=True, subpaths=False)

    assert isinstance(done.result, ContainerCreated)
    assert "commit" in helper.events


@pytest.mark.asyncio
async def test_a_recreate_without_a_ready_quote_broker_is_refused_and_leaves_pod_and_broker_alone(
    recreate_with_a_volume_at_the_quote_socket,
):
    helper, start, done = await recreate_with_a_volume_at_the_quote_socket(ready=False, started=True)

    assert isinstance(done.result, FailedContainerRequest)
    assert done.result.msg == docker_service.IMAGE_VOLUME_WORKSPACE_UNCAPPED_SENTENCE
    assert "park" not in helper.events
    start.assert_not_awaited()  # it replaces a broker of another revision, which the running pod may use


@pytest.mark.asyncio
async def test_a_quote_broker_lost_after_the_park_refuses_the_recreate_and_the_pod_comes_back(
    recreate_with_a_volume_at_the_quote_socket,
):
    helper, _, done = await recreate_with_a_volume_at_the_quote_socket(ready=True, started=False)

    assert isinstance(done.result, FailedContainerRequest)
    assert done.result.msg == docker_service.IMAGE_VOLUME_WORKSPACE_UNCAPPED_SENTENCE
    assert done.result.failure_step == "image_volumes"
    assert "undo" in helper.events and "create" not in helper.events


@pytest.mark.asyncio
async def test_an_s3_volume_lost_after_the_park_leaves_no_image_volume_in_an_uncapped_workspace(recreate, monkeypatch):
    monkeypatch.setattr(docker_service.DockerService, "create_s3fs_volume", AsyncMock(return_value=(False, "no mount")))
    helper = Helper()
    s3 = ExternalVolumeInfo(name="s3-data", plugin="s3fs", iam_user_access_key="a", iam_user_secret_key="b")
    done = await recreate(helper, image_volumes=("/mnt",), capped=False, external_volume_info=s3)

    assert isinstance(done.result, FailedContainerRequest)
    assert done.result.msg == docker_service.IMAGE_VOLUME_WORKSPACE_UNCAPPED_SENTENCE
    assert done.result.failure_step == "image_volumes"
    assert "park" in helper.events and "undo" in helper.events and "create" not in helper.events


@pytest.mark.asyncio
async def test_a_kept_pod_keeps_its_image_name_on_the_label(recreate):
    helper = Helper()
    done = await recreate(helper, dockerfile_content=None)
    config = helper.requests["create"]["config"]
    assert (config["image"], config["Labels"][LIUM_IMAGE_LABEL]) == (IMAGE, done.requested_image)


@pytest.mark.asyncio
async def test_a_kept_limit_refuses_a_volume_docker_added_when_the_request_has_no_limit(recreate):
    helper = Helper()
    added = {"Type": "volume", "Destination": "/data", "Name": "f" * 64}
    done = await recreate(helper, storage_limit_gb=None, mounts=(added,))

    assert isinstance(done.result, FailedContainerRequest)
    assert "undo" in helper.events and "commit" not in helper.events
    assert "start" not in helper.events  # the replacement never ran


@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.asyncio
async def test_the_workspace_is_written_only_after_the_network_guard_passed(recreate, refused):
    refusal = docker_service.RentalEgressGuardRefused("rules not applied") if refused else None
    done = await recreate(Helper(), image_volumes=("/data",), guard_refusal=refusal)

    assert isinstance(done.result, FailedContainerRequest if refused else ContainerCreated)
    assert done.svc._seed_fresh_workspace.await_count == (0 if refused else 1)
    assert done.svc._make_image_volume_dirs.await_count == (0 if refused else 1)


@pytest.mark.parametrize("after_undo, code", [
    ("running", FailedContainerErrorCodes.UnknownError),
    ("down", FailedContainerErrorCodes.PodDownNotHostFault),  # not billed, and the node is not held for it
])
@pytest.mark.parametrize("step", SWAP[1:])
@pytest.mark.asyncio
async def test_a_failed_step_puts_the_pod_back_and_starts_it(recreate, step, after_undo, code):
    helper = Helper(answers={step: [{"reason": "in_use_by_sysbox"}]})
    done = await recreate(helper, after_undo)

    assert isinstance(done.result, FailedContainerRequest)
    assert done.result.error_code == code
    assert "container_layer_not_kept" in done.result.detail
    # the start only once the session, and the pod's start lock with it, is closed
    assert helper.events == ["open", *SWAP[: SWAP.index(step) + 1], "undo", "close", f"start {done.pod}"]
    assert done.svc.hold_node_until_probe_passes.called == (code != FailedContainerErrorCodes.PodDownNotHostFault)


@pytest.mark.asyncio
async def test_the_gpus_are_read_from_the_container_the_undo_left_as_the_pod(recreate):
    helper = Helper(answers={"start": [{"reason": "in_use_by_sysbox"}]})
    done = await recreate(helper)

    # the old container may be gone, and the replacement the pod under the same name
    assert [c.rsplit(" ", 1)[1] for c in done.commands if "DeviceRequests" in c] == [done.pod]


@pytest.mark.parametrize("start_error", [None, RuntimeError("no answer")])
@pytest.mark.asyncio
async def test_the_node_check_may_start_the_pod_until_it_runs_again(recreate, start_error):
    # the undo ended the node's journal: were the validator to stop before the start, only this record is left
    helper = Helper(answers={"start": [{"reason": "docker", "detail": "no such device"}]})
    done = await recreate(helper, start_error=start_error)

    assert helper.on_record_at_start
    assert done.restart_on_record == (start_error is not None)


@pytest.mark.asyncio
async def test_a_restart_that_cannot_be_recorded_parks_nothing(recreate):
    helper = Helper()

    async def no_redis(key, *args, **kwargs):
        if key.startswith("stopped_by_recovery:"):
            raise ConnectionError("redis")

    done = await recreate(helper, redis_set=no_redis)

    assert "container_layer_not_kept" in done.result.detail
    assert "park" not in helper.asked


@pytest.mark.parametrize("undo_fails", [False, True])
@pytest.mark.asyncio
async def test_a_host_fault_is_the_hosts_unless_the_files_are_not_back(recreate, undo_fails):
    refused = {"start": [{"reason": "docker", "detail": "nvidia-container-cli: device error: unknown device"}]}
    helper = Helper(answers={**refused, **({"undo": [{"reason": "in_use_by_sysbox"}]} if undo_fails else {})})
    done = await recreate(helper, "down")

    ours = done.result.error_code == FailedContainerErrorCodes.PodDownNotHostFault
    assert ours == undo_fails
    assert done.svc.hold_node_until_probe_passes.called != undo_fails


@pytest.mark.asyncio
async def test_a_refusal_before_the_park_leaves_the_running_pod_alone(recreate):
    helper = Helper(answers={"prepare": [{"reason": "image_gone", "retry": False}]})
    done = await recreate(helper)

    assert "container_layer_cannot_be_kept" in done.result.detail
    assert done.result.error_code == FailedContainerErrorCodes.UnknownError
    assert helper.events == ["open", "prepare", "close"]


@pytest.mark.asyncio
async def test_a_pod_an_earlier_recreate_left_parked_is_started_when_this_one_is_refused(recreate):
    helper = Helper(found_journal=True, answers={"prepare": [{"reason": "no_space"}]})
    done = await recreate(helper)

    assert helper.events == ["open", "prepare", "close", f"start {done.pod}"]


@pytest.mark.parametrize("found_journal, refused", [(True, "prepare"), (False, "prepare"), (False, "start")])
@pytest.mark.asyncio
async def test_a_pod_down_for_a_lost_gpu_is_the_hosts(recreate, monkeypatch, found_journal, refused):
    monkeypatch.setattr(docker_service._KeepLayerSwap, "_parked_gpus_missing_from_node", AsyncMock(return_value=True))
    helper = Helper(found_journal=found_journal, answers={refused: [{"reason": "no_space"}]})
    done = await recreate(helper, "down")

    assert f"start {done.pod}" not in helper.events
    assert done.result.error_code == FailedContainerErrorCodes.UnknownError
    assert done.svc.hold_node_until_probe_passes.called


@pytest.mark.parametrize("node_gpus", [["GPU-old"], ["GPU-other"], None])
@pytest.mark.asyncio
async def test_a_stopped_pod_refused_before_the_park_is_the_hosts_only_without_its_gpu(recreate, node_gpus):
    helper = Helper(answers={"prepare": [{"reason": "no_space"}]})
    done = await recreate(helper, "down", stopped_pod_gpus=(["GPU-old"], node_gpus))

    assert [c.rsplit(" ", 1)[1] for c in done.commands if "DeviceRequests" in c] == ["the-stopped-pod"]
    lost = node_gpus == ["GPU-other"]
    assert (done.result.error_code == FailedContainerErrorCodes.PodDownNotHostFault) != lost
    assert done.svc.hold_node_until_probe_passes.called == lost


def _the_stop_after_our_limit_fails_too():
    try:
        raise rental_docker_sdk.RentalDockerStartTimedOut("no answer within 1800 s")
    except rental_docker_sdk.RentalDockerStartTimedOut:
        raise rental_docker_sdk.RentalDockerOperationError("Docker SDK stop failed")


@pytest.mark.parametrize("start_error, ours", [
    (RuntimeError("docker start: no such device"), False),
    (docker_service.RentalEgressGuardRefused("refused"), True),
    (_the_stop_after_our_limit_fails_too, True),
])
@pytest.mark.asyncio
async def test_a_refused_pod_docker_cannot_start_again_is_the_hosts(recreate, start_error, ours):
    helper = Helper(answers={"exchange": [{"reason": "in_use_by_sysbox"}]})
    done = await recreate(helper, "down", start_error=start_error)

    assert f"start {done.pod}" in helper.events
    assert (done.result.error_code == FailedContainerErrorCodes.PodDownNotHostFault) == ours
    assert done.svc.hold_node_until_probe_passes.called != ours


@pytest.mark.parametrize("start_limit, after_undo", [(5, "running"), (0, "down")])
@pytest.mark.asyncio
async def test_a_refused_pods_start_gets_the_replacements_limit_and_its_end_is_not_the_hosts(
    recreate, monkeypatch, start_limit, after_undo
):
    monkeypatch.setattr(docker_service, "_RESTORE_BRING_UP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "LAYER_START_TIMEOUT_SECONDS", start_limit)
    helper = Helper(answers={"exchange": [{"reason": "in_use_by_sysbox"}]})
    done = await recreate(helper, after_undo, start_takes=0.3)

    assert helper.start_timeout == start_limit
    cut_off = start_limit == 0
    assert (done.result.error_code == FailedContainerErrorCodes.PodDownNotHostFault) == cut_off
    assert done.svc.hold_node_until_probe_passes.called != cut_off


def test_both_starts_have_the_same_limit():
    assert pod_layer_keep.LAYER_START_TIMEOUT_SECONDS == pod_layer_swap.FILES_TIMEOUT


@pytest.mark.asyncio
async def test_a_start_docker_has_not_ended_is_left_to_the_node_check(recreate):
    helper = Helper(answers={"start": [{"reason": "still_starting"}]})
    done = await recreate(helper)

    assert isinstance(done.result, FailedContainerRequest)
    assert helper.events == ["open", *SWAP, "close"]


@pytest.mark.asyncio
async def test_a_taken_port_is_tried_again_from_the_pod_as_it_was(recreate, monkeypatch):
    monkeypatch.setattr(DockerService, "_remap_colliding_port", AsyncMock(return_value=None))  # the same port again
    taken = "Bind for 0.0.0.0:20001 failed: port is already allocated"
    helper = Helper(answers={"start": [{"reason": "docker", "detail": taken}]})
    done = await recreate(helper)

    assert isinstance(done.result, ContainerCreated)
    assert helper.asked == [*SWAP, "undo", *SWAP, "commit"]


# with no journal left the first helper had finished: the commit if the replacement is there, a delete otherwise
@pytest.mark.parametrize(
    "recovered, on_node, created", [(NEW, NEW, True), (OLD, "", False), (None, NEW, True), (None, "", False)]
)
@pytest.mark.asyncio
async def test_a_lost_answer_to_the_commit_is_settled_by_the_next_helper(recreate, recovered, on_node, created):
    helper = Helper(answers={"commit": [None], "recover": [None, recovered]})
    done = await recreate(helper, on_node=on_node)

    assert isinstance(done.result, ContainerCreated) == created
    assert (f"start {done.pod}" in helper.events) != created


@pytest.mark.asyncio
async def test_with_no_container_left_the_pod_starts_from_its_image_and_the_renter_is_told(recreate, monkeypatch):
    helper = Helper(container=None)
    plain = AsyncMock(return_value="cid")
    monkeypatch.setattr(DockerService, "_run_rental_docker_create_with_port_retry", plain)
    done = await recreate(helper, dockerfile_content=None)

    assert isinstance(done.result, ContainerCreated)
    assert ContainerWarningCode.ContainerLayerGone in done.result.warnings
    assert helper.events == ["open", "prepare", "close"]
    spec = plain.await_args.kwargs["run_spec"]
    assert spec.keep_layer is None and spec.image == done.payload.docker_image


BOOT, NOW, HOUR = 1_700_000_000, int(time.time()), 3600
BEFORE_BOOT, HOURS_BEFORE, HOURS_AFTER, AFTER_BOOT = (
    datetime.fromtimestamp(BOOT + hours * HOUR, timezone.utc) for hours in (-24, -3, 3, 24)
)


@pytest.mark.parametrize(
    "path, read, rented_since, starts",
    [
        ("/root", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), BEFORE_BOOT, False),
        ("/workspace", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), BEFORE_BOOT, False),
        ("/workspace", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), BEFORE_BOOT.replace(tzinfo=None), False),
        # the host's clock is 7 h behind ours: the pod is older than the boot
        ("/root", _ssh_result(stdout=f"empty {BOOT - 7 * HOUR + 60} {BOOT - 7 * HOUR + 60} {BOOT - 7 * HOUR} {NOW - 7 * HOUR}\n"), HOURS_BEFORE, False),
        # the kept volume, with files, never used, or emptied by the renter
        ("/root", _ssh_result(stdout=f"empty {BOOT - 60} {BOOT - 60} {BOOT} {NOW}\n"), BEFORE_BOOT, True),
        ("/root", _ssh_result(stdout=""), BEFORE_BOOT, True),
        ("/workspace", _ssh_result(stdout=""), BEFORE_BOOT, True),
        ("/workspace", _ssh_result(stdout=f"empty {BOOT - 60} {BOOT - 60} {BOOT} {NOW}\n"), BEFORE_BOOT, True),
        ("/workspace", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), AFTER_BOOT, True),
        # 7 h ahead: the pod was rented after the boot, and its volume never used
        ("/root", _ssh_result(stdout=f"empty {BOOT + 7 * HOUR + 60} {BOOT + 7 * HOUR + 60} {BOOT + 7 * HOUR} {NOW + 7 * HOUR}\n"), HOURS_AFTER, True),
        # not certain: the pod starts as before
        ("/workspace", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), None, True),
        ("/root", _ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n"), None, True),
        ("/workspace", _ssh_result(stdout=f"empty 0 {BOOT + 60} {BOOT} {NOW}\n"), BEFORE_BOOT, True),
        # the host's clock went back after the volume was made
        ("/workspace", _ssh_result(stdout=f"empty {NOW} {NOW} {BOOT - 7 * HOUR} {NOW - 7 * HOUR}\n"), BEFORE_BOOT, True),
        # made while the host's clock was ahead, which was set right before the boot, and emptied later
        ("/workspace", _ssh_result(stdout=f"empty {BOOT + 90} {BOOT + 400} {BOOT} {NOW}\n"), BEFORE_BOOT, True),
        ("/root", _ssh_result(stdout=f"empty {BOOT + 90} {BOOT + 30} {BOOT} {NOW}\n"), BEFORE_BOOT, True),
        ("/workspace", _ssh_result(stdout="empty\n"), BEFORE_BOOT, True),
        ("/root", _ssh_result(exit_status=125, stderr="cannot pull"), BEFORE_BOOT, True),
    ],
)
@pytest.mark.asyncio
async def test_with_no_container_left_a_new_empty_volume_under_the_pods_name_is_refused(
    recreate, monkeypatch, path, read, rented_since, starts
):
    plain = AsyncMock(return_value="cid")
    monkeypatch.setattr(DockerService, "_run_rental_docker_create_with_port_retry", plain)
    done = await recreate(
        Helper(container=None),
        dockerfile_content=None,
        volume_read=read,
        rented_since=rented_since,
        custom_options=CustomOptions(volumes=[f"volume_x:{path}"]),
    )

    if starts:
        assert isinstance(done.result, ContainerCreated)
        assert ContainerWarningCode.ContainerLayerGone in done.result.warnings
    else:
        assert isinstance(done.result, FailedContainerRequest)
        assert done.result.failure_step == "workspace_volume_missing"
        plain.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_volumes_age_is_read_as_its_birth_time_with_a_stat_that_knows_it(recreate, monkeypatch):
    # QA of #2995: a file deleted after the reboot moved the change time, and the kept volume was refused as new
    monkeypatch.setattr(DockerService, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    done = await recreate(Helper(container=None), dockerfile_content=None)

    [read] = [command for command in done.commands if "ls -A /v" in command]
    assert "stat -c %W /v" in read and "daturaai/compute-subnet-executor:latest" in read


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [{}, {"container": None, "encrypted": True}])
async def test_a_kept_container_or_an_encrypted_volume_is_not_asked_whether_it_is_new(recreate, monkeypatch, asked):
    asked = dict(asked)
    if encrypted := asked.pop("encrypted", False):
        monkeypatch.setattr(DockerService, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
        monkeypatch.setattr(DockerService, "_volume_holds_gocryptfs", AsyncMock(return_value=False))
    done = await recreate(
        Helper(**asked), enable_volume_encryption=encrypted, volume_read=_ssh_result(stdout=f"empty {BOOT + 60} {BOOT + 60} {BOOT} {NOW}\n")
    )

    assert getattr(done.result, "failure_step", None) != "workspace_volume_missing"
    assert not [command for command in done.commands if "ls -A /v" in command]


@pytest.mark.asyncio
async def test_a_delete_during_the_park_undoes_nothing(recreate, monkeypatch):
    # the delete waits 30 s for the recreate, then removes both containers through the helper
    helper = Helper()

    async def parked(do, **arguments):
        raise _CreateCancelledByDelete("deleted")

    ask = pod_layer_keep.LayerSession.ask
    monkeypatch.setattr(
        pod_layer_keep.LayerSession, "ask", lambda self, do, **a: parked(do) if do == "park" else ask(self, do, **a)
    )
    await recreate(helper)

    assert helper.events == ["open", "prepare", "close"]


def _node(journal, helper_answer=None):
    async def run(command, **kwargs):
        if command == pod_layer_keep.journal_check_command("pod-1"):
            return _ssh_result(stdout="unfinished\n" if journal else "")
        return _ssh_result(stdout=json.dumps(helper_answer) + "\n")

    return Mock(run=AsyncMock(side_effect=run))


@pytest.mark.asyncio
async def test_what_a_recreate_left_is_finished_only_where_there_is_a_journal():
    clean, left = _node(journal=False), _node(journal=True, helper_answer={"ok": True, "pod": OLD})
    assert await finish_layer_swap(clean, "pod-1", timeout=5) is None
    assert clean.run.await_count == 1

    assert await finish_layer_swap(left, "pod-1", "delete", lock_wait=5, timeout=5) == OLD
    sent = shlex.split(left.run.await_args.args[0])
    assert sent[4:7] == ["pod-1", "5", "delete"]

    busy = _node(journal=True, helper_answer={"ok": False, "reason": "locked", "detail": "", "retry": True})
    with pytest.raises(LayerNotKept, match="locked"):
        await finish_layer_swap(busy, "pod-1", timeout=5)


def _check_context(redis, dry_run=False):
    services = SimpleNamespace(redis=redis, container_cleanup=ContainerCleanup(dry_run=dry_run))
    return SimpleNamespace(services=services, executor=SimpleNamespace(uuid="node"))


@pytest.mark.asyncio
async def test_a_dry_run_leaves_a_cut_off_recreate_as_it_is():
    from services.task.checks import stale_container_cleanup as check

    ssh = Mock(run=AsyncMock(return_value=_ssh_result(stdout=f"{pod_layer_keep.SWAP_JOURNALS_DIR}/pod-1.json\n")))
    redis = Mock()

    unfinished = await check._finish_layer_swaps(_check_context(redis, dry_run=True), ssh, AsyncMock())

    assert unfinished == {"pod-1"}  # the sweep reports neither of its containers
    assert ssh.run.await_count == 1 and redis.mock_calls == []


@pytest.mark.parametrize("answer", [ConnectionError("lost"), _ssh_result(exit_status=None)])
@pytest.mark.asyncio
async def test_unread_journals_are_not_the_same_as_none(answer):
    # the caller removes no container in that cycle
    from services.task.checks import stale_container_cleanup as check

    ssh = Mock(run=AsyncMock(side_effect=[answer]))

    assert await check._finish_layer_swaps(_check_context(Mock()), ssh, AsyncMock()) is None


@pytest.mark.asyncio
async def test_other_docker_calls_go_on_while_every_recreate_waits_for_its_helper():
    waiting = rental_docker_sdk._DOCKER_EXECUTOR_MAX_WORKERS
    released, started = threading.Event(), threading.Barrier(waiting + 1)

    def run(spec, adopt_existing):
        started.wait(10)
        released.wait(10)
        return NEW

    client = Mock(_run_container_sync=run)
    runs = [
        asyncio.create_task(
            RentalDockerSdkClient._run_container_once(client, SimpleNamespace(keep_layer=Mock()), adopt_existing=False)
        )
        for _ in range(waiting)
    ]
    try:
        await asyncio.to_thread(started.wait, 10)  # all of them wait now
        async with asyncio.timeout(5):
            assert await rental_docker_sdk._in_docker_thread(lambda: "answered") == "answered"
    finally:
        released.set()
    assert await asyncio.gather(*runs) == [NEW] * waiting


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize(
    "over, inflight, first", [(False, False, "recover"), (True, False, "delete"), (False, True, None)]
)
@pytest.mark.asyncio
async def test_the_node_check_finishes_a_recreate_that_was_cut_off(monkeypatch, over, inflight, first, own):
    from services.task.checks import stale_container_cleanup as check

    finish = AsyncMock()
    monkeypatch.setattr(check, "finish_layer_swap", finish)
    redis = Mock(
        backend_create_inflight=AsyncMock(return_value=inflight),
        set=AsyncMock(),
        get=AsyncMock(side_effect=lambda key: b"1" if own and key == "kept_layer_swap:node:pod-1" else None),
        delete=AsyncMock(),
    )
    ctx = _check_context(redis)
    ssh = Mock(run=AsyncMock(return_value=_ssh_result(stdout="/proc/1/root/var/lib/lium-pod-layer-swap/pod-1.json\n")))

    unfinished = await check._finish_layer_swaps(ctx, ssh, AsyncMock(return_value=over))

    assert unfinished == ({"pod-1"} if inflight else set())
    assert [call.args[2] for call in finish.await_args_list] == ([first] if first else [])
    # the mark lets the rented-pod check start the pod it finds stopped; never on the word of a file on the node alone
    assert redis.set.called == (first == "recover" and own)
    assert redis.delete.called == bool(first)


@pytest.mark.parametrize("before, after", [(None, "renaming"), ("stopped", "stopped")])
@pytest.mark.asyncio
async def test_the_node_check_keeps_the_mark_of_a_pod_the_validator_had_stopped(monkeypatch, before, after):
    # that mark is what keeps the host from being blamed for the stop
    from services.task.checks import stale_container_cleanup as check

    monkeypatch.setattr(check, "finish_layer_swap", AsyncMock())
    redis = FakeRedis()
    redis.backend_create_inflight = AsyncMock(return_value=False)
    redis.store["kept_layer_swap:node:pod-1"] = "1"
    if before:
        redis.store["stopped_by_recovery:pod-1"] = before
    ctx = _check_context(redis)
    ssh = Mock(run=AsyncMock(return_value=_ssh_result(stdout="/proc/1/root/var/lib/lium-pod-layer-swap/pod-1.json\n")))

    await check._finish_layer_swaps(ctx, ssh, AsyncMock(return_value=False))

    assert redis.store == {"stopped_by_recovery:pod-1": after}


@pytest.mark.parametrize("left", [True, False])
def test_the_start_lock_says_when_a_recreate_was_cut_off_and_is_not_kept_then(tmp_path, left):
    hold = docker_service._pod_start_fence_hold_command("pod-1")
    hold = hold.replace("/proc/1/root/run/lock/", f"{tmp_path}/")
    hold = hold.replace(pod_layer_keep.SWAP_JOURNALS_DIR, str(tmp_path))
    if left:
        (tmp_path / "pod-1.json").write_text("{}")
    with subprocess.Popen(["sh", "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as holder:
        assert holder.stdout.readline().strip() == ("unfinished" if left else "held")
        if left:
            assert holder.wait(timeout=5) == 0  # and the lock with it


@pytest.mark.asyncio
async def test_a_start_finishes_what_a_cut_off_recreate_left_and_takes_the_lock_again(monkeypatch):
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock())
    steps, answers = [], iter(["unfinished\n", "held\n"])

    async def create_process(command):
        steps.append("lock")
        return Mock(stdout=Mock(readline=AsyncMock(return_value=next(answers))), wait_closed=AsyncMock())

    async def finish(ssh, pod_id, **kwargs):
        steps.append(f"finish {pod_id}")

    monkeypatch.setattr(docker_service, "finish_layer_swap", finish)
    connect = lambda: contextlib.nullcontext(Mock(create_process=create_process))  # noqa: E731

    async with svc._hold_pod_start_host_lock(Mock(uuid="node"), "key", "pod-1", connect):
        assert steps == ["lock", "finish pod-1", "lock"]


@pytest.mark.asyncio
async def test_an_edit_finishes_what_a_cut_off_recreate_left_before_it_parks(monkeypatch):
    finish, listings = AsyncMock(), iter(["unfinished\npod_pod-1 old\n", ""])
    monkeypatch.setattr(docker_service, "finish_layer_swap", finish)
    swap = docker_service._EditSwap(Mock(), "pod_pod-1", {})
    swap._run = AsyncMock(side_effect=lambda command, **_: _ssh_result(stdout=next(listings)))

    assert await swap.park() is None  # the second listing decides: no container left
    assert finish.await_args.args[1] == "pod-1"


@pytest.mark.parametrize("suffix", ["", "__prev", "__stopped"])
@pytest.mark.parametrize("unfinished", [False, True])
@pytest.mark.asyncio
async def test_a_sweep_removes_the_container_it_saw_and_none_of_an_unfinished_recreate(unfinished, suffix):
    # the name can have gone to the replacement, with the pod's files, since the sweep listed it
    pod_id, seen_id = str(uuid4()), "a" * 12
    listing = json.dumps([f"pod_{pod_id}{suffix}", pod_id, "2026-01-01 00:00:00 +0000 UTC", seen_id])
    ssh = Mock(run=AsyncMock(side_effect=lambda command, **_: _ssh_result(stdout=f"{int(time.time())}\n{listing}")))

    await ContainerCleanup().cleanup(
        ssh,
        _real_rented_data("node", ["pod_another"]),
        "node",
        lium_workload_ended=AsyncMock(return_value=True),
        unfinished_swaps=frozenset({pod_id} if unfinished else ()),
    )

    removals = [c.args[0] for c in ssh.run.await_args_list if "docker rm -fv" in c.args[0]]
    assert removals == ([] if unfinished else [f"/usr/bin/docker rm -fv {seen_id}"])
