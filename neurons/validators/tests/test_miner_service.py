"""DAH-2272: ContainerService._handle_container create-request path.

No existing test drove ContainerService._handle_container before this; the harness
below mocks every boundary it crosses (bittensor wallet, REST submit, redis
renting_in_progress, ssh decrypt) so the create branch actually executes.

DAH-2272 removed the pre-flag port-check force-remove that used to live here —
probe removal now happens entirely inside create_container, AFTER the
pending-pod flag is set, so a probe the rental kills is covered by
PortConnectivityCheck's renting_in_progress tolerate. This test therefore pins
that a ContainerCreateRequest is delegated to create_container and that
miner_service no longer makes an early wait_for_port_check_containers call.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import aiohttp
import pytest

from datura.requests.miner_requests import AcceptSSHKeyRequest, ExecutorSSHInfo
from payload_models.payloads import (
    storage_repository_spec,
    ContainerCreateRequest,
    CustomOptions,
    PayloadPortMapping,
)
from services.container_service import ContainerService
import services.container_service as container_service_module
import services.miner_service as miner_service_module
from services.miner_service import MinerService
from services.node_host import NodeHostError


def _make_executor_info(executor_id: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=executor_id,
        address="127.0.0.1",
        port=8001,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
        port_range="9100-9130",
    )


def _make_create_payload(executor_id: str) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="5TestMiner",
        executor_id=executor_id,
        miner_address="10.0.0.1",
        miner_port=8000,
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=2,
        memory_gb=8,
        custom_options=CustomOptions(volumes=[], environment={}, startup_commands=None, shm_size="1g"),
        volume_limit_gb=100,
        storage_limit_gb=50,
        available_ports=[PayloadPortMapping(internal_port=22, external_port=30022)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
    )


@pytest.fixture
def container_service(mocker):
    ssh_service = mocker.Mock()
    ssh_service.generate_ssh_key.return_value = (b"---PRIV---", b"ssh-ed25519 pub")
    ssh_service.decrypt_payload.return_value = "---DECRYPTED-PRIV---"

    redis_service = mocker.AsyncMock()
    redis_service.renting_in_progress = AsyncMock(return_value=False)
    redis_service.remove_rented_machine = AsyncMock()
    # the per-executor create lock held around create_container (DAH-3436): an async context manager
    redis_service.executor_create_exclusion = MagicMock()

    svc = ContainerService(
        ssh_service=ssh_service,
        backend_client=mocker.Mock(),
        redis_service=redis_service,
        attestation_service=mocker.Mock(),
    )
    return svc


def _wire_common_mocks(mocker, container_service, executor_id: str):
    """Patch every boundary between ContainerService._handle_container's entry and
    the create_container call, so the create branch is reached deterministically."""
    my_key = Mock(ss58_address="validator-hotkey")
    my_key.sign.return_value = b"\x01\x02\x03"
    my_key.get_hotkey = Mock(return_value=my_key)

    # `settings` is a pydantic Settings *instance* — patch the method on the
    # class (get_bittensor_wallet is a plain method, not a pydantic field).
    mocker.patch(
        "core.config.Settings.get_bittensor_wallet",
        return_value=Mock(get_hotkey=Mock(return_value=my_key)),
    )

    accept_msg = AcceptSSHKeyRequest(executors=[_make_executor_info(executor_id)])
    mocker.patch.object(
        container_service.rest,
        "request",
        AsyncMock(return_value=(200, {"message_type": "AcceptSSHKeyRequest"})),
    )
    mocker.patch("services.container_service.parse_miner_response", return_value=accept_msg)
    mocker.patch("services.container_service.asyncssh.import_private_key", return_value=Mock())

    return my_key


# ---------------------------------------------------------------------------
# DAH-3338: an executor the miner KNOWS but could not reach is ExecutorUnreachable;
# InvalidExecutorId is kept for an id the miner does not list at all, worded "the miner no longer
# lists this executor" (DAH-4481); a miner without known_executor_ids keeps DAH-3508's wording.
# ---------------------------------------------------------------------------

from payload_models.payloads import FailedContainerErrorCodes, FailedContainerRequest


def _storage_payload(kind, engine="restic", **extra):
    from payload_models.payloads import BackupContainerRequest, ExternalVolumeInfo, RestoreContainerRequest

    common = dict(
        miner_hotkey="miner", executor_id="executor", pod_id="pod", auth_token="token", backup_engine=engine,
        backup_volume_info=ExternalVolumeInfo(name="b", plugin="s3", iam_user_access_key="a", iam_user_secret_key="s"),
    )
    if kind == "backup":
        return BackupContainerRequest(
            **common, source_volume="v", backup_path="/root", source_volume_path="/root", backup_target_path="",
            backup_log_id=str(uuid4()), **extra,
        )
    return RestoreContainerRequest(
        **common, target_volume="v", backup_source_path="b", target_volume_path="/root", restore_path="/root",
        restore_log_id=str(uuid4()), **extra,
    )


@pytest.mark.parametrize(
    "kind,engine,extra,reported",
    [
        ("backup", "restic", {}, True),
        ("backup", "tar_aws_cli", {}, False),
        ("restore", "restic", {}, True),
        # a reconnect re-dispatch may find the executor down while the first runner still works; never fail it
        ("restore", "restic", {"recovery": True}, False),
    ],
)
@pytest.mark.asyncio
async def test_storage_op_that_fails_before_its_runner_starts_is_reported_at_once(
    mocker, container_service, kind, engine, extra, reported
):
    """An unreachable executor used to leave the operation IN_PROGRESS until the 20-min heartbeat sweep."""
    payload = _storage_payload(kind, engine, **extra)
    failed = FailedContainerRequest(
        miner_hotkey="miner", executor_id="executor", pod_id="pod", msg="Error: Executor unreachable",
        error_code=FailedContainerErrorCodes.ExecutorUnreachable,
    )
    mocker.patch.object(container_service, "_route_container", AsyncMock(return_value=failed))
    report = mocker.patch("services.storage_dispatch.report_launch_failure", AsyncMock())

    assert await container_service.handle_container(payload) is failed

    if not reported:
        report.assert_not_awaited()
        return
    operation_id, spec, error = report.await_args.args
    assert str(operation_id) == (payload.backup_log_id if kind == "backup" else payload.restore_log_id)
    assert spec["reporter"]["auth_token"] == "token" and spec["reporter"]["resource"] == kind
    assert str(error) == "Error: Executor unreachable"


@pytest.mark.asyncio
async def test_an_old_executor_image_reports_its_specific_reason(mocker, container_service):
    payload = _storage_payload("backup", exclude_patterns=["*.cache"])
    ssh = MagicMock()
    ssh.__aenter__ = AsyncMock(return_value=Mock())
    ssh.__aexit__ = AsyncMock(return_value=False)
    mocker.patch("services.node_host.asyncssh.connect", return_value=ssh)
    mocker.patch("services.node_host.public_host_sock", AsyncMock(return_value={}))
    mocker.patch("services.storage_dispatch.supports_workspace_field", AsyncMock(return_value=False))
    start = mocker.patch("services.storage_dispatch.start_storage_operation", AsyncMock())
    report = mocker.patch("services.storage_dispatch.report_launch_failure", AsyncMock())
    executor = Mock(address="h", ssh_port=22, ssh_username="root", python_path="python3")

    with pytest.raises(RuntimeError, match="exclude_patterns"):
        await container_service.storage.handle_backup_container_req(
            executor, payload, Mock(), Mock(_prepare_known_hosts_policy=AsyncMock(return_value=None))
        )

    start.assert_not_awaited()
    assert "update the executor image" in str(report.await_args.args[2])

def _refused():
    return aiohttp.ClientConnectorError(Mock(host="10.0.0.1", port=8000, ssl=None), OSError(111, "Connect call failed"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, retried",
    [
        (container_service_module.NonPublicAddressError("miner.example.net resolves to a non-public address"), False),
        (NodeHostError("miner.example.net does not resolve"), True),
    ],
    ids=["non-public-address", "lookup-failed"],
)
async def test_a_create_fails_at_once_on_a_non_public_miner_address_but_retries_a_failed_lookup(
    mocker, container_service, error, retried
):
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    dns_error = aiohttp.ClientConnectorDNSError(Mock(host="miner.example.net", port=8000, ssl=None), error)
    container_service.rest.request.side_effect = [dns_error, (200, {"message_type": "AcceptSSHKeyRequest"})]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    assert container_service.rest.request.await_count == (2 if retried else 1)
    assert create_mock.await_count == (1 if retried else 0)


@pytest.mark.asyncio
async def test_a_create_waits_out_a_miner_that_refuses_connections_while_it_restarts(mocker, container_service):
    # a miner redeploy refuses connections for about a minute; a create used to fail on the first refusal
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    accepted = (200, {"message_type": "AcceptSSHKeyRequest"})
    container_service.rest.request.side_effect = [_refused(), _refused(), accepted]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    stamps = iter(range(100))
    mocker.patch.object(container_service.rest, "auth_headers", side_effect=lambda *_: {"X-Timestamp": next(stamps)})
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    create_mock.assert_awaited_once()
    # the miner rejects a signed timestamp older than 10 s, so every attempt must be signed anew
    sent = [c.kwargs["headers"]["X-Timestamp"] for c in container_service.rest.request.await_args_list[:3]]
    assert sent == [0, 1, 2]


@pytest.mark.asyncio
async def test_a_timed_out_key_submit_fails_the_create_instead_of_skipping_the_miners_rental_hook(
    mocker, container_service
):
    # review: a timeout may or may not have run the miner's rental hook (it stops other workloads), so neither a
    # resubmit with the hook nor one without it is safe
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    accepted = (200, {"message_type": "AcceptSSHKeyRequest"})
    container_service.rest.request.side_effect = [asyncio.TimeoutError(), accepted]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    create_mock.assert_not_awaited()
    assert container_service.rest.request.await_count == 1


@pytest.mark.asyncio
async def test_a_resubmit_after_a_refused_submit_still_runs_the_miners_rental_hook(mocker, container_service):
    # a refused submit never reached the miner, so the hook has not run yet
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    accepted = (200, {"message_type": "AcceptSSHKeyRequest"})
    container_service.rest.request.side_effect = [_refused(), accepted]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    calls = container_service.rest.request.await_args_list
    assert [c.kwargs["json_data"]["is_rental_request"] for c in calls] == [True, True]


@pytest.mark.asyncio
async def test_a_create_waits_out_a_connect_nobody_answers_while_the_miner_redeploys(mocker, container_service):
    # 5 Nov 08:09Z: the stopped central miner's address answered no SYN for about 80 s; those creates timed out
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    accepted = (200, {"message_type": "AcceptSSHKeyRequest"})
    container_service.rest.request.side_effect = [aiohttp.ConnectionTimeoutError(), accepted]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    create_mock.assert_awaited_once()
    calls = container_service.rest.request.await_args_list
    # it never reached the miner, so the resubmit still runs the rental hook
    assert [c.kwargs["json_data"]["is_rental_request"] for c in calls] == [True, True]


@pytest.mark.asyncio
async def test_a_create_that_keeps_timing_out_names_the_exception_type(mocker, container_service):
    # str(asyncio.TimeoutError()) is empty, so the logged error used to be blank
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    container_service.rest.request.side_effect = asyncio.TimeoutError()
    mocker.patch("services.container_service.MINER_RESTART_WAIT_S", 0)

    result = await container_service._handle_container(_make_create_payload(executor_id))

    assert result.msg == "Resulted in an exception: TimeoutError"
    assert "TimeoutError" in result.detail


def _delete_payload(executor_id: str):
    from payload_models.payloads import ContainerDeleteRequest

    return ContainerDeleteRequest(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="miner.example.net", miner_port=8000,
        pod_id=str(uuid4()), container_name="pod_x",
    )


def _html_502():
    request = Mock(real_url="http://miner.example.net:8000/api/validator/ssh-pubkey-submit")
    return aiohttp.ContentTypeError(request, (), status=502, message="unexpected mimetype: text/html")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [asyncio.TimeoutError(), _html_502()], ids=["miner-timeout", "miner-html-502"])
async def test_a_delete_whose_miner_request_fails_answers_that_the_miner_did_not_take_it(mocker, container_service, error):
    # DAH-7816: it never reached the node, so the backend must not read it as the node's answer
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    container_service.rest.request.side_effect = error
    mocker.patch("services.container_service.MINER_RESTART_WAIT_S", 0)

    result = await container_service._handle_container(_delete_payload(executor_id))

    assert result.error_code == FailedContainerErrorCodes.FailedMsgFromMiner
    assert type(error).__name__ in result.detail


@pytest.mark.asyncio
async def test_a_delete_that_fails_on_the_node_after_the_miner_took_it_stays_an_exception(mocker, container_service):
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    mocker.patch("services.container_service.DockerService.delete_container", AsyncMock(side_effect=asyncio.TimeoutError()))

    result = await container_service._handle_container(_delete_payload(executor_id))

    assert result.error_code == FailedContainerErrorCodes.ExceptionError


@pytest.mark.asyncio
async def test_a_create_re_signs_when_the_restarted_miner_says_the_signature_is_too_old(mocker, container_service):
    # 27 Oct pod 7a6ae1fc: the submit reached the redeployed miner 17 s after signing and got 401
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    too_old = (401, {"detail": "Authentication message too old. Timestamp is outside the allowed 10-second window"})
    container_service.rest.request.side_effect = [too_old, (200, {"message_type": "AcceptSSHKeyRequest"})]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    stamps = iter(range(100))
    mocker.patch.object(container_service.rest, "auth_headers", side_effect=lambda *_: {"X-Timestamp": next(stamps)})
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock(return_value=Mock()))

    await container_service._handle_container(_make_create_payload(executor_id))

    create_mock.assert_awaited_once()
    sent = [c.kwargs["headers"]["X-Timestamp"] for c in container_service.rest.request.await_args_list[:2]]
    assert sent == [0, 1]


@pytest.mark.asyncio
async def test_a_backup_re_signs_when_the_busy_miner_says_the_signature_is_too_old(mocker, container_service):
    # 10-11 Nov: hourly backups failed "Failed to submit SSH key: ... Authentication message too old" at the top of
    # the hour on nodes whose other runs pass; only a create used to re-sign
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    too_old = (401, {"detail": "Authentication message too old. Timestamp is outside the allowed 10-second window"})
    container_service.rest.request.side_effect = [too_old, (200, {"message_type": "AcceptSSHKeyRequest"}), (200, {})]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    stamps = iter(range(100))
    mocker.patch.object(container_service.rest, "auth_headers", side_effect=lambda *_: {"X-Timestamp": next(stamps)})
    backup = mocker.patch.object(container_service.storage, "handle_backup_container_req", AsyncMock(return_value=Mock()))
    payload = _storage_payload("backup").model_copy(update={"executor_id": executor_id})

    await container_service._handle_container(payload)

    backup.assert_awaited_once()
    sent = [c.kwargs["headers"]["X-Timestamp"] for c in container_service.rest.request.await_args_list]
    assert sent[:2] == [0, 1]  # the third call removes the key afterwards


@pytest.mark.asyncio
async def test_a_backup_waits_out_a_connect_nobody_answers_while_the_miner_redeploys(mocker, container_service):
    # 11 Nov 13:04Z: the central miner's Recreate rollout left its address silent ~70 s; 56 hourly backups failed
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    accepted = (200, {"message_type": "AcceptSSHKeyRequest"})
    container_service.rest.request.side_effect = [aiohttp.ConnectionTimeoutError(), _refused(), accepted, (200, {})]
    mocker.patch("services.container_service.asyncio.sleep", AsyncMock())
    backup = mocker.patch.object(container_service.storage, "handle_backup_container_req", AsyncMock(return_value=Mock()))
    payload = _storage_payload("backup").model_copy(update={"executor_id": executor_id})

    await container_service._handle_container(payload)

    backup.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_create_gives_up_once_the_miner_stays_unreachable_past_the_wait(mocker, container_service):
    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    container_service.rest.request.side_effect = _refused()
    mocker.patch("services.container_service.MINER_RESTART_WAIT_S", 0)
    create_mock = mocker.patch("services.container_service.DockerService.create_container", AsyncMock())

    result = await container_service._handle_container(_make_create_payload(executor_id))

    create_mock.assert_not_awaited()
    assert result.msg.startswith("Resulted in an exception: ")


@pytest.fixture
def miner_service(mocker):
    return MinerService(
        ssh_service=mocker.Mock(), task_service=mocker.Mock(),
        redis_service=mocker.AsyncMock(), attestation_service=mocker.Mock(),
    )


def _passed_result(executor_id: str, gpu_uuid: str):
    from services.task.models import JobResult

    return JobResult(
        spec={"gpu": {"count": 1, "details": [{"uuid": gpu_uuid}]}},
        executor_info=_make_executor_info(executor_id),
        score=1.0,
        job_score=1.0,
        job_batch_id="2026-10-27 01:06:00",
        log_status="info",
        log_text="Validation task completed",
        gpu_model="NVIDIA H200",
        gpu_count=1,
    )


@pytest.mark.asyncio
async def test_a_node_back_under_a_new_gpu_uuid_is_published_before_the_cycle_ends(mocker, miner_service):
    """27 Oct: the backend rented a GPU UUID the node no longer had until the cycle's publish."""
    mocker.patch("services.miner_service.settings.DRY_RUN", False)
    changed, unchanged, new = str(uuid4()), str(uuid4()), str(uuid4())
    await miner_service.spec_publisher.publish_machine_specs(
        [_passed_result(changed, "GPU-old"), _passed_result(unchanged, "GPU-same")], "hk", "ck"
    )
    miner_service.redis_service.publish.reset_mock()
    job = {
        "miner_hotkey": "hk",
        "miner_coldkey": "ck",
        "results": [
            _passed_result(changed, "GPU-new"),
            _passed_result(unchanged, "GPU-same"),
            _passed_result(new, "GPU-other"),  # never published: the cycle lists it
        ],
    }
    mocker.patch.object(miner_service, "_route_job_to_miner", AsyncMock(return_value=job))

    assert await miner_service.request_job_to_miner(Mock(miner_hotkey="hk"), None, None, {}) is job

    published = [call.args[1] for call in miner_service.redis_service.publish.await_args_list]
    assert [(spec["executor_uuid"], spec["batch_total"]) for spec in published] == [(changed, None)]
    assert published[0]["specs"]["gpu"]["details"] == [{"uuid": "GPU-new"}]
    assert miner_service.spec_publisher.published_gpu_uuids[changed] == {"gpu-new"}  # one spelling per card (_gpu_uuids)


@pytest.mark.asyncio
async def test_a_failed_report_under_the_new_gpu_uuid_does_not_hide_the_recovery(mocker, miner_service):
    """A failed report of the new UUID does not move the cache, so the pass after it still publishes at once."""
    mocker.patch("services.miner_service.settings.DRY_RUN", False)
    node = str(uuid4())
    await miner_service.spec_publisher.publish_machine_specs([_passed_result(node, "GPU-old")], "hk", "ck")
    failed = _passed_result(node, "GPU-new").model_copy(update={"score": 0.0, "job_score": 0.0})
    await miner_service.spec_publisher.publish_machine_specs([failed], "hk", "ck")
    assert miner_service.spec_publisher.published_gpu_uuids[node] == {"gpu-old"}

    miner_service.redis_service.publish.reset_mock()
    await miner_service.publish_gpu_set_changes(
        {"miner_hotkey": "hk", "miner_coldkey": "ck", "results": [_passed_result(node, "GPU-new")]}
    )
    published = [call.args[1] for call in miner_service.redis_service.publish.await_args_list]
    assert [spec["executor_uuid"] for spec in published] == [node]



@pytest.mark.asyncio
async def test_a_refused_gpu_set_publishes_no_specs_and_the_result_keeps_the_scrape(mocker, miner_service):
    mocker.patch("services.miner_service.settings.DRY_RUN", False)
    node = str(uuid4())
    await miner_service.spec_publisher.publish_machine_specs([_passed_result(node, "GPU-old")], "hk", "ck")
    miner_service.redis_service.publish.reset_mock()
    result = _passed_result(node, "GPU-new").model_copy(
        update={
            "spec": {"gpu": {"count": 2, "details": [{"uuid": "GPU-old"}, {"uuid": "GPU-new"}]}},
            "specs_withheld": True,
        }
    )
    await miner_service.spec_publisher.publish_machine_specs([result], "hk", "ck")
    [spec] = [call.args[1] for call in miner_service.redis_service.publish.await_args_list]
    # no zero-card spec: None keeps the stored node and its rentals on the backend
    assert spec["specs"] is None
    assert miner_service.spec_publisher.published_gpu_uuids[node] == {"gpu-old"}
    assert result.spec["gpu"]["count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("passed", [None, [], ["executor.validate.rental_probe"]])
async def test_the_published_spec_names_the_idle_only_checks_that_passed(mocker, miner_service, passed):
    """DAH-6784: compute_client reads the key off this payload into ExecutorSpecRequest.idle_checks_passed."""
    mocker.patch("services.miner_service.settings.DRY_RUN", False)
    result = _passed_result(str(uuid4()), "GPU-1").model_copy(update={"idle_checks_passed": passed})
    await miner_service.spec_publisher.publish_machine_specs([result], "hk", "ck")
    [spec] = [call.args[1] for call in miner_service.redis_service.publish.await_args_list]
    assert spec["idle_checks_passed"] == passed

# DAH-5510: the backend stops a moved pod's old container on the node it left


@pytest.mark.asyncio
async def test_a_stop_request_runs_the_docker_stop_and_returns_its_reply(mocker, container_service):
    from payload_models.payloads import ContainerStopRequest

    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    stopped = Mock()
    stop_mock = mocker.patch("services.container_service.DockerService.stop_container", AsyncMock(return_value=stopped))
    payload = ContainerStopRequest(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="10.0.0.1", miner_port=8000,
        pod_id=str(uuid4()), container_name="pod_old",
    )

    assert await container_service._handle_container(payload) is stopped
    assert stop_mock.await_args.args[0] is payload


def test_a_failed_stop_request_is_reported_as_a_stop_failure(container_service):
    from payload_models.payloads import ContainerStopRequest, FailedContainerErrorTypes

    payload = ContainerStopRequest(miner_hotkey="m", executor_id="e", pod_id="p", container_name="pod_p")

    result = container_service.container_error_reply(payload, "Error", FailedContainerErrorCodes.UnknownError)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerStopFailed


@pytest.mark.asyncio
async def test_a_container_start_request_reaches_start_container(mocker, container_service):
    from payload_models.payloads import ContainerStartRequest

    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    start_mock = mocker.patch("services.container_service.DockerService.start_container", AsyncMock(return_value=Mock()))
    payload = ContainerStartRequest(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="192.0.2.1", miner_port=8000,
        pod_id=str(uuid4()), container_name="pod_x", local_volume_path="/root",
    )

    await container_service._handle_container(payload)

    start_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_interrupted_reset_check_only_reads_the_host_and_never_resets(mocker, container_service):
    from services.container_service import InterruptedResetCheck

    executor_id = str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    checked = Mock()
    check = mocker.patch("services.container_service.DockerService.check_interrupted_reset", AsyncMock(return_value=checked))
    reset = mocker.patch("services.container_service.DockerService.reset_pod_gpus", AsyncMock())
    payload = InterruptedResetCheck(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="192.0.2.1", miner_port=8000,
        pod_id=str(uuid4()), container_name="pod_x", gpu_uuids=["GPU-1"], request_id="r1",
    )

    assert await container_service._handle_container(payload) is checked
    reset.assert_not_awaited()
    assert check.await_args.args[0] is payload


@pytest.mark.parametrize(
    "mark_kind, is_check, answered",
    [
        ("gpu_reset", True, True),  # the interrupted run's own mark, left by a frozen leader or a pod that died
        (None, True, False),  # a create of the pod
        ("gpu_clocks", True, False),
        ("gpu_reset", False, False),  # a reset is still declined beside another reset
    ],
)
@pytest.mark.asyncio
async def test_an_interrupted_reset_check_gets_past_only_the_runs_own_gpu_reset_mark(
    mocker, container_service, mark_kind, is_check, answered
):
    import time

    from payload_models.payloads import ResetPodGpuRequest
    from services.container_service import InterruptedResetCheck
    from services.redis_service import RedisService

    executor_id, pod_id = str(uuid4()), str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    mark = {"time": int(time.time()), "pod_id": pod_id, **({"kind": mark_kind} if mark_kind else {})}
    redis_service = container_service.redis_service
    redis_service.get_pending_pods = AsyncMock(return_value=[mark])
    redis_service.renting_in_progress = lambda *a, **k: RedisService.renting_in_progress(redis_service, *a, **k)
    check = mocker.patch("services.container_service.DockerService.check_interrupted_reset", AsyncMock(return_value=Mock()))
    reset = mocker.patch("services.container_service.DockerService.reset_pod_gpus", AsyncMock(return_value=Mock()))
    payload = (InterruptedResetCheck if is_check else ResetPodGpuRequest)(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="192.0.2.1", miner_port=8000,
        pod_id=pod_id, container_name="pod_x", gpu_uuids=["GPU-1"], request_id="r1",
    )

    await container_service._handle_container(payload)

    assert (check if is_check else reset).await_count == (1 if answered else 0)


def _start_leaving_a_stop_retry(mocker, container_service, retry_done: asyncio.Event):
    """A start request whose start failed and left a background stop retry, which reconnects with the request's key."""
    import services.docker_service as docker_service_module
    from payload_models.payloads import ContainerStartRequest

    executor_id, pod_id = str(uuid4()), str(uuid4())
    _wire_common_mocks(mocker, container_service, executor_id)
    mocker.patch.dict(docker_service_module._HALF_STARTED_STOP_LATER, clear=True)

    async def start_failing(*args, **kwargs):
        retry = asyncio.create_task(retry_done.wait())
        docker_service_module._HALF_STARTED_STOP_LATER[f"{executor_id}:{pod_id}:cid"] = retry
        return Mock()

    mocker.patch("services.container_service.DockerService.start_container", AsyncMock(side_effect=start_failing))
    remove = mocker.patch.object(container_service.rest, "remove_ssh_key", AsyncMock(return_value=True))
    payload = ContainerStartRequest(
        miner_hotkey="5TestMiner", executor_id=executor_id, miner_address="192.0.2.1", miner_port=8000,
        pod_id=pod_id, container_name="pod_x", local_volume_path="/root",
    )
    return payload, remove


@pytest.mark.asyncio
async def test_the_request_key_stays_until_the_pods_background_stop_retry_is_done(mocker, container_service):
    # gateway review: the retry reconnects with this key; removed with the reply, every retry would be refused
    retry_done = asyncio.Event()
    payload, remove = _start_leaving_a_stop_retry(mocker, container_service, retry_done)

    await container_service._handle_container(payload)
    await asyncio.sleep(0.01)
    remove.assert_not_awaited()

    retry_done.set()
    await asyncio.gather(*container_service_module._KEY_REMOVALS_AFTER_STOP_RETRY)
    remove.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_cancelled_wait_for_the_stop_retry_still_removes_the_request_key(mocker, container_service):
    payload, remove = _start_leaving_a_stop_retry(mocker, container_service, asyncio.Event())

    await container_service._handle_container(payload)
    (removal,) = container_service_module._KEY_REMOVALS_AFTER_STOP_RETRY
    await asyncio.sleep(0.01)  # waiting on the retry
    removal.cancel()
    with pytest.raises(asyncio.CancelledError):
        await removal

    remove.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_pod_logs_failure_message_carries_no_miner_address(mocker, container_service):
    from payload_models.payloads import FailedGetPodLogs, GetPodLogsRequestFromServer

    _wire_common_mocks(mocker, container_service, "executor")
    container_service.rest.request.return_value = (500, None)
    payload = GetPodLogsRequestFromServer(
        miner_hotkey="5TestMiner", executor_id="executor", miner_address="192.0.2.7", miner_port=8123,
        pod_id="pod", container_name="pod_x",
    )

    result = await container_service._get_pod_logs(payload)

    assert isinstance(result, FailedGetPodLogs)
    assert "192.0.2.7" not in result.msg and "8123" not in result.msg


def test_a_start_request_failing_before_docker_is_reported_as_a_start_failure(container_service):
    from payload_models.payloads import ContainerStartRequest, FailedContainerErrorTypes

    payload = ContainerStartRequest(
        miner_hotkey="m", executor_id="e", pod_id="p", container_name="pod_p", local_volume_path="/root"
    )

    result = container_service.container_error_reply(payload, "Error", FailedContainerErrorCodes.UnknownError)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerStartFailed


@pytest.mark.asyncio
async def test_a_node_left_delete_whose_miner_names_another_executor_keeps_that_executors_rental_entry(
    mocker, container_service
):
    # DAH-6531 (2394-11): the endpoint the left node had may be the replacement's now; the entry keyed by it is not
    # the left node's to erase
    from payload_models.payloads import ContainerDeleteOnNodeLeftRequest, FailedContainerRequest

    _wire_common_mocks(mocker, container_service, str(uuid4()))
    delete = mocker.patch("services.container_service.DockerService.delete_container", AsyncMock())
    pod_id = str(uuid4())
    payload = ContainerDeleteOnNodeLeftRequest(
        miner_hotkey="5TestMiner", executor_id=str(uuid4()), miner_address="192.0.2.1", miner_port=8000,
        pod_id=pod_id, container_name=f"pod_{pod_id}",
        create_command_id=str(uuid4()),
    )

    assert isinstance(await container_service._handle_container(payload), FailedContainerRequest)
    container_service.redis_service.remove_rented_machine.assert_not_awaited()
    delete.assert_not_awaited()


@pytest.mark.parametrize(
    "error",
    [
        container_service_module.NonPublicAddressError("0.0.0.0 is not a public address"),
        aiohttp.ClientConnectorDNSError(
            Mock(host="miner.example.net", port=8000, ssl=None),
            container_service_module.NonPublicAddressError("miner.example.net resolves to a non-public address"),
        ),
    ],
    ids=["refused-literal", "refused-name"],
)
def test_a_refused_axon_address_is_an_unreachable_miner_whether_literal_or_name(error):
    assert miner_service_module.is_miner_unreachable_error(error)


def test_a_bug_in_the_validator_is_not_an_unreachable_miner():
    assert not miner_service_module.is_miner_unreachable_error(KeyError("results"))


def test_each_executors_binding_answer_is_logged_and_an_older_or_odd_one_never_fails(monkeypatch):
    # DAH-6740: counted before the check is enforced; an older executor sends none, a bad one anything
    logger = MagicMock()
    monkeypatch.setattr(miner_service_module, "logger", logger)
    executors = [_make_executor_info(f"e{i}") for i in range(6)]
    for executor, answer in zip(executors, ["bound", "legacy", None]):
        executor.ssh_key_miner_binding = answer
    # a miner relays the executor's answer as parsed JSON: an unknown string or another type is unrecognised, never a drop
    raw = [{**executors[3].model_dump(), "ssh_key_miner_binding": "x" * 500},
           {**executors[4].model_dump(), "ssh_key_miner_binding": 0}, {**executors[5].model_dump(), "ssh_key_miner_binding": ["bound"]}]
    msg = AcceptSSHKeyRequest.model_validate({"executors": executors[:3] + raw})

    miner_service_module._log_miner_bindings(msg, {"miner_hotkey": "5TestMiner"})

    [call] = logger.info.call_args_list
    assert str(call.args[0]) == "ssh_key_miner_binding"
    assert call.args[0].extra["bindings"] == {
        "e0": "bound", "e1": "legacy", "e2": "unknown", "e3": "unrecognised", "e4": "unrecognised", "e5": "unrecognised"
    }
    assert call.args[0].extra["miner_hotkey"] == "5TestMiner"
    # a string that cannot be encoded (a lone surrogate) is unrecognised too, so the whole answer still serialises
    odd = AcceptSSHKeyRequest.model_validate({"executors": [{**executors[0].model_dump(), "ssh_key_miner_binding": "\ud800"}]})
    assert odd.executors[0].ssh_key_miner_binding == "unrecognised" and odd.model_dump_json()
    # a uuid answered twice logs its first entry, the one kept for verification
    logger.reset_mock()
    twice = [{**raw[0], "ssh_key_miner_binding": "mismatch"}, {**raw[0], "ssh_key_miner_binding": "bound"}]
    miner_service_module._log_miner_bindings(AcceptSSHKeyRequest.model_validate({"executors": twice}), {})
    assert logger.info.call_args.args[0].extra["bindings"] == {"e3": "mismatch"}
    # a miner with no executors in the answer logs nothing
    miner_service_module._log_miner_bindings(AcceptSSHKeyRequest(executors=[]), {})
    assert logger.info.call_count == 1


def test_storage_repository_spec_passes_a_non_aws_endpoint_only_when_sent():
    from payload_models.payloads import ExternalVolumeInfo

    aws = ExternalVolumeInfo(name="b", plugin="s3", iam_user_access_key="a", iam_user_secret_key="s")
    assert "endpoint" not in storage_repository_spec(aws, None)
    other = aws.model_copy(update={"endpoint": "s3.example.com", "region": "decentralized"})
    spec = storage_repository_spec(other, None)
    assert (spec["endpoint"], spec["region"]) == ("s3.example.com", "decentralized")
