"""create_task marks the node's SSH host key verified only when the shell opened with known_hosts pinned to it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import asyncssh
import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import MinerJobRequestPayload
from services.attestation_service import AttestationService, HostPolicyResult
from services.task.checks.node_account import NodeAccountCheck
from services.task.models import JobResult, build_msg
from services.task.service import TaskService
from tests.test_node_account_check import _HostFiles, _relay_ctx

HOST_KEY = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()


class _Shell:
    opened: list["_Shell"] = []

    def __init__(self, **kwargs: object) -> None:
        self.known_hosts = kwargs.get("known_hosts")

    async def __aenter__(self) -> "_Shell":
        _Shell.opened.append(self)
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False


def _service(known_hosts: asyncssh.SSHKnownHosts | None) -> TaskService:
    service = TaskService.__new__(TaskService)
    service.held_resets = {}
    service.redis_service = MagicMock()
    service.ssh_service = MagicMock()
    service.ssh_service.decrypt_payload = MagicMock(return_value="key")
    service.attestation_service = MagicMock()
    service.attestation_service.prepare_host_policy = AsyncMock(
        return_value=HostPolicyResult(known_hosts=known_hosts)
    )
    event = build_msg(
        event="Validation finished", reason="OK", severity="info", impact="none"
    )
    pipeline = MagicMock()
    pipeline.run = AsyncMock(return_value=(True, [event], MagicMock(success=True)))
    service.pipeline_factory = MagicMock()
    service.pipeline_factory.build_context = AsyncMock(return_value=MagicMock(verified=None))
    service.pipeline_factory.build_pipeline = MagicMock(return_value=pipeline)
    return service


async def _run(
    known_hosts: asyncssh.SSHKnownHosts | None, service: TaskService | None = None, ssh_host_key: str = HOST_KEY,
    rented_data: object = None,
) -> JobResult:
    executor = ExecutorSSHInfo(
        uuid="node-9", address="10.0.0.5", port=8080, ssh_username="root", ssh_port=2200,
        python_path="/usr/bin/python3", root_dir="/root/app",
    ).model_copy(update={"ssh_host_key": ssh_host_key})  # past the format rule, as the refusal test needs
    miner = MinerJobRequestPayload(
        job_batch_id="batch-1", miner_hotkey="5Miner", miner_coldkey="5Cold",
        miner_address="10.0.0.5", miner_port=8080, executors=[],
    )
    handled = JobResult(
        executor_info=executor, score=1, job_score=1, job_batch_id="batch-1",
        log_status="info", log_text="ok",
    )
    handler = MagicMock()
    handler.return_value.handle_result = AsyncMock(return_value=handled)
    with (
        patch("services.task.service.InteractiveShellService", _Shell),
        patch("services.task.service.ResultHandler", handler),
        patch("services.task.service.settings") as settings,
    ):
        settings.DRY_RUN = True
        return await (service or _service(known_hosts)).create_task(
            miner_info=miner, executor_info=executor, keypair=MagicMock(ss58_address="5Val"),
            private_key="key", public_key="pub", encrypted_files=MagicMock(),
            rented_data=rented_data or MagicMock(), default_docker_image_digests={},
        )


@pytest.mark.asyncio
async def test_a_cycle_without_a_pinned_host_key_is_not_verified() -> None:
    result = await _run(None)

    assert result.ssh_host_key_verified is False


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
async def test_pinned_key_keeps_the_account_verdict(rented, accepted, monkeypatch):
    monkeypatch.setattr("services.task.checks.node_account.has_live_rental", lambda ctx: rented)
    account = "5Account" if accepted else "5Other"
    context = _relay_ctx(_HostFiles(f"hotkey={account}\nclaim=\n"))
    verdict = await NodeAccountCheck().run(context)
    pinned = asyncssh.import_known_hosts(f"[10.0.0.5]:2200 {HOST_KEY}\n")
    service = _service(pinned)
    pipeline = service.pipeline_factory.build_pipeline.return_value
    pipeline.run.return_value = (
        accepted or rented, [verdict.event], context.model_copy(update=verdict.updates),
    )

    result = await _run(pinned, service)

    assert result.ssh_host_key_verified
    assert result.node_account_passed is accepted
    assert result.node_account_mismatched is not accepted
    assert not {"node_account_passed", "node_account_mismatched"} & result.model_dump().keys()


@pytest.mark.asyncio
async def test_a_connect_with_a_pinned_host_key_is_verified() -> None:
    pinned = asyncssh.import_known_hosts(f"[10.0.0.5]:2200 {HOST_KEY}\n")

    result = await _run(pinned)

    assert result.ssh_host_key_verified is True


@pytest.mark.asyncio
async def test_the_cycle_leaves_a_hostnames_registered_key_to_node_account_check() -> None:
    service = _service(None)

    await _run(None, service)

    assert service.attestation_service.prepare_host_policy.await_args.kwargs["check_registered_key"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "pods", "rented"),
    [("5Miner", ["pod"], True), ("5Miner", [], False), ("5Other", ["pod"], False), (None, [], False)],
    ids=["rented", "no-pod", "another-miners-rental", "free"],
)
async def test_only_the_cycle_of_a_rented_node_leaves_the_tcb_status_aside(owner, pods, rented) -> None:
    service = _service(None)
    rental = SimpleNamespace(miner_hotkey=owner, executor_ip_address="192.0.2.6", executor_ip_port="8080", pods=pods)

    await _run(None, service, rented_data=SimpleNamespace(executors={"node-9": rental} if owner else {}))

    assert service.attestation_service.prepare_host_policy.await_args.kwargs["teardown"] is rented


@pytest.mark.asyncio
async def test_a_cycle_whose_reported_host_key_builds_no_policy_opens_no_shell(monkeypatch) -> None:
    monkeypatch.setattr("services.attestation_service.settings.TDX_VERIFIER_URL", None)
    service = _service(None)
    service.attestation_service = AttestationService()
    _Shell.opened.clear()

    result = await _run(None, service, ssh_host_key=f"{HOST_KEY}\nx")

    assert _Shell.opened == []
    assert result.ssh_host_key_verified is False
