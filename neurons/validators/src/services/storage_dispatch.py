import logging
import re
import shlex
from pathlib import PurePosixPath
from uuid import UUID

from asyncssh import SSHKey
from datura.requests.miner_requests import (
    ExecutorSSHInfo,
)
from payload_models.payloads import (
    BackupContainerRequest,
    CancelStorageOperationRequest,
    ContainerBaseRequest,
    FailedContainerRequest,
    RestoreContainerRequest,
    storage_repository_spec,
)

from core.config import settings
from core.utils import _m, get_extra_info
from services import executor_payload
from services.docker_service import (
    DockerService,
)
from services.node_host import (
    node_ssh_connect,
)
from services.redis_service import RedisService
from services.storage_operations import (
    cancel_storage_operation,
    forget_storage_helper,
    note_started_storage_helper,
    report_launch_failure,
    run_job_with_secrets,
    start_storage_operation,
    storage_dispatch_holds_volume,
    supports_workspace_field,
)

logger = logging.getLogger("services.miner_service")


async def _storage_known_hosts(docker_service: DockerService, executor_info: ExecutorSSHInfo, payload):
    """The same pinned host-key policy the rental paths use, for backup/restore/cancel SSH."""
    return await docker_service._prepare_known_hosts_policy(
        executor_info,
        payload.miner_hotkey,
        {"miner_hotkey": payload.miner_hotkey, "executor_id": payload.executor_id, "pod_id": payload.pod_id},
    )


async def _gocryptfs_mount_is_live(ssh_client, container_name: str, plaintext_path: str) -> bool:
    # same test as the executor's workspace.py: the rental PID's mountinfo has a fuse.gocryptfs at the path
    container_q = shlex.quote(container_name)
    result = await ssh_client.run(
        f"cat /proc/$(docker inspect -f '{{{{.State.Pid}}}}' {container_q})/mountinfo", check=True
    )
    for line in (result.stdout or "").splitlines():
        fields = line.split()
        if "-" not in fields or len(fields) < 10:
            continue
        separator = fields.index("-")
        if fields[4] == plaintext_path and fields[separator + 1] == "fuse.gocryptfs":
            # a dead gocryptfs daemon keeps its mountinfo entry; the path's own ENOTCONN tells it
            stat = await ssh_client.run(
                f"docker exec {container_q} stat -c %i {shlex.quote(plaintext_path)}", timeout=30
            )
            return "Transport endpoint is not connected" not in f"{stat.stdout or ''}{stat.stderr or ''}"
    return False


async def _remount_dropped_gocryptfs(ssh_client, payload: BackupContainerRequest, docker_service: DockerService) -> None:
    # DAH-5047: a RUNNING pod's plaintext mount can drop; remount it (never init) so the backup reads real data.
    # Best effort: any failure is logged and the backup launches anyway, the executor reports its usual error.
    extra = {"pod_id": payload.pod_id, "container_name": payload.container_name}
    try:
        if await _gocryptfs_mount_is_live(ssh_client, payload.container_name, payload.source_volume_path):
            return
        logger.warning(_m("DAH-5047: gocryptfs mount down before backup, remounting", extra=get_extra_info(extra)))
        # source_volume is the encrypted volume the executor checks at /lium-cipher
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name=payload.container_name,
            plaintext_path=payload.source_volume_path,
            volume_name=payload.source_volume,
            pod_id=payload.pod_id,
            log_tag=f"backup_container_{payload.pod_id}",
            log_extra=extra,
            allow_init=False,
        )
    except Exception as error:
        logger.error(
            _m("DAH-5047: pre-backup gocryptfs check/remount failed", extra=get_extra_info({**extra, "error": str(error)}))
        )


class StorageDispatch:
    def __init__(self, redis_service: RedisService):
        self.redis_service = redis_service

    async def report_dispatch_failure(self, payload: ContainerBaseRequest, result: object) -> None:
        """A Restic backup/restore that fails before its runner starts (executor unreachable, old image)
        reports nothing itself, so the backend waited 20 min and logged "stopped reporting progress".
        Report the failure now. The backend ignores a second report on a log that is already terminal.
        Never for another engine: its job keeps no record on the executor, so a lost launch answer or a resend beside a
        running job cannot be told from a job that never started; the backend's progress timeout decides those."""
        if not isinstance(result, FailedContainerRequest) or getattr(payload, "backup_engine", None) != "restic":
            return
        if isinstance(payload, BackupContainerRequest):
            operation_id, spec = payload.backup_log_id, self._restic_backup_operation_spec(payload)
        elif isinstance(payload, RestoreContainerRequest) and not payload.recovery:
            operation_id, spec = payload.restore_log_id, self._restic_restore_operation_spec(payload)
        else:
            return
        await report_launch_failure(UUID(operation_id), spec, RuntimeError(result.msg))

    async def handle_backup_container_req(self, executor_info: ExecutorSSHInfo, payload: BackupContainerRequest, pkey: SSHKey, docker_service: DockerService):
        """Handle backup container request."""
        # DAH-7077: the delete's wipe never runs between this dispatch and the operation's spec on the executor
        async with storage_dispatch_holds_volume(self.redis_service, payload.source_volume, payload.backup_log_id):
            return await self._handle_backup_container_req(executor_info, payload, pkey, docker_service)

    async def _handle_backup_container_req(self, executor_info: ExecutorSSHInfo, payload: BackupContainerRequest, pkey: SSHKey, docker_service: DockerService):
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:

            if payload.backup_engine == "restic":
                operation_id = UUID(payload.backup_log_id)
                if payload.exclude_patterns and not await supports_workspace_field(
                    ssh_client, executor_payload.EXECUTOR_PYTHON, "exclude_patterns"
                ):
                    error = RuntimeError(
                        "executor image cannot skip caches and keys (no workspace.exclude_patterns); "
                        "the provider must update the executor image"
                    )
                    # report the real reason first; the generic dispatch-failure report then finds the log terminal
                    await report_launch_failure(operation_id, self._restic_backup_operation_spec(payload), error)
                    raise error
                if payload.volume_encrypted and payload.container_name:
                    await _remount_dropped_gocryptfs(ssh_client, payload, docker_service)
                spec = self._restic_backup_operation_spec(payload)
                await note_started_storage_helper(
                    self.redis_service, executor_info.uuid, operation_id, spec
                )
                try:
                    await start_storage_operation(
                        ssh_client,
                        executor_payload.EXECUTOR_PYTHON,
                        operation_id,
                        spec,
                        retain_terminal_artifacts=False,
                    )
                except Exception:
                    await forget_storage_helper(
                        self.redis_service, executor_info.uuid, operation_id
                    )
                    raise
                return

            # the validator's backup job and its helper, staged and run in a fresh private directory (run_job), never
            # beside node-local code it could import
            logger.info(_m("Starting the backup job on the executor", extra=get_extra_info({"backup_log_id": payload.backup_log_id})))
            await run_job_with_secrets(
                ssh_client, "backup", executor_payload.BACKUP_JOB, payload.auth_token, payload.backup_volume_info,
                [
                    "--api-url", settings.COMPUTE_REST_API_URL_EXTERNAL,
                    "--source-volume", payload.source_volume,
                    "--backup-path", payload.backup_path,
                    "--backup-log-id", payload.backup_log_id,
                    "--backup-volume-name", payload.backup_volume_info.name,
                    "--source-volume-path", payload.source_volume_path,
                    "--backup-target-path", payload.backup_target_path,
                ],
                log="/root/app/backup_storage.log",
                timeout=50,
            )

    async def handle_restore_container_req(self, executor_info: ExecutorSSHInfo, payload: RestoreContainerRequest, pkey: SSHKey, docker_service: DockerService):
        """Handle restore container request."""
        async with storage_dispatch_holds_volume(self.redis_service, payload.target_volume, payload.restore_log_id):
            return await self._handle_restore_container_req(executor_info, payload, pkey, docker_service)

    async def _handle_restore_container_req(self, executor_info: ExecutorSSHInfo, payload: RestoreContainerRequest, pkey: SSHKey, docker_service: DockerService):
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:

            if payload.backup_engine == "restic":
                operation_id = UUID(payload.restore_log_id)
                spec = self._restic_restore_operation_spec(payload)
                await note_started_storage_helper(
                    self.redis_service, executor_info.uuid, operation_id, spec
                )
                try:
                    await start_storage_operation(
                        ssh_client,
                        executor_payload.EXECUTOR_PYTHON,
                        operation_id,
                        spec,
                        retain_terminal_artifacts=False,
                    )
                except Exception:
                    await forget_storage_helper(
                        self.redis_service, executor_info.uuid, operation_id
                    )
                    raise
                return

            # the validator's restore job and its helper, staged and run in a fresh private directory (run_job)
            logger.info(_m("Starting the restore job on the executor", extra=get_extra_info({"restore_log_id": payload.restore_log_id})))
            await run_job_with_secrets(
                ssh_client, "restore", executor_payload.RESTORE_JOB, payload.auth_token, payload.backup_volume_info,
                [
                    "--api-url", settings.COMPUTE_REST_API_URL_EXTERNAL,
                    "--target-volume", payload.target_volume,
                    "--restore-path", payload.restore_path,
                    "--backup-source-path", payload.backup_source_path,
                    "--restore-log-id", payload.restore_log_id,
                    "--backup-volume-name", payload.backup_volume_info.name,
                    "--target-volume-path", payload.target_volume_path,
                ],
                log="/root/app/restore_storage.log",
                timeout=50,
            )

    async def handle_cancel_storage_operation_req(
        self,
        executor_info: ExecutorSSHInfo,
        payload: CancelStorageOperationRequest,
        pkey: SSHKey,
        docker_service: DockerService,
    ) -> None:
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:
            await cancel_storage_operation(ssh_client, self.redis_service, UUID(payload.operation_id))
            await forget_storage_helper(
                self.redis_service, executor_info.uuid, payload.operation_id
            )

    @staticmethod
    def _workspace_mode(encrypted: bool, volume_path: str, requested_path: str) -> str:
        # the executor collapses leading slashes; PurePosixPath keeps "//root/new" outside "/root"
        if not PurePosixPath(re.sub("^/+", "/", requested_path)).is_relative_to(volume_path):
            return "container"  # DAH-8883: outside the volume, reached through the running pod
        return "encrypted_running" if encrypted else "plain_volume"

    @staticmethod
    def _restic_backup_operation_spec(payload: BackupContainerRequest) -> dict[str, object]:
        requested_path = payload.backup_path or payload.source_volume_path
        return {
            "operation_id": payload.backup_log_id,
            "pod_id": payload.pod_id,
            "repository_pod_id": payload.repository_pod_id or payload.pod_id,
            "action": "backup",
            "engine": "restic",
            "repository": storage_repository_spec(
                payload.backup_volume_info,
                payload.repository_password,
            ),
            "workspace": {
                "mode": StorageDispatch._workspace_mode(payload.volume_encrypted, payload.source_volume_path, requested_path),
                "volume_name": payload.source_volume,
                "volume_path": payload.source_volume_path,
                "requested_path": requested_path,
                "container_name": payload.container_name,
                "exclude_patterns": payload.exclude_patterns,
            },
            "reporter": {
                "api_url": settings.COMPUTE_REST_API_URL_EXTERNAL,
                "auth_token": payload.auth_token,
                "resource": "backup",
                "failure_timeout_seconds": payload.failure_timeout_seconds,
            },
        }

    @staticmethod
    def _restic_restore_operation_spec(payload: RestoreContainerRequest) -> dict[str, object]:
        requested_path = payload.restore_path or payload.target_volume_path
        return {
            "operation_id": payload.restore_log_id,
            "pod_id": payload.pod_id,
            "repository_pod_id": payload.repository_pod_id or payload.pod_id,
            "action": "restore",
            "engine": "restic",
            "snapshot_id": payload.snapshot_id,
            "repository": storage_repository_spec(
                payload.backup_volume_info,
                payload.repository_password,
            ),
            "workspace": {
                "mode": StorageDispatch._workspace_mode(payload.volume_encrypted, payload.target_volume_path, requested_path),
                "volume_name": payload.target_volume,
                "volume_path": payload.target_volume_path,
                "requested_path": requested_path,
                "container_name": payload.container_name,
            },
            "reporter": {
                "api_url": settings.COMPUTE_REST_API_URL_EXTERNAL,
                "auth_token": payload.auth_token,
                "resource": "restore",
                "failure_timeout_seconds": payload.failure_timeout_seconds,
            },
        }
