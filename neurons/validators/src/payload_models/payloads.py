import enum
import posixpath
import re
from datetime import datetime
from typing import Any, Literal

from datura.requests.base import BaseRequest
from datura.requests.miner_requests import PodLog
from pydantic import BaseModel, Field, ValidationError, field_validator, model_serializer, model_validator

# absolute, no `.`/`..` segment, no shell metacharacter; `/lium-cipher` (the encrypted volume's ciphertext mount) and
# `/mnt` (where an attached Volume mounts) are reserved
_BARE_VOLUME_PATH_RE = re.compile(r"^(?:/(?!\.{1,2}(?:/|$))[A-Za-z0-9._-]+)+$")
_RESERVED_VOLUME_ROOTS = ('lium-cipher', 'mnt')


def _normalized_path(path: str) -> str:
    # "//mnt", "/./mnt" and "/x/../mnt" are /mnt to Docker: the reserved check and the mount read this one form
    return posixpath.normpath('/' + path.lstrip('/')) if path.startswith('/') else path


class CustomOptions(BaseModel):
    volumes: list[str] | None = None
    # repr=False: every create logs the whole request as `str(payload)`; these hold renter-supplied values
    environment: dict[str, str] | None = Field(default=None, repr=False)
    entrypoint: str | None = None
    internal_ports: list[int] | None = None
    startup_commands: str | None = Field(default=None, repr=False)
    shm_size: str | None = None
    initial_port_count: int | None = None

    @classmethod
    def sanitize(cls, custom_options: 'CustomOptions | None') -> 'CustomOptions':
        """Sanitize CustomOptions to prevent command injection attacks."""
        if not custom_options:
            return cls()

        # Sanitize volumes - only allow valid host:container path format
        volumes = cls._sanitize_volumes(custom_options.volumes or [])
        
        # Sanitize entrypoint - only allow single command, no flags
        entrypoint = cls._sanitize_entrypoint(custom_options.entrypoint)
        
        # Sanitize shm size - only allow valid size format
        shm_size = cls._sanitize_shm_size(custom_options.shm_size)
        
        # Sanitize environment variables
        environment = cls._sanitize_environment(custom_options.environment or {})
        
        return cls(
            volumes=volumes if volumes else None,
            environment=environment if environment else None,
            entrypoint=entrypoint,
            internal_ports=custom_options.internal_ports,
            initial_port_count=custom_options.initial_port_count,
            startup_commands=custom_options.startup_commands,
            shm_size=shm_size,
        )

    @staticmethod
    def user_port_count(custom_options: 'CustomOptions | None', enable_jupyter: bool | None) -> int:
        """The port mappings a create asks for besides SSH and Jupyter, which the validator adds itself whatever the
        list says. An initial_port_count of 0 asks for none; a negative one is unset."""
        if not custom_options:
            return 0
        if custom_options.internal_ports:
            own_ports = {22, 8888} if enable_jupyter else {22}
            # distinct ports: generate_portMappings maps each container port once
            return len(set(custom_options.internal_ports) - own_ports)
        count = custom_options.initial_port_count
        return count if count is not None and count >= 1 else 0

    @staticmethod
    def reserved_volume_paths(volumes: list[str] | None) -> list[str]:
        """Container paths at or under /mnt or /lium-cipher. A create refuses them: dropping one put the encrypted
        volume at /root while the pod showed encryption on."""
        reserved = []
        for volume in volumes or []:
            if not volume or not volume.strip():
                continue
            # the same last component _pod_volume_path mounts: "volume::/mnt" must not pass as ":/mnt"
            container_path = _normalized_path(volume.strip().split()[0].split(':')[-1])
            if container_path.startswith('/') and container_path.split('/')[1] in _RESERVED_VOLUME_ROOTS:
                reserved.append(container_path)
        return reserved

    @staticmethod
    def _sanitize_volumes(volumes: list[str]) -> list[str]:
        """Sanitize volume mounts to prevent command injection."""
        sanitized = []
        for volume in volumes:
            if not volume or not volume.strip():
                continue
                
            # Remove any extra flags or commands
            clean_volume = volume.strip().split()[0]
            
            # DAH-5426: the backend sends a template's volume as a bare container path ("/workspace"): the
            # container side of the pod's own named volume. Only a plain absolute path is taken, and one
            # that came with flags is refused whole rather than stripped.
            if ':' not in clean_volume:
                # the backend's template check accepts "/workspace/"; it is the same mount as "/workspace". Not
                # normalized: a "." or ".." form stays refused here; reserved_volume_paths reads the normalized form
                bare = volume.strip().rstrip('/')
                if (
                    _BARE_VOLUME_PATH_RE.fullmatch(bare)
                    and bare.split('/')[1] not in _RESERVED_VOLUME_ROOTS
                    and not CustomOptions._is_dangerous_path(bare)
                ):
                    sanitized.append(bare)
                continue

            host_path, container_path = clean_volume.split(':', 1)
            
            # Basic validation - reject dangerous paths
            if CustomOptions._is_dangerous_path(host_path) or CustomOptions._is_dangerous_path(container_path):
                continue
                
            sanitized.append(clean_volume)
            
        return sanitized

    @staticmethod
    def _sanitize_entrypoint(entrypoint: str | None) -> str | None:
        """Sanitize entrypoint to prevent command injection."""
        import re
        if not entrypoint or not entrypoint.strip():
            return None
            
        # Only allow single command, no flags or arguments
        clean_entrypoint = entrypoint.strip().split()[0]
        
        # Basic validation - only allow alphanumeric, dots, slashes, hyphens, underscores
        # Allow relative paths (./), absolute paths (/), and simple commands (abc/)
        if not re.match(r'^[a-zA-Z0-9./_-]+$', clean_entrypoint):
            return None
            
        return clean_entrypoint

    @staticmethod
    def _sanitize_shm_size(shm_size: str | None) -> str | None:
        """Sanitize shared memory size to prevent command injection."""
        import re
        if not shm_size or not shm_size.strip():
            return None
            
        # Only allow valid size format (e.g., "1g", "512m", "1024")
        clean_size = shm_size.strip().split()[0]
        
        # Validate format: number followed by optional unit (case insensitive)
        if not re.match(r'^\d+[kmg]?$', clean_size.lower()):
            return None
            
        return clean_size

    @staticmethod
    def _sanitize_environment(environment: dict[str, str]) -> dict[str, str]:
        """Sanitize environment variables to prevent command injection."""
        sanitized = {}
        for key, value in environment.items():
            if not key or not value or not key.strip() or not str(value).strip():
                continue
                
            # Basic validation for key and value
            clean_key = key.strip()
            clean_value = str(value).strip()
            
            # Reject keys that might be dangerous
            if CustomOptions._is_dangerous_env_key(clean_key):
                continue
                
            sanitized[clean_key] = clean_value
            
        return sanitized

    @staticmethod
    def _is_dangerous_path(path: str) -> bool:
        """Check if path is potentially dangerous."""
        dangerous_patterns = [
            '/etc', '/proc', '/sys', '/dev', '/var/run/docker.sock',
            '/usr/bin/docker', '/bin', '/sbin', '/usr/sbin'
        ]
        
        path_lower = path.lower()
        return any(dangerous in path_lower for dangerous in dangerous_patterns)

    @staticmethod
    def _is_dangerous_env_key(key: str) -> bool:
        """Check if environment key is potentially dangerous."""
        dangerous_keys = [
            'PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'PYTHONPATH',
            'NODE_PATH', 'RUBYLIB', 'PERL5LIB'
        ]
        
        return key.upper() in dangerous_keys


class MinerJobRequestPayload(BaseModel):
    job_batch_id: str
    miner_hotkey: str
    miner_coldkey: str
    miner_address: str
    miner_port: int


class MinerJobEnryptedFiles(BaseModel):
    encrypt_key: str
    all_keys: dict
    tmp_directory: str
    machine_scrape_file_name: str
    # DAH-2794: the same obfuscated source the binary was frozen from, so a pipeline that can
    # deliver it over stdin needs no upload and one that cannot still has the binary.
    machine_scrape_source: str
    # DAH-5899: file_encrypt_service.ScrapeBinaryBuild; None when the binary is already in tmp_directory
    machine_scrape_binary_build: Any = None
    # score_file_name: str


class ResourceType(BaseModel):
    cpu: int
    gpu: int
    memory: str
    volume: str

    @field_validator("cpu", "gpu")
    def validate_positive_int(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"{v} should be a valid non-negative integer string.")
        return v

    @field_validator("memory", "volume")
    def validate_memory_format(cls, v: str) -> str:
        if not v[:-2].isdigit() or v[-2:].upper() not in ["MB", "GB"]:
            raise ValueError(f"{v} is not a valid format.")
        return v


class ContainerRequestType(enum.Enum):
    ContainerCreateRequest = "ContainerCreateRequest"
    ContainerStartRequest = "ContainerStartRequest"
    ContainerStopRequest = "ContainerStopRequest"
    ContainerDeleteRequest = "ContainerDeleteRequest"
    AddSshPublicKey = "AddSshPublicKey"
    RemoveSshPublicKeysRequest = "RemoveSshPublicKeysRequest"
    DuplicateExecutorsResponse = "DuplicateExecutorsResponse"
    ExecutorRentFinished = "ExecutorRentFinished"
    GetPodLogsRequestFromServer = "GetPodLogsRequestFromServer"
    AddDebugSshKeyRequest = "AddDebugSshKeyRequest"
    BackupContainerRequest = "BackupContainerRequest"
    RestoreContainerRequest = "RestoreContainerRequest"
    CancelStorageOperationRequest = "CancelStorageOperationRequest"
    InstallJupyterServer = "InstallJupyterServer"
    ResetPodGpuRequest = "ResetPodGpuRequest"
    LockPodGpuClocksRequest = "LockPodGpuClocksRequest"
    ContainerDeleteOnNodeLeftRequest = "ContainerDeleteOnNodeLeftRequest"
    GpuResetResultReceipt = "GpuResetResultReceipt"


class ForcedValidationCycleRequest(BaseModel):
    """Ask the validator to start its validation cycle now, not at the next block window.

    A staging development tool: it removes the wait for the next cycle. It carries no executor
    -- the cycle validates the whole fleet, exactly as the scheduled one does.
    """

    message_type: Literal["ForcedValidationCycleRequest"]


class RecheckExecutorRequest(BaseModel):
    """Ask the validator to queue a single-node check of one executor (the provider asked)."""

    message_type: Literal["RecheckExecutorRequest"]
    executor_id: str
    # the provider says the missing GPUs were taken out: verify the idle node with the ones it has now
    keep_current_gpus: bool = False
    reason: str | None = None


class AwaitedGpuResets(BaseModel):
    """On every connect, before any resend: the resets kept until a receipt that the backend still awaits."""

    message_type: Literal["AwaitedGpuResets"]
    reset_command_ids: list[str]


class WorkloadKind(enum.Enum):
    CUSTOMER_RENTAL = "CUSTOMER_RENTAL"
    FILLER = "FILLER"


class BaseServerRequest(BaseRequest):
    command_id: str = ""
    message_type: ContainerRequestType
    miner_hotkey: str
    miner_address: str | None = None
    miner_port: int | None = None
    executor_id: str


class ContainerBaseRequest(BaseServerRequest):
    pod_id: str
    workload_kind: WorkloadKind = WorkloadKind.CUSTOMER_RENTAL


class ExternalVolumeInfo(BaseModel):
    name: str
    plugin: str
    iam_user_access_key: str = Field(repr=False)
    iam_user_secret_key: str = Field(repr=False)
    session_token: str | None = Field(default=None, repr=False)
    # an S3-compatible store other than AWS (DAH-7653); absent means AWS S3, as before
    endpoint: str | None = None
    region: str | None = None


def storage_repository_spec(volume_info: ExternalVolumeInfo, password: str | None) -> dict[str, object]:
    """The executor's restic repository for this volume; every restic path builds it here, so none drops a field."""
    return {
        "bucket": volume_info.name,
        "access_key_id": volume_info.iam_user_access_key,
        "secret_access_key": volume_info.iam_user_secret_key,
        "session_token": volume_info.session_token,
        "password": password,
        # the executor's RepositorySpec defaults both to AWS when absent
        **{key: value for key in ("endpoint", "region") if (value := getattr(volume_info, key, None))},
    }


class BootstrapRestoreSpec(BaseModel):
    restore_log_id: str
    backup_engine: str
    repository_pod_id: str
    repository_password: str | None = Field(default=None, repr=False)
    backup_volume_info: ExternalVolumeInfo
    snapshot_id: str | None = None
    legacy_object_key: str | None = None
    legacy_object_size_bytes: int | None = None
    auth_token: str = Field(repr=False)
    restore_path: str
    failure_timeout_seconds: int = Field(default=600, gt=0)


class PayloadPortMapping(BaseModel):
    docker_port: int | None = None
    internal_port: int
    external_port: int


class GpuPowerLimit(BaseModel):
    # DAH-2356: one GPU's power cap for the Lium PEARL default job (see gpu_power_limits below).
    # gt=0: reject a buggy backend value (0/negative) at the boundary, not as a hardware-minimum cap.
    gpu_uuid: str
    watts: int = Field(gt=0)


class CacheVolume(BaseModel):
    # One persistent, stable-named docker volume mounted into a FILLER container so its model/runtime
    # cache survives container teardown (a DPHN cold start otherwise re-downloads ~37 GB per start).
    # Honored by the validator ONLY for workload_kind == FILLER; the delete request never names these,
    # so they persist across stops. `name` must be a safe docker volume name and must NOT use the
    # ephemeral `volume_` prefix (that prefix marks the run volumes every GC path deletes).
    name: str
    target: str


class CachedModel(BaseModel):
    """A public Hugging Face model whose files the node's DPHN weights cache holds."""

    volume: str
    repo: str


class ClusterMembership(BaseModel):
    """Set by the backend when this pod is one node of an atomic multi-node group rental (DAH-2620).

    The validator uses it to mint this node's WireGuard overlay config and join it to the group so
    NCCL's socket bootstrap can reach the peers; the tensors still travel over InfiniBand. Absent on
    an ordinary single-node rental, which then behaves exactly as before.
    """

    node_index: int
    # This node's fully-rendered wg-quick config, minted by the backend for the whole group so every
    # node's keys and peer list agree. The validator only injects it; it generates nothing itself.
    # `repr=False` because every container create logs the whole request as `str(payload)` and this
    # holds the node's WireGuard PrivateKey; the wire format still carries it.
    wireguard_conf: str = Field(repr=False)
    # DAH-2664: one SSH login shared by the whole group, so a pod can start a process on its peers —
    # which is how mpirun, pdsh and every nccl-tests recipe launch. Empty from an older backend.
    ssh_private_key: str = Field(default="", repr=False)
    ssh_authorized_key: str = ""


class ContainerCreateRequest(ContainerBaseRequest):
    """Container creation request from the backend.

    Disk sizing contract: when ``disk_share`` is set, the validator computes
    effective volume/storage limits from fresh on-host disk state and
    ``volume_limit_gb``/``storage_limit_gb`` act only as upper-bound caps.
    When ``disk_share`` is absent, ``volume_limit_gb``/``storage_limit_gb``
    are exact sizes (legacy behavior).
    """

    message_type: ContainerRequestType = ContainerRequestType.ContainerCreateRequest
    docker_image: str
    user_public_keys: list[str] = []
    gpu_uuids: list[str]
    cpu_count: int | None = None
    memory_gb: int | None = None
    custom_options: CustomOptions | None = None
    debug: bool | None = None
    local_volume: str | None = None
    volume_limit_gb: int | None = None
    storage_limit_gb: int | None = None
    disk_share: float | None = None  # pod's share of machine disk (rented_gpus/total_gpus); None -> legacy sizing
    min_volume_gb: int | None = None  # reject floor for fresh sizing; None -> never reject (shrink only)
    external_volume_info: ExternalVolumeInfo | None = None
    is_sysbox: bool | None = None
    docker_username: str | None = None  # when edit pod, docker_username is required
    # when edit pod, docker_password is required
    docker_password: str | None = Field(default=None, repr=False)
    timestamp: int | None = None
    # DAH-2458: backend-measured pre-dispatch profiler spans (e.g. filler preemption, rent prep),
    # as wire dicts {name, duration}. create_container seeds the deploy profile with these so the
    # persisted profile is one ordered backend -> subnet -> backend timeline. Optional/defaulted so
    # an older backend that omits it degrades gracefully to the subnet-only profile.
    pre_dispatch_profilers: list[dict] = []
    backup_log_id: str | None = None
    restore_path: str | None = None
    bootstrap_restore: BootstrapRestoreSpec | None = None
    enable_jupyter: bool | None = None
    enable_volume_encryption: bool | None = None
    available_ports: list[PayloadPortMapping] | None = None
    pod_mapping: list[PayloadPortMapping] | None = None
    active_container_names: list[str] | None = None
    cluster_membership: ClusterMembership | None = None
    active_volume_names: list[str] | None = None
    # DAH-2211 (custom-dockerfile pod): when present and non-empty the validator
    # builds the image from this Dockerfile on the executor host instead of pulling
    # `docker_image`. None or "" keeps the normal image-pull path.
    dockerfile_content: str | None = Field(default=None, repr=False)
    # a gzipped tar of the build context for `dockerfile_content` and its sha256 (hex); see
    # services/build_context.py. None builds with the Dockerfile as the only file.
    build_context_url: str | None = None
    build_context_sha256: str | None = None
    # DAH-1524 / DAH-2265 (default-image / cached-template deploy): set truthy by the
    # backend when the user selects the default Docker image or default cache template.
    # Such images run their own start.sh, so the validator skips work the image already
    # does:
    #   * SSH: skip the ENTIRE post-creation sshd bootstrap
    #     (install_open_ssh_server_and_start_ssh_service -> sshd_bootstrap.sh), which
    #     otherwise provides FOUR guarantees, ALL surrendered when this flag is set —
    #     the image ASSERTS it provides them itself:
    #       (a) starts the sshd daemon                 (sshd_bootstrap.sh:110-117, main 166)
    #       (b) generates host keys via `ssh-keygen -A` (sshd_bootstrap.sh:106)
    #       (c) hardens config: PasswordAuthentication/KbdInteractive/ChallengeResponse no
    #                                                  (sshd_bootstrap.sh:89-99)
    #       (d) installs a 30s self-heal restart watchdog (sshd_bootstrap.sh:119-156)
    #     The validator then only re-ensures ~/.ssh for key injection.
    #   * Jupyter: skip the validator's run_jupyter path. Instead, when `enable_jupyter`
    #     is also set, the validator forwards a validator-chosen JUPYTER_PASSWORD as a
    #     `docker run -e` env var so the image's start.sh launches Jupyter itself and
    #     serves it as that token. JUPYTER_PASSWORD is the only Jupyter variable these
    #     images read (start.sh gates on it and hardcodes the in-container port 8888).
    # CAVEAT — this only holds when the image's own start.sh actually runs. start.sh is
    # the image CMD, exec'd by the ENTRYPOINT (/pytorch-entrypoint.sh). A renter-supplied
    # `startup_commands` is passed as the container command and REPLACES that CMD, and a
    # renter `entrypoint` replaces the ENTRYPOINT — either way start.sh never runs and the
    # image starts no sshd/Jupyter. The validator therefore only takes the skip path when
    # BOTH are empty (see docker_service.create_container `image_manages_services`); with
    # an override present it falls back to the full bootstrap + run_jupyter.
    # None/False (default) preserves the always-bootstrap + run_jupyter behavior.
    # Set by lium-io-backend as `ships_sshd=is_cached` (DAH-1524) for default/cached-template
    # images, independent of startup_commands — so the skip path is reachable in production.
    ships_sshd: bool | None = None
    # DAH-2356: per-GPU power caps for the Lium PEARL default-job (FILLER) container. Applied
    # host-side via `nvidia-smi -pl` (clamped to the GPU's live min/max) before the filler starts;
    # the pre-cap limit is recorded and restored on delete. None -> no cap (customer rentals, DPHN,
    # miner default jobs). MUST be declared here or pydantic drops it on deserialization of the
    # backend's request.
    gpu_power_limits: list[GpuPowerLimit] | None = None
    # Extra persistent named volumes mounted into a FILLER container (DPHN model/runtime cache, so a
    # restart reuses the warm cache instead of re-downloading ~37 GB). FILLER-only: the validator
    # appends these mounts only for workload_kind == FILLER and never for a customer rental. None ->
    # no cache volumes (customer rentals, PEARL, miner default jobs). MUST be declared here or pydantic
    # drops it on deserialization of the backend's request.
    cache_volumes: list[CacheVolume] | None = None
    # Customer rentals only: the public model this pod starts, when the backend's reading says the node holds its files.
    cached_model: CachedModel | None = None
    # protocol 1.18.0: False when the backend rents the pod part of its host, so it gets no host-wide devices
    # (RDMA, nvidia-caps) even when every GPU the host shows is requested. None from an older backend.
    whole_host: bool | None = None
    # True on a recreate the platform started itself: the replacement gets the writable layer of the pod's current
    # container (services/pod_layer_keep.py) or the recreate is refused. None from an older backend.
    keep_container_layer: bool | None = None


class ExecutorRentFinishedRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.ExecutorRentFinished
    # lium_protocol 2.13.0: the create this receipt answers (not command_id, which miner_driver dedupes on)
    create_command_id: str = ""


class ContainerStartRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.ContainerStartRequest
    container_name: str
    local_volume_path: str


class AddSshPublicKeyRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.AddSshPublicKey
    container_name: str
    user_public_keys: list[str] = []


class RemoveSshPublicKeysRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.RemoveSshPublicKeysRequest
    container_name: str
    user_public_keys: list[str] = []


class AddDebugSshKeyRequest(BaseServerRequest):
    message_type: ContainerRequestType = ContainerRequestType.AddDebugSshKeyRequest
    public_key: str


class InstallJupyterServerRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.InstallJupyterServer
    container_name: str
    jupyter_port_map: tuple[int, int]
    local_volume: str | None = None
    local_volume_path: str = "/root"


class ResetPodGpuRequest(ContainerBaseRequest):
    """DAH-4658: reset the GPUs of a running pod; answered by PodGpuResetResult (lium_protocol 1.16.0)."""

    message_type: ContainerRequestType = ContainerRequestType.ResetPodGpuRequest
    container_name: str
    # every GPU the backend holds for the pod; gpu_indices picks some of them by pod index, None for all
    gpu_uuids: list[str]
    gpu_indices: list[int] | None = None
    request_id: str
    # the plaintext path of an encrypted pod volume: the restart remounts it; without it such a pod is refused
    local_volume_path: str | None = None
    # the backend acknowledges the result with GpuResetResultReceipt: the finished answer is kept until then (or the
    # pod's delete), so a resend after any outage replays it and never resets twice. False: kept 900 s, as before
    answer_until_receipt: bool = False

    @model_validator(mode="after")
    def _kept_answer_needs_its_command_id(self) -> "ResetPodGpuRequest":
        # the answer is kept under the command_id: without one, a resend would run the reset again
        if self.answer_until_receipt and not self.command_id:
            raise ValueError("answer_until_receipt requires a command_id")
        return self


class GpuResetResultReceipt(ContainerBaseRequest):
    """The backend handled the PodGpuResetResult of the reset whose command_id is `reset_command_id`."""

    message_type: ContainerRequestType = ContainerRequestType.GpuResetResultReceipt
    # not command_id, which miner_driver dedupes on
    reset_command_id: str


class LockPodGpuClocksRequest(ContainerBaseRequest):
    """DAH-4663: lock (or with reset, release) a running pod's GPU clocks; answered by PodGpuClocksResult
    (lium_protocol 2.4.0)."""

    message_type: ContainerRequestType = ContainerRequestType.LockPodGpuClocksRequest
    container_name: str
    gpu_uuids: list[str]
    gpu_indices: list[int] | None = None
    min_mhz: int | None = None
    max_mhz: int | None = None
    reset: bool = False
    request_id: str


class ContainerStopRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.ContainerStopRequest
    container_name: str


class ContainerDeleteRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.ContainerDeleteRequest
    container_name: str
    local_volume: str | None = None
    external_volume: str | None = None


class ContainerDeleteOnNodeLeftRequest(ContainerDeleteRequest):
    """lium_protocol ContainerDeleteOnNodeLeftRequest: the delete for the node a moved pod left
    (DockerService._delete_on_node_left). Only the pod's container labelled create_command_id is removed."""

    message_type: ContainerRequestType = ContainerRequestType.ContainerDeleteOnNodeLeftRequest
    # the create command id of the placement on the node left: only a container that create made is removed
    create_command_id: str


class GetPodLogsRequestFromServer(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.GetPodLogsRequestFromServer
    container_name: str


class BackupContainerRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.BackupContainerRequest
    source_volume: str
    backup_volume_info: ExternalVolumeInfo  # S3 backup volume with credentials
    backup_path: str
    source_volume_path: str
    backup_target_path: str
    auth_token: str = Field(repr=False)  # JWT for progress updates
    backup_log_id: str
    volume_encrypted: bool = False
    container_name: str | None = None
    backup_engine: str = "tar_aws_cli"
    repository_pod_id: str | None = None
    repository_password: str | None = Field(default=None, repr=False)
    failure_timeout_seconds: int = Field(default=600, gt=0)
    exclude_patterns: list[str] = []


class RestoreContainerRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.RestoreContainerRequest
    target_volume: str
    backup_volume_info: ExternalVolumeInfo  # S3 backup volume with credentials
    backup_source_path: str  # path in backup S3 volume
    target_volume_path: str  # local volume mounted path
    auth_token: str = Field(repr=False)  # JWT for progress updates
    restore_log_id: str
    restore_path: str
    volume_encrypted: bool = False
    container_name: str | None = None
    backup_engine: str = "tar_aws_cli"
    repository_pod_id: str | None = None
    repository_password: str | None = Field(default=None, repr=False)
    snapshot_id: str | None = None
    legacy_object_size_bytes: int | None = None
    failure_timeout_seconds: int = Field(default=600, gt=0)
    recovery: bool = False  # reconnect re-dispatch: the restore may already be running, so never report it failed


class CancelStorageOperationRequest(ContainerBaseRequest):
    message_type: ContainerRequestType = ContainerRequestType.CancelStorageOperationRequest
    operation_id: str


##############################################################
# Response payloads
##############################################################

class ContainerResponseType(enum.Enum):
    ContainerCreated = "ContainerCreated"
    ContainerStarted = "ContainerStarted"
    ContainerStopped = "ContainerStopped"
    ContainerDeleted = "ContainerDeleted"
    SshPubKeyAdded = "SshPubKeyAdded"
    FailedRequest = "FailedRequest"
    PodLogsResponseToServer = "PodLogsResponseToServer"
    FailedGetPodLogs = "FailedGetPodLogs"
    DebugSshKeyAdded = "DebugSshKeyAdded"
    FailedAddDebugSshKey = "FailedAddDebugSshKey"
    SshPubKeyRemoved = "SshPubKeyRemoved"
    JupyterServerInstalled = "JupyterServerInstalled"
    JupyterInstallationFailed = "JupyterInstallationFailed"
    PodGpuResetResult = "PodGpuResetResult"
    PodGpuClocksResult = "PodGpuClocksResult"


class DeliveryStamps(BaseModel):
    # DAH-2792: epoch seconds; sent_at by the producer, forwarded_at/queue_depth by the connector
    # before ws.send(). Mixed into every model the connector queues, since its send loop stamps them all.
    sent_at: float | None = None
    forwarded_at: float | None = None
    queue_depth: int | None = None


class BaseValidatorResponse(BaseRequest, DeliveryStamps):
    message_type: ContainerResponseType
    miner_hotkey: str
    executor_id: str


class ContainerWarningCode(enum.Enum):
    ExternalVolumeFailed = "ExternalVolumeFailed"
    DockerInDockerDisabled = "DockerInDockerDisabled"
    # DAH-5301: a reboot found a pod GPU hung and reset it before the new container started
    HungGpuReset = "HungGpuReset"
    # ...or found one hung and could not reset it: MIG, an NVLink peer outside the pod, a process
    # outside the pod on it, or the driver refused the reset
    HungGpuNotResetMig = "HungGpuNotResetMig"
    HungGpuNotResetNvlinkShared = "HungGpuNotResetNvlinkShared"
    HungGpuNotResetInUse = "HungGpuNotResetInUse"
    HungGpuNotResetUnsupported = "HungGpuNotResetUnsupported"
    # a create with `keep_container_layer` found no container of the pod on the node: it started from the image
    ContainerLayerGone = "ContainerLayerGone"


class VolumeEncryptionStatus(str, enum.Enum):
    ENABLED = "ENABLED"
    UNSUPPORTED_IMAGE = "UNSUPPORTED_IMAGE"
    DISABLED = "DISABLED"
    FAILED = "FAILED"


class ContainerBaseResponse(BaseValidatorResponse):
    pod_id: str
    workload_kind: WorkloadKind = WorkloadKind.CUSTOMER_RENTAL

class ProfilerStepName(str, enum.Enum):
    """Stable identifiers for each deploy-profiling step (DAH-1524).

    The string *values* double as Loki query keys and are consumed by
    lium-io-backend, so they must not be changed without coordinating both.
    Adding a new deploy step means adding a member here.
    """

    REQUESTED_FROM_BACKEND = "Requested from backend"
    STARTED_IN_SUBNET = "Started in subnet"
    PORT_MAPPINGS_GENERATED = "Port mappings generated"
    SSH_CONNECTION_ESTABLISHED = "SSH connection established"
    DOCKER_LOGIN = "Docker login step finished"
    # DAH-3246: the image-presence probe, once folded into DOCKER_PULL (whose value was ~0.4 s
    # of probe on a rental whose pull was skipped). Its own step from here on.
    DOCKER_IMAGE_INSPECT = "Docker image inspect step finished"
    # DAH-6855: from the SSH connection on: the remaining host checks, then what is left of the rental egress check
    # that runs beside them
    RENTAL_EGRESS = "Rental egress step finished"
    CUSTOM_DOCKER_BUILD = "Custom docker build step finished"
    DOCKER_PULL = "Docker pull step finished"
    CONTAINER_CLEANING = "Container cleaning step finished"
    DOCKER_VOLUME_CREATION = "Docker volume creation step finished"
    DOCKER_VOLUME_CREATION_FAILED = "Docker volume creation step failed"
    GPU_DEVICE_PROBE = "GPU device probe step finished"
    PORT_CHECK_WAIT = "Port-check wait step finished"
    DOCKER_RUN = "Docker run step finished"
    CONTAINER_RUNNING_CHECK = "Container running check step finished"
    ENCRYPTED_VOLUME_SETUP = "Encrypted volume setup step finished"
    SSH_SERVICE_INSTALLATION = "SSH service installation step finished"
    ADDING_PUBLIC_KEYS = "Adding public keys step finished"
    INSPECTOR_START = "Inspector collector start step finished"
    # DAH-3980: the collector starts after the reply, outside the create's window: this row has
    # no duration, the log line "Create step after reply finished" carries it
    INSPECTOR_START_AFTER_REPLY = "Inspector collector start runs after the reply"
    FINISHED_IN_SUBNET = "Finished in subnet."
    # DAH-3980: host work started early that runs beside the steps above; each row is that
    # work's own start->end, overlapping the step rows (which keep only the residual wait),
    # so it is never part of a sum of the profile.
    PRERUN_HOST_PROBE_PARALLEL = "Prerun host probe (parallel)"
    VOLUME_HOST_PROBE_PARALLEL = "Volume host probe (parallel)"
    GPU_POWER_RESTORE_PARALLEL = "GPU power restore (parallel)"
    # DAH-2458: backend-measured spans that happen OUTSIDE the subnet window. The backend
    # appends these to its own profiler and passes the pre-dispatch ones in
    # ContainerCreateRequest.pre_dispatch_profilers; the subnet seeds its profile from them so the
    # persisted list is one ordered backend -> subnet -> backend timeline. FILLER_PREEMPTION and
    # BACKEND_PREP precede REQUESTED_FROM_BACKEND; BACKEND_FINALIZE is appended backend-side on
    # container-creation success.
    FILLER_PREEMPTION = "Filler preemption"
    BACKEND_PREP = "Backend rent prep"
    BACKEND_FINALIZE = "Backend finalize"


PARALLEL_PROFILER_STEP_NAMES = frozenset({
    ProfilerStepName.PRERUN_HOST_PROBE_PARALLEL,
    ProfilerStepName.VOLUME_HOST_PROBE_PARALLEL,
    ProfilerStepName.GPU_POWER_RESTORE_PARALLEL,
})


def now_ms() -> int:
    """Current wall-clock time as integer milliseconds (the deploy-profiling clock)."""
    return int(datetime.utcnow().timestamp() * 1000)


class ProfilerStep(BaseModel):
    """One step in a deploy profile (DAH-1524).

    Typed replacement for the former free-form ``dict``. The anchor step
    carries ``timestamp`` (no ``duration``); every other step carries a
    ``duration`` in ms; ``skipped`` marks a short-circuited step.

    ``_serialize`` reproduces the historical wire shape exactly — it emits
    only the keys that were present before this became a model — so
    lium-io-backend keeps receiving byte-identical JSON.
    """

    name: ProfilerStepName
    duration: int | None = None
    timestamp: int | None = None
    skipped: bool = False

    @classmethod
    def since(
        cls, name: ProfilerStepName, prev_ms: int, *, skipped: bool = False
    ) -> "ProfilerStep":
        """Build a step whose ``duration`` is the time elapsed since ``prev_ms`` (ms).

        Collapses the repeated ``ProfilerStep(name=..., duration=now_ms() -
        prev_timestamp)`` at every deploy step into one readable call.
        """
        return cls(name=name, duration=now_ms() - prev_ms, skipped=skipped)

    @classmethod
    def from_wire(cls, data: dict) -> "ProfilerStep | None":
        """Rebuild a step from its wire dict (DAH-2458 backend pre-dispatch pass-through).

        Used by ``create_container`` to seed the subnet profile with the backend's own
        pre-dispatch spans. Returns ``None`` for any step this validator version can't rebuild —
        an unknown or missing name, a non-dict payload, OR a known name carrying a bad-typed
        ``duration``/``timestamp`` — so a backend that emits something unexpected can never break
        the deploy; the step is simply dropped.

        The model construction stays INSIDE the guard: the seeding loop runs on the
        container-creation path, so a ``ValidationError`` escaping here would abort a real
        deploy. ``ValidationError`` subclasses ``ValueError``, but it is listed explicitly so
        that guarantee stays visible if the model's field types are ever refactored.
        """
        try:
            return cls(
                name=ProfilerStepName(data["name"]),
                duration=data.get("duration"),
                timestamp=data.get("timestamp"),
                skipped=bool(data.get("skipped", False)),
            )
        except (KeyError, TypeError, ValueError, ValidationError):
            return None

    @model_serializer
    def _serialize(self) -> dict:
        data: dict = {"name": self.name.value}
        if self.timestamp is not None:
            data["timestamp"] = self.timestamp
        if self.duration is not None:
            data["duration"] = self.duration
        if self.skipped:
            data["skipped"] = self.skipped
        return data


class ContainerCreated(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.ContainerCreated
    container_name: str
    volume_name: str
    port_maps: list[tuple[int, int]]
    profilers: list[ProfilerStep] = []
    backup_log_id: str | None = None
    restore_path: str | None = None
    restore_log_id: str | None = None
    jupyter_url: str | None = None
    warnings: list[ContainerWarningCode] | None = None
    storage_limit_gb: int | None = None
    volume_limit_gb: int | None = None
    local_volume_path: str | None = None
    volume_encryption_status: VolumeEncryptionStatus | None = None
    # protocol 2.13.0: the ContainerCreateRequest's command_id, so the backend can tell which dispatch this completes
    command_id: str = ""
    # the id Docker gave the container this create made; the backend lists it with the pod so a later
    # cycle checks it is still that container
    container_id: str | None = None
    # the pulled image's layer count and size on this node's store, as the flatten sizing read them (None: not read);
    # the backend keeps them per image so the next placement leaves room for a one-layer copy
    image_layers: int | None = None
    image_size_bytes: int | None = None
    # the pod has the files of the request's cached_model; False: it downloads them. None: a reply stored before this
    # field, sent again: the backend reads False as a validator that knows the request's cached_model
    cached_model_mounted: bool | None = None


class ContainerStarted(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.ContainerStarted
    container_name: str


class ContainerStopped(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.ContainerStopped
    container_name: str


class ContainerDeleted(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.ContainerDeleted
    # the ContainerDeleteRequest's command_id, so the backend can tell which delete send this confirms
    command_id: str = ""


class SshPubKeyAdded(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.SshPubKeyAdded
    user_public_keys: list[str] = []
    command_id: str = ""


class SshPubKeyRemoved(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.SshPubKeyRemoved
    user_public_keys: list[str] = []
    # protocol 2.15.0: the RemoveSshPublicKeysRequest's command_id, so the backend can tell which send this confirms
    command_id: str = ""


class DebugSshKeyAdded(BaseValidatorResponse):
    message_type: ContainerResponseType = ContainerResponseType.DebugSshKeyAdded
    address: str
    port: int
    ssh_username: str
    ssh_port: int


class FailedContainerErrorCodes(enum.Enum):
    UnknownError = "UnknownError"
    NoSshKeys = "NoSshKeys"
    ContainerNotRunning = "ContainerNotRunning"
    DeletionInProgress = "DeletionInProgress"
    NoPortMappings = "NoPortMappings"
    InvalidExecutorId = "InvalidExecutorId"
    # DAH-3338: the miner lists the executor but the node did not accept the validator's key. Was
    # reported as InvalidExecutorId, which the backend cannot tell from an id nobody knows.
    ExecutorUnreachable = "ExecutorUnreachable"
    ExceptionError = "ExceptionError"
    FailedMsgFromMiner = "FailedMsgFromMiner"
    RentingInProgress = "RentingInProgress"
    NoJupyterPortMapping = "NoJupyterPortMapping"
    AttestationError = "AttestationError"
    # DAH-2703: the container we created was gone from the host before creation finished — a
    # host-side reaper, not a container that failed on its own.
    ContainerVanished = "ContainerVanished"
    # a delete for the node a moved pod left found another placement's container or another boot; nothing deleted
    NotTheNodeLeft = "NotTheNodeLeft"
    # DAH-6737: our own step (the undo's egress guard refused) left no container of the pod running, as Docker
    # reports it: not billed, and not the host's fault (no hold, no provider penalty). A pod bridge lost on the host
    # is ExecutorUnreachable, the host's
    PodDownNotHostFault = "PodDownNotHostFault"


class FailedContainerErrorTypes(enum.Enum):
    ContainerCreationFailed = "ContainerCreationFailed"
    ContainerDeletionFailed = "ContainerDeletionFailed"
    ContainerStopFailed = "ContainerStopFailed"
    ContainerStartFailed = "ContainerStartFailed"
    AddSSkeyFailed = "AddSSkeyFailed"
    UnknownRequest = "UnknownRequest"


class FailedContainerRequest(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.FailedRequest
    command_id: str = ""
    error_type: FailedContainerErrorTypes = FailedContainerErrorTypes.ContainerCreationFailed
    # Renter-safe HEADLINE only. The backend surfaces this in customer-facing events, so it must never
    # carry executor host details (IP, SSH port/username, hotkey) — those go in `detail`.
    msg: str
    # DAH-2475: full structured text (headline + extra dict) for diagnosis — filler_run.failure_reason
    # and ops logs on the backend, never customer events. Optional so old peers keep parsing.
    detail: str | None = None
    error_code: FailedContainerErrorCodes | None = None
    failure_step: str | None = None
    volume_encryption_status: VolumeEncryptionStatus | None = None
    # DAH-2211 follow-up: for a custom-Dockerfile build that failed, the last lines the build printed
    # (docker_build), the timeout (build_timeout) or a fixed one-line reason for build_export and the
    # setup steps (never their stderr). Renter-safe: the renter's own Dockerfile output, never executor
    # host data. None for every other failure and from old validators.
    build_log_tail: str | None = Field(default=None, repr=False)
    # DAH-8874: the last lines a renter's container printed before it exited at start, its environment values masked.
    # It can hold the renter's secrets: for that renter only, never in `detail` or `msg`.
    container_output: str | None = Field(default=None, repr=False)
    # DAH-3505: the Docker daemon's bounded reason for a failed volume step, a fixed sentence saying whether a
    # failed flatten_wait timed out on the node's disk lock, or the fixed dead-SSH-session hint for any other
    # step. Never executor host data; None otherwise.
    step_detail: str | None = None
    # as on ContainerCreated: read before a later step (the flatten's disk check) refused the create
    image_layers: int | None = None
    image_size_bytes: int | None = None


class DuplicateExecutorsResponse(BaseModel):
    message_type: ContainerRequestType = ContainerRequestType.DuplicateExecutorsResponse
    executors: dict[str, list]
    rental_succeed_executors: list[str] | None = None


class PodLogsResponseToServer(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.PodLogsResponseToServer
    container_name: str
    logs: list[PodLog] = []


class FailedGetPodLogs(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.FailedGetPodLogs
    container_name: str
    msg: str


class FailedAddDebugSshKey(BaseValidatorResponse):
    message_type: ContainerResponseType = ContainerResponseType.FailedAddDebugSshKey
    msg: str


class JupyterServerInstalled(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.JupyterServerInstalled
    jupyter_url: str


class JupyterInstallationFailed(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.JupyterInstallationFailed
    msg: str


class GpuResetErrorCode(enum.Enum):
    MigEnabled = "MigEnabled"
    NvlinkPeersOutsidePod = "NvlinkPeersOutsidePod"
    GpuInUseOutsidePod = "GpuInUseOutsidePod"
    ResetNotSupported = "ResetNotSupported"
    GpuNotInContainer = "GpuNotInContainer"
    ContainerNotFound = "ContainerNotFound"
    OperationInProgress = "OperationInProgress"
    ExecutorUnreachable = "ExecutorUnreachable"
    ClockLockNotSupported = "ClockLockNotSupported"
    GpusLostOnHost = "GpusLostOnHost"


class GpuResetOutcome(BaseModel):
    index: int
    uuid: str
    result: Literal["reset", "latch_cleared", "failed"]
    detail: str | None = None


class PodGpuResetResult(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.PodGpuResetResult
    request_id: str
    ok: bool
    error_code: GpuResetErrorCode | None = None
    container_restarted: bool = False
    gpus: list[GpuResetOutcome] = []
    detail: str | None = None
    pod_stopped: bool | None = None
    stopped_by_reset: bool = False


class GpuClockOutcome(BaseModel):
    index: int
    uuid: str
    result: Literal["locked", "reset", "failed"]
    applied_min_mhz: int | None = None
    applied_max_mhz: int | None = None
    detail: str | None = None


class PodGpuClocksResult(ContainerBaseResponse):
    message_type: ContainerResponseType = ContainerResponseType.PodGpuClocksResult
    request_id: str
    ok: bool
    error_code: GpuResetErrorCode | None = None
    gpus: list[GpuClockOutcome] = []
    detail: str | None = None


class GetEstimateRequest(BaseModel):
    request_id: str = ""
    gpu_model: str
    gpu_count: int = 1
    is_rented: bool = False
    gpu_splitting: bool = False
    gpu_splitting_min_count: int | None = None
    sysbox_runtime: bool = True
    collateral_deposited: bool = True
