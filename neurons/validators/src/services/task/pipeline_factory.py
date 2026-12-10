"""Factory for building validation pipelines.

This module provides a clean interface for constructing the validation pipeline,
including context setup and check instantiation.
"""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import cast

import asyncssh
import bittensor
from clients.backend_client import BackendClient
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import MinerJobEnryptedFiles, MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import GPU_MODEL_RATES, LIB_NVIDIA_ML_DIGESTS, MAX_GPU_COUNT
from services.container_cleanup import ContainerCleanup
from services.executor_connectivity_service import ExecutorConnectivityService
from services.executor_image_policy import ExpectedImageSnapshot
from services.inspector_validation_service import InspectorValidationService
from services.interactive_shell_service import InteractiveShellService
from services.matrix_validation_service import ValidationService
from services.redis_service import RENTAL_SUCCEED_MACHINE_SET, RedisService
from services.verifyx_validation_service import VerifyXValidationService

from core.config import settings, shared_client
from services.ssh_service import SSHService

from .checks import (
    BannedGpuCheck,
    BannedProviderCheck,
    CachedTemplateVerificationCheck,
    CapabilityCheck,
    CollateralStatusCheck,
    ContainerDownloadSpeedCheck,
    ContainerOutboundCheck,
    CpuTruthCheck,
    CustomBuildOrphanSweepCheck,
    DiskHealthCheck,
    DiskSpaceCheck,
    DockerCpuCheck,
    DuplicateExecutorCheck,
    ExecutorImageCheck,
    FinalizeCheck,
    GpuAttestationIdentityCheck,
    GpuClockLockCheck,
    GpuCountCheck,
    GpuFaultProbeCheck,
    GpuFingerprintCheck,
    GpuKernelCountCheck,
    GpuLossHoldCheck,
    GpuMemoryHealthCheck,
    GpuModelValidCheck,
    GpuModelVerdictCheck,
    GpuPowerLimitCheck,
    GpuThermalThrottleCheck,
    GpuUsageCheck,
    GpuVramPrecheck,
    GraceHostArchCheck,
    HalfStartedStopRetryCheck,
    HardwareIdentityCheck,
    HostPidMaxCheck,
    IdleDiskWriteCheck,
    InspectorRentedCheck,
    LiumdDockerShadowCheck,
    LiumdGpuHealthShadowCheck,
    LiumdNetworkShadowCheck,
    LiumdRentalsShadowCheck,
    LiumdSecurityShadowCheck,
    LiumdSnapshotShadowCheck,
    LiumdVerifyCheck,
    LoginUserCheck,
    MachineSpecScrapeCheck,
    NeedrestartGuardCheck,
    NodeAccountCheck,
    NvlinkFaultCheck,
    NvmlDigestCheck,
    PidHostRequiredCheck,
    PinnedMemoryProbeCheck,
    PortConnectivityCheck,
    PortCountCheck,
    PostRentalGpuRecheckCheck,
    ProviderMaintenanceCheck,
    ProviderSideLoadCheck,
    RegistryPullCheck,
    RentalEgressGuardCheck,
    RentalNetworkCheck,
    RentalProbeCheck,
    RentalVerificationCheck,
    RentedGpuDropCheck,
    RentedMidCycleCheck,
    RentedPodNetworkCheck,
    RentedPodOwnershipCheck,
    RentedPodResourcesCheck,
    RentedPodStorageCheck,
    RentedSinceStartCheck,
    RentedThroughputCheck,
    ScoreCheck,
    SpecChangeCheck,
    SpecFloorCheck,
    SplitDiskCheck,
    SshdAuthLogCheck,
    SshdBootstrapCheck,
    StaleContainerCleanupCheck,
    StartGPUMonitorCheck,
    StaticSshdPushCheck,
    StorageLimitCheck,
    SysboxLayerResetCheck,
    SysboxRequiredCheck,
    SysboxRuntimeWrapperCheck,
    SysboxUpgradeCheck,
    TdxHostCheck,
    TenantEnforcementCheck,
    UploadFilesCheck,
    VerifyXCheck,
    VerifyXColdRetryCheck,
)
from .pipeline import (
    Check,
    Context,
    ContextConfig,
    ContextServices,
    ContextState,
    LoggerSink,
    Pipeline,
    PodRecoverer,
    StatusChangeTracker,
)
from .runner import SSHCommandRunner
from .score_calculator import calculate_scores

logger = logging.getLogger(__name__)


def _snapshot_shadow_checks() -> list[Check]:
    """The host collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_SNAPSHOT_SHADOW_ENABLED:
        return []
    return [LiumdSnapshotShadowCheck()]


def _gpu_health_shadow_checks() -> list[Check]:
    """The GPU health collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_GPU_HEALTH_SHADOW_ENABLED:
        return []
    return [LiumdGpuHealthShadowCheck()]


def _docker_shadow_checks() -> list[Check]:
    """The docker collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_DOCKER_SHADOW_ENABLED:
        return []
    return [LiumdDockerShadowCheck()]


def _network_shadow_checks() -> list[Check]:
    """The network collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_NETWORK_SHADOW_ENABLED:
        return []
    return [LiumdNetworkShadowCheck()]


def _rentals_shadow_checks() -> list[Check]:
    """The rentals collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_RENTALS_SHADOW_ENABLED:
        return []
    return [LiumdRentalsShadowCheck()]


def _security_shadow_checks() -> list[Check]:
    """The security collection-parity shadow, only when its flag is on; log-only."""
    if not settings.LIUMD_SECURITY_SHADOW_ENABLED:
        return []
    return [LiumdSecurityShadowCheck()]


def _liumd_checks(mode: str) -> list[Check]:
    """The one liumd check, only when a step is in that mode."""
    if not any(
        getattr(settings, f"VALIDATOR_LIUMD_{step.upper()}") == mode
        for step in ("matmul", "verifyx")
    ):
        return []
    return [LiumdVerifyCheck(mode=mode)]


JOB_LENGTH = 300

# DAH-2211: singleton for per-executor cadence tracking across pipeline cycles.
# `build_checks()` is a staticmethod called per cycle, so a fresh instance per
# call would lose the "last swept at" timestamps. The check itself is stateless
# wrt input data and only reads ctx, so a shared instance is safe.
_CUSTOM_BUILD_ORPHAN_SWEEP_SINGLETON = CustomBuildOrphanSweepCheck()
# Same reason: per-executor cadence state, shared by the two positions. Never before a scored step:
# a rented node is guarded inside TenantEnforcementCheck's rented halt, an idle node after ScoreCheck.
_RENTAL_EGRESS_GUARD_LAST_RUN: dict[tuple, float] = {}
# DAH-6855: and the confirmed misses, so the error stands whichever position reads the node next
_RENTAL_EGRESS_GUARD_MISSING: dict[tuple, dict] = {}
_RENTAL_EGRESS_GUARD_STATE = {
    "last_run": _RENTAL_EGRESS_GUARD_LAST_RUN,
    "missing": _RENTAL_EGRESS_GUARD_MISSING,
    "restored": set(),
}
_RENTAL_EGRESS_GUARD_RENTED = RentalEgressGuardCheck(rented_only=True, **_RENTAL_EGRESS_GUARD_STATE)
# the fallback write when the pipeline ends before the in-run one
_RENTAL_EGRESS_GUARD_IDLE = RentalEgressGuardCheck(**_RENTAL_EGRESS_GUARD_STATE)
# DAH-6855: the idle read (an executor that applies the rules itself) or write (an older one), in the run so a
# missing drop is its event
_RENTAL_EGRESS_GUARD_IDLE_READ = RentalEgressGuardCheck(
    on_completion=False, **_RENTAL_EGRESS_GUARD_STATE
)

# DAH-2805: same reason — the download-temporary sweep inside this check carries its own per-executor
# cadence, and a fresh instance every cycle would sweep every cycle.
_STALE_CONTAINER_CLEANUP_SINGLETON = StaleContainerCleanupCheck()


class PipelineFactory:
    """Factory for building and configuring validation pipelines."""

    def __init__(
        self,
        ssh_service: SSHService,
        redis_service: RedisService,
        validation_service: ValidationService,
        verifyx_validation_service: VerifyXValidationService,
        executor_connectivity_service: ExecutorConnectivityService,
        backend_client: BackendClient,
        pod_recovery: PodRecoverer,
    ):
        """Initialize pipeline factory with required services.

        Args:
            ssh_service: SSH service for remote operations
            redis_service: Redis service for state management
            validation_service: Matrix validation service
            verifyx_validation_service: VerifyX validation service
            executor_connectivity_service: Executor connectivity service
            backend_client: Backend API client
            pod_recovery: Docker service, for checks that repair container state
        """
        self.ssh_service = ssh_service
        self.redis_service = redis_service
        self.validation_service = validation_service
        self.verifyx_validation_service = verifyx_validation_service
        self.inspector_validation_service = InspectorValidationService()
        self.executor_connectivity_service = executor_connectivity_service
        self.backend_client = backend_client
        self.pod_recovery = pod_recovery

        # Cleanup only reports, removing nothing, when the whole validator runs under DRY_RUN.
        logger.info(f"ContainerCleanup dry_run={settings.DRY_RUN}")
        self.container_cleanup = ContainerCleanup(dry_run=settings.DRY_RUN)
        # One tracker for the factory's lifetime: build_pipeline() makes a new sink every cycle.
        self.status_tracker = StatusChangeTracker()

    async def build_context(
        self,
        shell: InteractiveShellService,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
        public_key: str,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        tdx_attestation_passed: bool = False,
        gpu_attestation_passed: bool | None = None,
        first_pass: bool = False,
        encrypted_private_key: str | None = None,
        task_started_at: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> Context:
        """Build the base validation context with all configuration.

        Args:
            shell: Interactive shell service for SSH operations
            miner_info: Miner job request payload
            executor_info: Executor SSH connection info
            keypair: Validator's bittensor keypair
            private_key: Decrypted private key for SSH
            public_key: Public key for SSH
            encrypted_private_key: the same key as the backend sent it, for the rental probe's
                create_container / delete_container calls (DAH-3436); None disables the probe
            task_started_at: time.monotonic() at the executor task's start, which its timeout counts from
            deadline_monotonic: an express recheck's own earlier deadline (time.monotonic()), or None
            encrypted_files: Encrypted validation files
            tdx_attestation_passed: Whether TDX attestation passed
            gpu_attestation_passed: NVIDIA CC GPU attestation outcome (None = not performed)
            first_pass: the executor's first, unscored verification (DAH-3011)

        Returns:
            Configured Context ready for pipeline execution
        """
        runner = SSHCommandRunner(shell.ssh_client, max_retries=1)
        verified_job_info = await self.redis_service.get_verified_job_info(
            miner_info.miner_hotkey,
            executor_info.uuid,
            rented_data.executor_owner_hotkeys.get(str(executor_info.uuid))
            if rented_data
            else None,
        )

        default_extra = {
            "job_batch_id": miner_info.job_batch_id,
            "miner_hotkey": miner_info.miner_hotkey,
            "executor_uuid": executor_info.uuid,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
            "version": settings.VERSION,
            "rented": False,
            "renting_in_progress": False,
        }

        is_rental_succeed = await self.redis_service.is_elem_exists_in_set(
            RENTAL_SUCCEED_MACHINE_SET, executor_info.uuid
        )

        pipeline_id = str(uuid.uuid4())

        return Context(
            pipeline_id=pipeline_id,
            started_at_monotonic=task_started_at or time.monotonic(),
            deadline_monotonic=deadline_monotonic,
            executor=executor_info,
            miner_hotkey=miner_info.miner_hotkey,
            miner_coldkey=miner_info.miner_coldkey,
            miner_address=miner_info.miner_address,
            miner_port=miner_info.miner_port,
            ssh=shell.ssh_client,
            runner=runner,
            verified=verified_job_info,
            settings={"version": settings.VERSION},
            encrypt_key=encrypted_files.encrypt_key,
            executor_ssh_private_key=private_key,
            executor_ssh_private_key_encrypted=encrypted_private_key,
            default_extra=default_extra,
            services=ContextServices(
                ssh=self.ssh_service,
                redis=self.redis_service,
                validation=self.validation_service,
                verifyx=self.verifyx_validation_service,
                inspector=self.inspector_validation_service,
                connectivity=self.executor_connectivity_service,
                shell=shell,
                score_calculator=calculate_scores,
                backend=self.backend_client,
                container_cleanup=self.container_cleanup,
                pod_recovery=self.pod_recovery,
            ),
            config=ContextConfig(
                compute_rest_app_url=settings.COMPUTE_REST_API_URL,
                machine_scrape_filename=encrypted_files.machine_scrape_file_name,
                # DAH-2794: an executor that can run the source needs no upload at all. The
                # binary stays built because the miner picks the executor image, and one that
                # predates a dependency the scrape imports has to keep the self-contained path.
                machine_scrape_source=encrypted_files.machine_scrape_source,
                machine_scrape_binary_build=encrypted_files.machine_scrape_binary_build,
                machine_scrape_timeout=JOB_LENGTH,
                obfuscation_keys=encrypted_files.all_keys,
                default_docker_image_digests=default_docker_image_digests,
                executor_image_snapshot=executor_image_snapshot,
                validator_keypair=keypair,
                max_gpu_count=MAX_GPU_COUNT,
                gpu_model_rates=GPU_MODEL_RATES,
                # DB-backed allowlist served via shared config (DAH-2451): a new driver
                # is a row insert, not a validator redeploy. Falls back to the packaged
                # constant when the backend is unreachable (shared config empty).
                nvml_digest_map=shared_client.config.nvml_ml_digests or LIB_NVIDIA_ML_DIGESTS,
                nvml_invalid_drivers=shared_client.config.nvml_invalid_drivers,
                port_private_key=private_key,
                port_public_key=public_key,
                job_batch_id=miner_info.job_batch_id,
                first_pass=first_pass,
            ),
            state=ContextState(
                upload_local_dir=encrypted_files.tmp_directory,
                rented_data=rented_data,
            ),
            is_rental_succeed=is_rental_succeed,
            tdx_attestation_passed=tdx_attestation_passed,
            gpu_attestation_passed=gpu_attestation_passed,
        )

    @staticmethod
    def build_checks(fast_path: bool = False) -> list[Check]:
        """Build the standard validation check pipeline.

        fast_path (validation fast path): the same checks with the same verdicts, arranged so a
        new node's first verification waits less — see build_fast_path_checks. The wave never
        asks for it.

        Returns:
            Ordered list of validation checks to execute
        """
        if fast_path:
            return PipelineFactory.build_fast_path_checks()
        return cast(
            list[Check],
            [
                # DAH-4629: first, before any fatal check, so every node reports its ssh logins, rented ones too
                SshdAuthLogCheck(),
                # F-31: before any check that can halt the cycle, so a pending stop is retried on every node, every cycle
                HalfStartedStopRetryCheck(),
                # DAH-5729: before any work on the node, the node must be the registering account's
                NodeAccountCheck(),
                # the scripts below run from a root-only directory under /root/app: a non-root login is refused first
                LoginUserCheck(),
                StartGPUMonitorCheck(),
                UploadFilesCheck(),
                MachineSpecScrapeCheck(),
                # DAH-6566: right after the scrape, before any fatal check: writes the needrestart guard on hosts set up
                # before 16 Nov, idle and rented alike, so apt never restarts sysbox-fs under running pods
                NeedrestartGuardCheck(),
                # DAH-6804: same place: installs the boot-time layer reset on idle Sysbox hosts without it
                SysboxLayerResetCheck(),
                # DAH-7354: then the runtime wrapper that shifts a failed start's layer back before each create
                SysboxRuntimeWrapperCheck(),
                # Non-fatal, right after the scrape. A rented node that lost a GPU fails the fatal
                # GPU checks below (DETAILS_MISMATCH, GPU_MISSING), which halt the cycle before
                # TenantEnforcementCheck; this reports it to the backend on that same cycle.
                RentedGpuDropCheck(),
                # DAH-4457: a node whose GPU dropped out is hidden until its cards stay back; before the fatal GPU
                # checks and the rented short-circuit, so rented and idle nodes are held alike.
                GpuLossHoldCheck(),
                # ticket-0492: pure data. A busy GPU held below its clock by a thermal/hardware slowdown is a
                # warning; below half its clock with a slowdown bit it fails an unrented node (score 0) until
                # fixed. Before the rented short-circuit, so rented nodes get the warning too.
                GpuThermalThrottleCheck(),
                # a renter filling a node with no per-container disk limit fills the host (18 Oct): pure data, before the rented halt
                StorageLimitCheck(),
                # DAH-4961: a partly rented split node's disk per free split, pure data, before the rented halt
                SplitDiskCheck(),
                # DAH-3484: a regex over specs.cpu.model, no SSH, never fatal. It has to run before
                # TenantEnforcementCheck halts the pipeline for a rented executor: after that halt
                # the published specs had no tdx_host_supported key and the backend stored false,
                # so every rented TDX-capable host read as not capable.
                TdxHostCheck(),
                GpuCountCheck(),
                GpuModelValidCheck(),
                # Pure-data model<->VRAM gate. No SSH/GPU dependency, so it runs
                # here — before the rented short-circuit (TenantEnforcementCheck)
                # — to gate rented and idle executors alike.
                GpuVramPrecheck(),
                GraceHostArchCheck(),
                # pure-data hard floors on the scraped specs, before the rented short-circuit like the VRAM gate
                SpecFloorCheck(),
                # DAH-2928: pure-data, non-fatal report on specs.disk_health from the scrape. A
                # docker root that refuses writes cannot start a container; placed before the rented
                # short-circuit so a rented host that has just lost its disk is reported too. The
                # score is not changed until the reading is proven on live executors.
                DiskHealthCheck(),
                # one NVML read, no CUDA: a card with uncorrected ECC or a pending row remap fails
                # the node like a GPU ban (not fatal under a live pod), so it sits before the rented
                # short-circuit
                GpuMemoryHealthCheck(),
                # DAH-2671 item 2a: non-fatal CPU-count corroboration. Placed right
                # after the GPU spec-check group (and before the rented short-circuit) so it reads
                # advertised specs already populated by the scrape; it only reads over SSH, mutates
                # no executor state; a mismatch zeroes the score via cpu_truth_passed.
                CpuTruthCheck(),
                GpuPowerLimitCheck(),
                NvmlDigestCheck(),
                # DAH-3457: the UUID set is the node's identity and model:count is derived from it, so the
                # fingerprint check runs first; a missing card is then GPU_MISSING, not SPEC_CHANGED.
                GpuFingerprintCheck(),
                # right after the fingerprint: a re-anchor onto other cards of another model is undone here, before a
                # later check can fail the cycle and the re-anchor is saved without this decision (DAH-7001)
                SpecChangeCheck(),
                # DAH-4551: the reported UUIDs checked against each card's NVIDIA-signed identity (shadow by default).
                GpuAttestationIdentityCheck(),
                BannedProviderCheck(),
                # DAH-4547: after BannedProviderCheck, which leaves the kernel GPU list in ctx.state.
                HardwareIdentityCheck(),
                BannedGpuCheck(),
                # Reported GPU count and UUIDs against the kernel's list, which BannedProviderCheck
                # read above. Logs a verdict every cycle and fails the validation on a short
                # kernel list. Before the rented short-circuit, so rented and idle nodes are
                # judged alike.
                GpuKernelCountCheck(),
                # The host collection-parity sample reads the facts every check above settled; before
                # the rented halt, so a rented node is compared too.
                *_snapshot_shadow_checks(),
                # the GPU health sample, after the cycle's own NVML read and before the rented halt
                *_gpu_health_shadow_checks(),
                DuplicateExecutorCheck(),
                CollateralStatusCheck(),
                # DAH-4709: an idle node inside its provider maintenance window fails here, before the
                # ports, registry pull, download speed, VerifyX and rental probe; a rented one passes on to
                # TenantEnforcementCheck, which reads its pods first.
                ProviderMaintenanceCheck(),
                SshdBootstrapCheck(),
                # The security sample reads the sshd and account facts the checks above settled, and
                # the host key the SSH handshake presented, before the rented halt. Log-only.
                *_security_shadow_checks(),
                # Reap orphaned (non-rented) rental containers BEFORE the port checks.
                # A pod container that outlives its rental (e.g. BROKEN_BY_PROVIDER, which the
                # platform deliberately does not tear down) keeps binding the rental port range.
                # Cleaning it here frees those ports so PortConnectivityCheck can bind them this
                # cycle; otherwise PortCountCheck (fatal) halts the pipeline before the cleanup
                # that used to live in TenantEnforcementCheck ever runs -> executor stuck at 0.
                _STALE_CONTAINER_CLEANUP_SINGLETON,
                # DAH-2734: non-fatal gate on the load the PROVIDER puts on a listed machine.
                # Specs arithmetic, plus one read-only SSH reading when the load is above the
                # floor. AFTER the cleanup above: a pod Lium has just ended is our leftover to
                # remove, not a workload to bill the provider for.
                ProviderSideLoadCheck(),
                # DAH-2211 Phase 3.4(ii): orphan sweep for `lium-build-*`
                # image/scratch artifacts left behind by validator crashes or
                # aborted releases. Internally throttled to once-per-6h per
                # executor, so this is cheap to run every cycle. Singleton
                # instance so cadence state persists across `build_checks()`
                # calls.
                _CUSTOM_BUILD_ORPHAN_SWEEP_SINGLETON,
                # DAH-7041: the create refuses every rental on a host with an unusable kernel.pid_max; not listed then.
                # Fatal, so it runs after the stale container cleanup and every non-fatal check above: a halt here
                # must not leave an ended rental's container running on the host or skip one of them
                HostPidMaxCheck(),
                # the create refuses every rental on a lium-rentals network that is not an isolated bridge; same place
                RentalNetworkCheck(),
                PortConnectivityCheck(),
                PortCountCheck(),
                # Before the rented short-circuit; it leaves a rented node alone itself (no pull beside a
                # renter's pod).
                RegistryPullCheck(),
                # DAH-3420: download speed from inside a container, as a renter gets it. Leaves rented and
                # filler nodes alone itself; after PortConnectivityCheck, which settles sysbox_runtime.
                ContainerDownloadSpeedCheck(),
                # DAH-2313: require sysbox before an unrented executor is allowed on the network.
                # Runs after PortConnectivityCheck, which overwrites ctx.state.sysbox_runtime with
                # the authoritative probe result used for scoring (not the earlier scrape hint).
                SysboxRequiredCheck(),
                PidHostRequiredCheck(),
                DockerCpuCheck(),
                # The docker collection-parity sample reads the facts the checks above settled, right
                # after the docker CPU read and before the rented halt, so a rented node is compared
                # too. Log-only.
                *_docker_shadow_checks(),
                ExecutorImageCheck(),
                InspectorRentedCheck(),
                RentedPodResourcesCheck(),
                RentedPodStorageCheck(),
                # a critical pinned sshd into running pods; it writes into them, so never in the dry run
                StaticSshdPushCheck(),
                RentedPodNetworkCheck(),
                RentedPodOwnershipCheck(),
                # The network and rentals samples read the facts the checks above settled, before
                # the rented halt and before the throughput check starts a container beside the pod.
                *_network_shadow_checks(),
                *_rentals_shadow_checks(),
                # RentedThroughputCheck starts a container beside the renter's pod, so never in the dry run.
                RentedThroughputCheck(),
                # F-2121: every cycle, rented and idle; starts a container too, so never in the dry run either
                ContainerOutboundCheck(),
                # DAH-6241: a rented node never reaches the matmul; its stored GPU model verdict judges it
                GpuModelVerdictCheck(),
                TenantEnforcementCheck(egress_guard=_RENTAL_EGRESS_GUARD_RENTED),
                # DAH-4663: idle nodes only; resets a leftover clock lock or unlists the node
                GpuClockLockCheck(),
                GpuUsageCheck(),
                # A node rented since the cycle started halts here, before the GPU and network tests.
                RentedMidCycleCheck(),
                # DAH-5933: before VerifyX, which can take its whole 600 s on a slow download; after it, the
                # backend's probe was left 1 s and its client timeout read as an API error (ad2382f9, 21 Nov).
                # Needs only the verified ports, GPU details and rented data, all settled above.
                RentalVerificationCheck(),
                # the rental probe can take up to 300 s, and a rent can land meanwhile
                RentedMidCycleCheck(),
                # DAH-2834: one signed `liumd run` for the steps put in enforce; the two checks
                # below consume only a judged, passing answer. In enforce there is no SSH fallback.
                *_liumd_checks("enforce"),
                VerifyXCheck(),
                # DAH-4961: the listing's disk floor, judged on the figure VerifyX just published (idle nodes only)
                DiskSpaceCheck(),
                # again before the matmul: VerifyX takes minutes, and a rent can land meanwhile
                RentedMidCycleCheck(),
                CapabilityCheck(),
                # DAH-3035: the kernel-fault probe right after the matmul it complements — same idle,
                # capability-verified population, same filler skip. Flag-gated, shadow-first, off by default.
                GpuFaultProbeCheck(),
                # F-1599: a pinned-host-memory H2D/D2H round trip on every GPU (a TDX guest without GPU CC
                # passes the matmul but cannot DMA pinned memory). On by default, shadow (logged only) until enforcement is enabled.
                PinnedMemoryProbeCheck(),
                # DAH-4482: a node the rented health read flagged proves every card before it re-lists.
                # Rented nodes halted above, so this only runs unrented. Also the every-card load test a node owes
                # after a GPU dropout (GpuLossHoldCheck) before it re-lists.
                PostRentalGpuRecheckCheck(),
                # a sticky NVLink fault leaves every single-GPU check passing; NVLS cannot bind (23 Oct)
                NvlinkFaultCheck(),
                # DAH-2265 Plan 2: advisory, non-fatal — observes whether the executor has
                # the recommended default image pre-pulled (DOCKER_PULL no-op). Runs here,
                # after specs/gpu_model/driver are populated and the GPU is validated, on the
                # idle valid-executor population. No scoring impact; fails open on any error.
                CachedTemplateVerificationCheck(),
                # DAH-3436: rent the idle node from the validator once per interval, the way a renter
                # would (default image, probe key, verified ports), and prove sshd, the login and
                # `nvidia-smi -L`. Last before scoring: it needs the verified ports, the GPU list and
                # the rented/filler state every check above settled. Flag-gated, off by default.
                RentalProbeCheck(),
                # DAH-5320: the idle node's disk write with fsync, shadow only; last so it never takes the checks' time.
                IdleDiskWriteCheck(),
                # DAH-5462: VerifyX's second sample of a cold never-measured node, in whatever time the checks above left
                VerifyXColdRetryCheck(),
                # Shadow runs last, after every scored check, one sampled cycle in N; it only logs.
                *_liumd_checks("shadow"),
                ScoreCheck(),
                _RENTAL_EGRESS_GUARD_IDLE_READ,
                _RENTAL_EGRESS_GUARD_IDLE,
                SysboxUpgradeCheck(),
                FinalizeCheck(),
            ],
        )

    @staticmethod
    def takes_fast_path(
        first_pass: bool, executor_uuid: str, rented_data: RentedExecutorsResponse | None
    ) -> bool:
        """Whether this run gets build_fast_path_checks: the flag is on, it is a never-validated
        node's first pass (the express lane's; the wave passes first_pass=False), and the backend
        lists no pod and no filler on it — a node someone is using takes the serial list, so the
        rented halt and the filler skips happen before any GPU work exactly as today."""
        if not (first_pass and settings.VALIDATION_FAST_PATH_ENABLED):
            return False
        if rented_data is None:
            return False
        rented_executor = rented_data.executors.get(executor_uuid)
        if rented_executor is not None and rented_executor.pods:
            return False
        if rented_data.get_filler_containers(executor_uuid):
            return False
        return True

    @staticmethod
    def build_fast_path_checks() -> list[Check]:
        """The first-pass pipeline with the validation fast path on: every check of build_checks,
        each deciding exactly as there, in an order that waits less.

        - The host prerequisites (port connectivity, port count, registry pull, sysbox, pid, docker CPU) and the
          rental check run first, after `TenantEnforcementCheck` halted a rented node, so neither the liumd call
          nor VerifyX can spend the rental check's time (DAH-5933 review).
        - `LiumdVerifyCheck` runs alone next: its VerifyX challenge measures the node's network, so nothing else
          of ours may be pulling an image or copying a challenge while it does, and the consumers read its judged
          answer.
        - The GPU checks (matmul, fault probe, cached template) follow. `RentedSinceStartCheck` right after the matmul,
          and again right after the pinned-memory probe, halts a node whose customer pod either of them found started
          during the run, before any later GPU workload. Every check that re-reads the rentals mid-run is followed by
          the halt before the next GPU load.
        - VerifyX runs alone after them, its up to 600 s after the rental check instead of before it.
        - The rental probe, score and finalize follow as today.
        The checks run one after another, as in build_checks; a node that would fail there fails here too. A node
        that would fail two checks can report the other one first: the port checks run after the rented halt and
        VerifyX after the matmul.
        """
        return cast(
            list[Check],
            [
                # DAH-4629: first, before any fatal check, so every node reports its ssh logins, rented ones too
                SshdAuthLogCheck(),
                # F-31: before any check that can halt the cycle, so a pending stop is retried on every node, every cycle
                HalfStartedStopRetryCheck(),
                # DAH-5729: before any work on the node, the node must be the registering account's
                NodeAccountCheck(),
                # the scripts below run from a root-only directory under /root/app: a non-root login is refused first
                LoginUserCheck(),
                StartGPUMonitorCheck(),
                UploadFilesCheck(),
                MachineSpecScrapeCheck(),
                # DAH-6566: right after the scrape, before any fatal check: writes the needrestart guard on hosts set up
                # before 16 Nov, idle and rented alike, so apt never restarts sysbox-fs under running pods
                NeedrestartGuardCheck(),
                # DAH-6804: same place: installs the boot-time layer reset on idle Sysbox hosts without it
                SysboxLayerResetCheck(),
                # DAH-7354: then the runtime wrapper that shifts a failed start's layer back before each create
                SysboxRuntimeWrapperCheck(),
                RentedGpuDropCheck(),
                GpuLossHoldCheck(),
                GpuThermalThrottleCheck(),
                # a renter filling a node with no per-container disk limit fills the host (18 Oct): pure data, before the rented halt
                StorageLimitCheck(),
                # DAH-4961: a partly rented split node's disk per free split, pure data, before the rented halt
                SplitDiskCheck(),
                TdxHostCheck(),
                GpuCountCheck(),
                GpuModelValidCheck(),
                GpuVramPrecheck(),
                GraceHostArchCheck(),
                SpecFloorCheck(),
                DiskHealthCheck(),
                GpuMemoryHealthCheck(),
                CpuTruthCheck(),
                GpuPowerLimitCheck(),
                NvmlDigestCheck(),
                GpuFingerprintCheck(),
                # right after the fingerprint: a re-anchor onto other cards of another model is undone here, before a
                # later check can fail the cycle and the re-anchor is saved without this decision (DAH-7001)
                SpecChangeCheck(),
                # DAH-4551: the reported UUIDs checked against each card's NVIDIA-signed identity (shadow by default).
                GpuAttestationIdentityCheck(),
                BannedProviderCheck(),
                # DAH-4547: after BannedProviderCheck, which leaves the kernel GPU list in ctx.state.
                HardwareIdentityCheck(),
                BannedGpuCheck(),
                GpuKernelCountCheck(),
                # same place as in build_checks(): before the rented halt
                *_snapshot_shadow_checks(),
                *_gpu_health_shadow_checks(),
                DuplicateExecutorCheck(),
                CollateralStatusCheck(),
                ProviderMaintenanceCheck(),
                SshdBootstrapCheck(),
                # The security sample reads the sshd and account facts the checks above settled, and
                # the host key the SSH handshake presented, before the rented halt. Log-only.
                *_security_shadow_checks(),
                _STALE_CONTAINER_CLEANUP_SINGLETON,
                ProviderSideLoadCheck(),
                _CUSTOM_BUILD_ORPHAN_SWEEP_SINGLETON,
                # DAH-7041: same place as in build_checks(), after the stale container cleanup
                HostPidMaxCheck(),
                RentalNetworkCheck(),
                ExecutorImageCheck(),
                InspectorRentedCheck(),
                RentedPodResourcesCheck(),
                RentedPodStorageCheck(),
                # a critical pinned sshd into running pods; it writes into them, so never in the dry run
                StaticSshdPushCheck(),
                RentedPodNetworkCheck(),
                RentedPodOwnershipCheck(),
                # same place as in build_checks(): after the pod checks, before the rented halt
                *_network_shadow_checks(),
                *_rentals_shadow_checks(),
                # RentedThroughputCheck starts a container beside the renter's pod, so never in the dry run.
                RentedThroughputCheck(),
                # F-2121: every cycle, rented and idle; starts a container too, so never in the dry run either
                ContainerOutboundCheck(),
                # DAH-6241: a rented node never reaches the matmul; its stored GPU model verdict judges it
                GpuModelVerdictCheck(),
                TenantEnforcementCheck(egress_guard=_RENTAL_EGRESS_GUARD_RENTED),
                # DAH-4663: idle nodes only; resets a leftover clock lock or unlists the node
                GpuClockLockCheck(),
                GpuUsageCheck(),
                # DAH-5933 review: the host prerequisites and the rental check first, so neither the executor's
                # `POST /verify` nor VerifyX can spend the rental check's time
                PortConnectivityCheck(),
                PortCountCheck(),
                # a customer pod PortCountCheck's rental re-read found is handled before the executor's POST /verify
                RentedSinceStartCheck(
                    TenantEnforcementCheck(egress_guard=_RENTAL_EGRESS_GUARD_RENTED)
                ),
                RegistryPullCheck(),
                ContainerDownloadSpeedCheck(),
                SysboxRequiredCheck(),
                PidHostRequiredCheck(),
                DockerCpuCheck(),
                # same place as in build_checks(): before the rented halt
                *_docker_shadow_checks(),
                RentalVerificationCheck(),
                # A renter's create since the cycle started halts the run before each GPU workload.
                RentedMidCycleCheck(),
                # one signed run, alone, so no traffic of ours shares the network it measures
                *_liumd_checks("enforce"),
                RentedMidCycleCheck(),
                CapabilityCheck(),
                # a customer pod CapabilityCheck found started during the run is handled right here, before the next
                # GPU workload (fault, pinned-memory and NVLink probes, VerifyX) runs beside it (stand check at c795850)
                RentedSinceStartCheck(
                    TenantEnforcementCheck(egress_guard=_RENTAL_EGRESS_GUARD_RENTED)
                ),
                GpuFaultProbeCheck(),
                PinnedMemoryProbeCheck(),
                # the pinned-memory probe's hung copy re-reads the rentals too, and puts a customer pod it finds in the
                # snapshot: halted here, before the NVLink probe or VerifyX loads the GPUs beside it
                RentedSinceStartCheck(
                    TenantEnforcementCheck(egress_guard=_RENTAL_EGRESS_GUARD_RENTED)
                ),
                PostRentalGpuRecheckCheck(),
                NvlinkFaultCheck(),
                CachedTemplateVerificationCheck(),
                RentedMidCycleCheck(),
                VerifyXCheck(),
                DiskSpaceCheck(),
                RentalProbeCheck(),
                # DAH-5320: the idle node's disk write with fsync, shadow only; last so it never takes the checks' time.
                IdleDiskWriteCheck(),
                # DAH-5462: VerifyX's second sample of a cold never-measured node, in whatever time the checks above left
                VerifyXColdRetryCheck(),
                # Shadow runs last, after every scored check, one sampled cycle in N; it only logs.
                *_liumd_checks("shadow"),
                ScoreCheck(),
                _RENTAL_EGRESS_GUARD_IDLE_READ,
                _RENTAL_EGRESS_GUARD_IDLE,
                SysboxUpgradeCheck(),
                FinalizeCheck(),
            ],
        )

    @staticmethod
    def build_dry_run_checks() -> list[Check]:
        """Build a dry run validation pipeline that excludes state-changing checks.

        This pipeline skips checks that would modify executor state or interfere with
        production operations:
        - StartGPUMonitorCheck: Would start processes on the executor
        - VerifyXCheck: Would use GPU to run some tests and interfere with prod validation


        Returns:
            Ordered list of validation checks safe for dry run mode
        """
        return cast(
            list[Check],
            [
                # as in build_checks(): the scrape below runs from a root-only directory, so a non-root login is refused first
                LoginUserCheck(),
                # StartGPUMonitorCheck(),  # SKIP: Starts processes on executor
                UploadFilesCheck(),
                MachineSpecScrapeCheck(),
                # DAH-6566: same place as in build_checks(); under DRY_RUN it reports and writes nothing
                NeedrestartGuardCheck(write=False),
                # DAH-6804: same place as in build_checks(); under DRY_RUN it reports and installs nothing
                SysboxLayerResetCheck(write=False),
                SysboxRuntimeWrapperCheck(write=False),
                # RentedGpuDropCheck: same place as in build_checks(); under DRY_RUN it logs and posts nothing.
                RentedGpuDropCheck(),
                # DAH-4457: same place as in build_checks(); under DRY_RUN it reads the hold and writes none.
                GpuLossHoldCheck(),
                # ticket-0492: pure data, same place as in build_checks().
                GpuThermalThrottleCheck(),
                # a renter filling a node with no per-container disk limit fills the host (18 Oct): pure data, before the rented halt
                StorageLimitCheck(),
                # DAH-4961: a partly rented split node's disk per free split, pure data, before the rented halt
                SplitDiskCheck(),
                # DAH-3484: before the rented halt, same as build_checks().
                TdxHostCheck(),
                # DAH-7041: one read-only cat; the dry run has no stale container cleanup to run first
                HostPidMaxCheck(),
                # one read-only docker network inspect
                RentalNetworkCheck(),
                GpuCountCheck(),
                GpuModelValidCheck(),
                GpuVramPrecheck(),
                GraceHostArchCheck(),
                SpecFloorCheck(),
                # DAH-2928: pure-data report on specs.disk_health, same place as in build_checks.
                DiskHealthCheck(),
                # one NVML read, no CUDA: safe in dry run, and a broken card is not rented out
                GpuMemoryHealthCheck(),
                # DAH-2671 item 2a: read-only SSH corroboration, safe in dry run (mutates nothing).
                CpuTruthCheck(),
                # DAH-2734: specs arithmetic plus a read-only SSH reading — safe in dry run.
                ProviderSideLoadCheck(),
                # DAH-4564: read-only docker inspect + /proc read — safe in dry run.
                RentedPodResourcesCheck(),
                RentedPodStorageCheck(),
                RentedPodNetworkCheck(),
                RentedPodOwnershipCheck(),
                # restore_stale_caps=False: dry run must not run nvidia-smi -pl on the executor or
                # consume the shared gpu_power_restore:* records the production pipeline relies on.
                GpuPowerLimitCheck(restore_stale_caps=False),
                NvmlDigestCheck(dry_run=True),
                # DAH-3457: the UUID set is the node's identity and model:count is derived from it, so the
                # fingerprint check runs first; a missing card is then GPU_MISSING, not SPEC_CHANGED.
                GpuFingerprintCheck(),
                # right after the fingerprint: a re-anchor onto other cards of another model is undone here, before a
                # later check can fail the cycle and the re-anchor is saved without this decision (DAH-7001)
                SpecChangeCheck(),
                # DAH-4551: the reported UUIDs checked against each card's NVIDIA-signed identity (shadow by default).
                GpuAttestationIdentityCheck(),
                BannedProviderCheck(),
                # DAH-4547: after BannedProviderCheck, which leaves the kernel GPU list in ctx.state.
                HardwareIdentityCheck(),
                BannedGpuCheck(),
                GpuKernelCountCheck(),
                DuplicateExecutorCheck(),
                CollateralStatusCheck(),
                SshdBootstrapCheck(remove_fillers=False),  # removes no filler on a dry run
                # StaleContainerCleanupCheck(),  # SKIP: removes containers on the executor
                PortConnectivityCheck(),
                PortCountCheck(),
                # RegistryPullCheck left out: it removes and pulls an image on the executor.
                # ContainerDownloadSpeedCheck left out: it starts a container on the executor.
                # DAH-2313: require sysbox before an unrented executor is allowed on the network.
                # Runs after PortConnectivityCheck, which overwrites ctx.state.sysbox_runtime with
                # the authoritative probe result used for scoring (not the earlier scrape hint).
                SysboxRequiredCheck(),
                PidHostRequiredCheck(),
                DockerCpuCheck(),
                ExecutorImageCheck(),
                # recover_stale_pods=False: dry run still reports a pod as down, but must not rmdir
                # a stale mountpoint on the host or start a customer's container (DAH-2306).
                # DAH-6241: a rented node never reaches the matmul; its stored GPU model verdict judges it
                GpuModelVerdictCheck(),
                TenantEnforcementCheck(recover_stale_pods=False),
                # dry_run=True: reports a ghost GPU but runs no pkill + nvidia-smi reset on the
                # executor and leaves the shared wedge timers the production pipeline relies on.
                GpuUsageCheck(dry_run=True),
                # VerifyXCheck(),
                CapabilityCheck(),
                GpuFaultProbeCheck(),
                PinnedMemoryProbeCheck(),
                PostRentalGpuRecheckCheck(),
                NvlinkFaultCheck(),
                RentalVerificationCheck(),
                # RentalProbeCheck(),  # SKIP: creates and removes a container on the executor
                ScoreCheck(),
                FinalizeCheck(),
            ],
        )

    def build_pipeline(
        self,
        checks: list[Check],
        reconnect: Callable[[], Awaitable[asyncssh.SSHClientConnection]] | None = None,
    ) -> Pipeline:
        """Build a pipeline with the given checks.

        Args:
            checks: List of validation checks
            reconnect: opens a fresh session to the node when the open one drops mid-check

        Returns:
            Configured Pipeline ready to run
        """
        return Pipeline(
            checks, sink=LoggerSink(logger, tracker=self.status_tracker), reconnect=reconnect
        )
