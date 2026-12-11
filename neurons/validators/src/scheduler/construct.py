from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import bittensor

from clients.backend_client import BackendClient
from clients.subtensor_client import SubtensorClient
from core.config import settings, shared_client
from daos.scheduler_check_state import SchedulerCheckStateDao
from scheduler.backend_data_source import RefreshedBackendDataSource
from scheduler.checks.upload_files import UploadFilesCheck
from scheduler.commands.cycle_preparation import ReadCyclePreparation
from scheduler.checks.banned_gpu import BannedGpuCheck
from scheduler.checks.banned_provider import BannedProviderCheck
from scheduler.checks.base import Check, Family
from scheduler.checks.collateral_status import CollateralStatusCheck
from scheduler.checks.container_network import ContainerDownloadSpeedCheck, ContainerOutboundCheck
from scheduler.checks.cpu_truth import CpuTruthCheck
from scheduler.checks.disk_health import DiskHealthCheck
from scheduler.checks.disk_pressure import DiskPressureCheck, IdleDiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.checks.duplicate_executor import DuplicateExecutorCheck
from scheduler.checks.docker_cpu import DockerCpuCheck
from scheduler.checks.executor_image import ExecutorImageCheck
from scheduler.checks.gpu_attestation_identity import GpuAttestationIdentityCheck
from scheduler.checks.gpu_clock_lock import GpuClockLockCheck
from scheduler.checks.gpu_monitor import StartGPUMonitorCheck
from scheduler.checks.gpu_count import GpuCountCheck
from scheduler.checks.gpu_fingerprint import GpuFingerprintCheck
from scheduler.checks.gpu_fault import GpuFaultCheck
from scheduler.checks.gpu_kernel_count import GpuKernelCountCheck
from scheduler.checks.gpu_loss_hold import GpuLossHoldCheck
from scheduler.checks.gpu_memory_health import GpuMemoryHealthCheck
from scheduler.checks.gpu_model_measured import GpuModelMeasuredCheck
from scheduler.checks.gpu_model_valid import GpuModelValidCheck
from scheduler.checks.gpu_power_limit import GpuPowerLimitCheck
from scheduler.checks.gpu_thermal_throttle import GpuThermalThrottleCheck
from scheduler.checks.gpu_usage import GpuUsageCheck
from scheduler.checks.gpu_vram import GpuVramCheck
from scheduler.checks.gpu_work_proof import GpuWorkProofCheck
from scheduler.checks.grace_host_arch import GraceHostArchCheck
from scheduler.checks.hardware_identity import HardwareIdentityCheck
from scheduler.checks.custom_build_orphans import CustomBuildOrphanSweepCheck
from scheduler.checks.half_started_stops import HalfStartedStopRetryCheck
from scheduler.checks.host_pid_max import HostPidMaxCheck
from scheduler.checks.idle_disk_write import IdleDiskWriteCheck
from scheduler.checks.local_verify import LocalVerifyCheck
from scheduler.checks.login_user import LoginUserCheck
from scheduler.checks.machine_load import MachineLoadCheck
from scheduler.checks.needrestart_guard import NeedrestartGuardCheck
from scheduler.checks.nvlink_fault import NvlinkFaultCheck
from scheduler.checks.nvml_digest import NvmlDigestCheck
from scheduler.checks.pid_host_required import PidHostRequiredCheck
from scheduler.checks.pinned_memory import PinnedMemoryCheck
from scheduler.checks.ports import PortsCheck
from scheduler.checks.post_rental_gpu_recheck import PostRentalGpuRecheckCheck
from scheduler.checks.provider_maintenance import ProviderMaintenanceCheck
from scheduler.checks.registry_pull import RegistryPullCheck
from scheduler.checks.rental_egress import RentalEgressGuardCheck
from scheduler.checks.rental_network import RentalNetworkCheck
from scheduler.checks.rental_probe import RentalProbeCheck
from scheduler.checks.rental_verification import RentalVerificationCheck
from scheduler.checks.rented_gpu_inventory import RentedGpuInventoryCheck
from scheduler.checks.rented_pod_network import RentedPodNetworkCheck
from scheduler.checks.rented_pod_ownership import RentedPodOwnershipCheck
from scheduler.checks.rented_pod_proc_filesystem import RentedPodProcFilesystemCheck
from scheduler.checks.rented_pod_resources import RentedPodResourcesCheck
from scheduler.checks.rented_pod_ssh import RentedPodSshCheck
from scheduler.checks.rented_pod_storage import RentedPodStorageCheck
from scheduler.checks.spec_change import SpecChangeCheck
from scheduler.checks.spec_floor import SpecFloorCheck
from scheduler.checks.split_disk import SplitDiskCheck
from scheduler.checks.storage_limit import StorageLimitCheck
from scheduler.checks.sysbox_runtime import SysboxRuntimeCheck
from scheduler.checks.sshd_auth_log import SshdAuthLogCheck
from scheduler.checks.sshd_bootstrap import SshdBootstrapCheck
from scheduler.checks.stale_container_cleanup import StaleContainerCleanupCheck
from scheduler.checks.sysbox_installation import SysboxLayerResetCheck, SysboxRuntimeWrapperCheck, SysboxUpgradeCheck
from scheduler.checks.tenant_enforcement import TenantEnforcementCheck
from scheduler.checks.tdx_host import TdxHostCheck
from scheduler.checks.template_cache import CachedTemplateVerificationCheck
from scheduler.checks.verifyx import VerifyXCheck
from scheduler.command_runner import CommandRunner
from scheduler.core import Scheduler
from scheduler.decision_publisher import BackendDecisionPublisher
from scheduler.liumd_node_command_client import LiumdNodeCommandClient
from scheduler.node_source import MinerNodeSource
from scheduler.refreshed_storage import RefreshedStorage
from services.matrix_validation_service import ValidationService
from services.local_verify_client import LocalVerifyClient
from services.miner_service import MinerService
from services.verifyx_validation_service import VerifyXValidationService

SECONDS_PER_HOUR = 3600


if TYPE_CHECKING:
    from core.express_lane import CycleInputs


def construct_scheduler(
    *,
    backend_client: BackendClient,
    miner_service: MinerService,
    subtensor_client: SubtensorClient,
    keypair: bittensor.Keypair,
    cycle_inputs: Callable[[], CycleInputs | None] = lambda: None,
) -> Scheduler:
    preparation = ReadCyclePreparation(cycle_inputs) if settings.VALIDATION_COMPARISON_ENABLED else None
    checks: list[Check] = [
        RentedPodSshCheck(),
        DiskSpaceCheck(),
        DiskPressureCheck(),
        RegistryPullCheck(),
        GpuCountCheck(),
        GpuVramCheck(),
        GraceHostArchCheck(),
        DiskHealthCheck(),
        SpecFloorCheck(),
        GpuModelValidCheck(),
        CpuTruthCheck(),
        GpuThermalThrottleCheck(),
        SysboxRuntimeCheck(),
        StorageLimitCheck(),
        NvmlDigestCheck(shared_config_client=shared_client),
        LoginUserCheck(),
        HostPidMaxCheck(),
        RentalNetworkCheck(),
        DockerCpuCheck(),
        PidHostRequiredCheck(include_rented=preparation is not None),
        ProviderMaintenanceCheck(),
        RentedPodResourcesCheck(),
        RentedPodProcFilesystemCheck(),
        RentedPodStorageCheck(),
        RentedPodOwnershipCheck(),
        TdxHostCheck(),
        SplitDiskCheck(),
        ExecutorImageCheck(preparation),
        CollateralStatusCheck(),
        PortsCheck(),
        NeedrestartGuardCheck(),
        GpuKernelCountCheck(),
        BannedGpuCheck(),
        BannedProviderCheck(),
        HardwareIdentityCheck(),
        GpuMemoryHealthCheck(),
    ]
    if preparation is not None:
        checks = [check for check in checks if isinstance(check, (
            TdxHostCheck, SplitDiskCheck, GpuCountCheck, ExecutorImageCheck, CollateralStatusCheck,
            GpuVramCheck, GraceHostArchCheck, DiskHealthCheck, SpecFloorCheck, GpuModelValidCheck,
            CpuTruthCheck, GpuThermalThrottleCheck, NvmlDigestCheck, PidHostRequiredCheck,
            ProviderMaintenanceCheck, DiskSpaceCheck, GpuKernelCountCheck, BannedGpuCheck,
            BannedProviderCheck, HardwareIdentityCheck, GpuMemoryHealthCheck, RentedPodResourcesCheck,
            LoginUserCheck, HostPidMaxCheck, RentalNetworkCheck, DockerCpuCheck, RentedPodSshCheck,
            RentedPodProcFilesystemCheck, RentedPodStorageCheck, RentedPodOwnershipCheck,
        ))]
        checks.extend((UploadFilesCheck(preparation), DuplicateExecutorCheck(miner_service.redis_service), GpuFingerprintCheck(miner_service.redis_service),
                       SpecChangeCheck(miner_service.redis_service), RentedGpuInventoryCheck(miner_service.redis_service),
                       GpuClockLockCheck(miner_service.redis_service), GpuPowerLimitCheck(miner_service.redis_service), RentedPodNetworkCheck(),
                       PostRentalGpuRecheckCheck(miner_service.redis_service), GpuUsageCheck(miner_service.redis_service),
                       MachineLoadCheck(), SysboxLayerResetCheck(), SysboxRuntimeWrapperCheck(), GpuLossHoldCheck(miner_service.redis_service),
                       CachedTemplateVerificationCheck(backend_client), RentalVerificationCheck(), SysboxUpgradeCheck(),
                       HalfStartedStopRetryCheck(miner_service.redis_service), SshdAuthLogCheck(), TenantEnforcementCheck(), StaleContainerCleanupCheck(), RentalEgressGuardCheck(), StartGPUMonitorCheck(), RentalProbeCheck(),
                       CustomBuildOrphanSweepCheck(miner_service.redis_service), SshdBootstrapCheck(miner_service.redis_service)))
        checks.append(LocalVerifyCheck(LocalVerifyClient(keypair, timeout_s=settings.LOCAL_VERIFY_TIMEOUT_SECONDS,
                                                       connect_timeout_s=settings.LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS)))
        if settings.SCHEDULER_GPU_CHECKS_ENABLED:
            checks.extend((IdleDiskPressureCheck(), SysboxRuntimeCheck(), StorageLimitCheck(), RegistryPullCheck()))
            if settings.IDLE_DISK_WRITE_CHECK_ENABLED:
                checks.append(IdleDiskWriteCheck())
            if settings.NO_OUTBOUND_INTERNET_CHECK_ENABLED:
                checks.append(ContainerOutboundCheck())
            if settings.CONTAINER_DOWNLOAD_SPEED_CHECK_ENABLED:
                checks.append(ContainerDownloadSpeedCheck())
    if settings.SCHEDULER_GPU_CHECKS_ENABLED:
        # the services load the validator's native libraries, so they are built only when the checks run
        validation_service = ValidationService()
        checks.append(GpuWorkProofCheck(validation_service=validation_service))
        checks.append(GpuModelMeasuredCheck(validation_service=validation_service))
        checks.append(VerifyXCheck(verifyx_validation_service=VerifyXValidationService()))
        checks.append(GpuFaultCheck())
        checks.append(NvlinkFaultCheck())
        checks.append(PinnedMemoryCheck())
        if settings.VALIDATION_COMPARISON_ENABLED:
            checks.append(GpuAttestationIdentityCheck())
            # Start the listeners after other node commands so their lifetime covers the external read.
            checks.append(PortsCheck())
    backend_data_source = RefreshedBackendDataSource(
        backend_client=backend_client, refresh_seconds=settings.SCHEDULER_SOURCE_REFRESH_SECONDS
    )
    command_runner = CommandRunner(
        node_command_client=LiumdNodeCommandClient(
            miner_service=miner_service, subtensor_client=subtensor_client, keypair=keypair
        )
    )
    decision_publisher = BackendDecisionPublisher(backend_client)
    storage = RefreshedStorage(
        redis_service=miner_service.redis_service,
        node_source=MinerNodeSource(
            subtensor_client=subtensor_client,
            miner_service=miner_service,
            backend_data_source=backend_data_source,
            refresh_seconds=settings.SCHEDULER_SOURCE_REFRESH_SECONDS,
        ),
        backend_data_source=backend_data_source,
        command_runner=command_runner,
        decision_publisher=decision_publisher,
    )
    return Scheduler(
        checks=checks,
        storage=storage,
        check_table=SchedulerCheckStateDao(checks),
        command_runner=command_runner,
        decision_publisher=decision_publisher,
        period_seconds_by_family={
            Family.POD_WATCH: settings.SCHEDULER_POD_WATCH_PERIOD_SECONDS,
            Family.READS: settings.SCHEDULER_READS_PERIOD_SECONDS,
            Family.HOST_CONFIG: settings.SCHEDULER_HOST_CONFIG_PERIOD_SECONDS,
            Family.PORTS: settings.SCHEDULER_PORTS_PERIOD_SECONDS,
            Family.HOST_UPKEEP: settings.SCHEDULER_HOST_UPKEEP_PERIOD_SECONDS,
            Family.GPU: settings.SCHEDULER_GPU_PERIOD_SECONDS,
            Family.NETWORK: settings.REGISTRY_PULL_PROBE_INTERVAL_HOURS * SECONDS_PER_HOUR,
        },
        task_timeout_seconds=settings.SCHEDULER_TASK_TIMEOUT_SECONDS,
        cycle_identity=preparation.cycle_identity if preparation is not None else None,
    )
