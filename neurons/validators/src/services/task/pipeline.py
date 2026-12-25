import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

import asyncssh
import redis.exceptions
from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel, Field

from clients.backend_client import BackendClient
from core.utils import _m
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from protocol.vc_protocol.validator_requests import PodContainerState
from services.container_cleanup import ContainerCleanup
from services.executor_connectivity.models import DindLogCause
from services.executor_connectivity_service import ExecutorConnectivityService
from services.executor_image_policy import ExecutorImageReport, ExpectedImageSnapshot
from services.file_encrypt_service import ScrapeBinaryBuild
from services.inspector_validation_service import InspectorValidationService
from services.interactive_shell_service import InteractiveShellService
from services.matrix_validation_service import ValidationResult, ValidationService
from services.redis_service import RedisService, gpu_uuid_keys_of_spec
from services.ssh_service import SSHService
from services.verifyx_validation_service import VerifyXResponse, VerifyXValidationService

from .availability import REASONS_THAT_HIDE_AT_ONCE, REASONS_THAT_KEEP_STORED, AvailabilityErrorCode
from .check_schedule import Measurement, NodeStates
from .messages import (
    HostKtlsBlockMessages,
    LoginUserMessages,
    NodeAccountMessages,
    RentalVerificationMessages,
    TenantEnforcementMessages,
    render_message,
)
from .models import ValidationEvent
from .runner import SSHCommandResult, SSHCommandRunner

if TYPE_CHECKING:
    from .check_runner import CheckRunner

logger = logging.getLogger(__name__)


@runtime_checkable
class PodRecoverer(Protocol):
    # The slice of DockerService the rented-machine check and the rental probe need. Declared here
    # because docker_service imports this package, so naming the class itself would be an import
    # cycle — and Context is a pydantic model, so a TYPE_CHECKING-only name would leave it
    # unbuildable and every validation cycle would raise instead of running.

    # DAH-3436: the rental probe rents the node through the same two entry points a renter's pod
    # takes (miner_service hands the backend's requests to these), so there is one start path and
    # one teardown path to keep correct. `private_key` is the Fernet-encrypted key as the backend
    # sends it; both decrypt it themselves. `beside_fillers`: the probe's create on a node running
    # a filler, which leaves the filler and its GPU power cap alone.
    async def create_container(
        self,
        payload: Any,
        executor_info: ExecutorSSHInfo,
        keypair: Any,
        private_key: str,
        *,
        beside_fillers: bool = False,
    ) -> Any: ...

    async def delete_container(
        self,
        payload: Any,
        executor_info: ExecutorSSHInfo,
        keypair: Any,
        private_key: str,
    ) -> Any: ...

    async def recover_pod_after_stale_vloopback_mount(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        private_key: str,
        container_name: str,
        pod_id: str,
        container_error: str | None,
        default_extra: dict[str, Any],
        recorded_id: str | None = None,
    ) -> bool: ...

    async def recover_parked_pod_container(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        private_key: str,
        container_name: str,
        pod_id: str,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        stopped_by_recovery: bool = False,
        recorded_id: str | None = None,
    ) -> bool: ...

    async def encrypted_volume_mount_missing(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        plaintext_path: str | None,
    ) -> bool: ...

    async def restore_volume_mount_of_running_container(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        container_name: str,
        pod_id: str,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        container_id: str | None = None,
    ) -> bool: ...

    async def unmounted_stop_outcome(self, pod_id: str) -> str | None: ...

    async def retry_pending_half_started_stops(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        default_extra: dict[str, Any],
    ) -> None: ...

    async def forget_recovery_stop(self, pod_id: str) -> None: ...

    async def recovery_stop_pending(self, pod_id: str) -> bool: ...


@dataclass(frozen=True)
class ContextServices:
    ssh: SSHService
    redis: RedisService
    validation: ValidationService
    verifyx: VerifyXValidationService
    inspector: InspectorValidationService
    connectivity: ExecutorConnectivityService
    shell: InteractiveShellService
    score_calculator: Callable[[str, bool, bool, str, bool, int], tuple[float, float, str]]
    backend: BackendClient
    container_cleanup: ContainerCleanup
    pod_recovery: PodRecoverer
    node_states: NodeStates


@dataclass(frozen=True)
class ContextConfig:
    compute_rest_app_url: str
    machine_scrape_filename: str
    machine_scrape_timeout: int
    obfuscation_keys: Any
    # DAH-2380: per-cycle snapshot of default cache-template image_ref -> bare digest,
    # fetched from Docker Hub at job-cycle start. Empty => digest check skips (fail-open).
    default_docker_image_digests: dict[str, str]
    executor_image_snapshot: ExpectedImageSnapshot | None = None
    validator_keypair: Any | None = None
    max_gpu_count: int | None = None
    gpu_model_rates: dict[str, Any] | None = None
    nvml_digest_map: dict[str, str] | None = None
    # Driver versions already confirmed as spoofs (DAH-2451). The nvml_digest check
    # rejects these without re-reporting them to the backend for verification.
    nvml_invalid_drivers: list[str] | None = None
    port_private_key: str | None = None
    port_public_key: str | None = None
    job_batch_id: str | None = None
    # DAH-2794: obfuscated scrape source, piped to the executor's interpreter over stdin.
    # None => the legacy path, where the scrape is a binary uploaded by UploadFilesCheck.
    machine_scrape_source: str | None = None
    # DAH-5899: builds the cycle's binary on the first stdin failure; None => it is already built
    machine_scrape_binary_build: ScrapeBinaryBuild | None = None
    # DAH-3011: True only for a never-validated executor's first, unscored verification
    # (set in PipelineFactory.build_context). The capability
    # matmul and VerifyX right-size their probes and the bandwidth gate is deferred to the first
    # scored cycle; every other check is the same.
    first_pass: bool = False


@dataclass(frozen=True)
class MemoryHealthRead:
    """One NVML-only memory read (gpu_memory_health.read_memory_health): the SSH run and its report."""

    run: SSHCommandResult
    report: dict[str, Any]


@dataclass(frozen=True)
class ContextState:
    upload_local_dir: str | None = None
    upload_remote_dir: str | None = None
    remote_dir: str | None = None
    specs: dict[str, Any] = field(default_factory=dict)
    gpu_model: str | None = None
    gpu_count: int | None = None
    gpu_details: list[dict] = field(default_factory=list)
    gpu_processes: list[dict] = field(default_factory=list)
    sysbox_runtime: bool = False
    supports_gpu_splitting: bool = False
    gpu_splitting_min_count: int | None = None
    gpu_model_count: str | None = None
    gpu_uuids: str | None = None
    # DAH-2662: GPU UUIDs as the kernel reports them (/proc/driver/nvidia), read by BannedProviderCheck;
    # None = unreadable or not read; `kernel_gpu_uuids_read_attempted` tells the two apart so a failed read is
    # attempted once per cycle. Bans match against these too.
    kernel_gpu_uuids: list[str] | None = None
    kernel_gpu_uuids_read_attempted: bool = False
    # the list above is None because the validator's own read failed (SSH, timeout), not the node's
    kernel_gpu_read_failed: bool = False
    # mounts that are not procfs at or under /proc/driver/nvidia/gpus ("<mount point> <fstype>");
    # non-empty = the kernel list above was withheld because it was read through them
    kernel_gpu_foreign_mounts: list[str] = field(default_factory=list)
    # which view the list above came from: "host_pid1_root" or "container" (DAH-7076)
    kernel_gpu_view_source: str = "container"
    # with the host's list: the container view's own list and foreign mounts (a stale bind after a reset);
    # the mounts are evidence only, a short container list still fails a short host list
    container_kernel_gpu_uuids: list[str] | None = None
    container_kernel_gpu_foreign_mounts: list[str] = field(default_factory=list)
    # with the host's list: the same read's list of every card on the host (a shared host has other executors' cards);
    # the subset-container check (DAH-6273) and the identity evidence use it, never the bans or specs
    host_all_kernel_gpu_uuids: list[str] | None = None
    # the same read's per-card facts for the scrape's gpu_identity block; None = unreadable/not read
    kernel_gpu_minors: dict[str, int] | None = None
    kernel_gpu_pcis: dict[str, str] | None = None
    # the machine scrape's gpu_identity block (liumd), kept for HardwareIdentityCheck; None when
    # the document carried none (an older liumd)
    gpu_identity: dict | None = None
    verified_port_count: int = 0
    # verified_port_count is out of the ports probed this cycle (at most BATCH_PORT_VERIFICATION_SIZE,
    # the lowest free ones), never the declared range: declared - probed were not probed at all,
    # probed - verified were probed and did not answer. None until PortConnectivityCheck runs;
    # declared_port_count also stays None when the declared range or mappings could not be parsed.
    probed_port_count: int | None = None
    declared_port_count: int | None = None
    # DAH-2991: orphaned rental containers the stale cleanup could not remove this cycle; they still
    # hold their published ports, so PortCountCheck names them in INSUFFICIENT_PORTS.
    orphaned_containers: list[str] = field(default_factory=list)
    # DAH-3436: the (internal, external) pairs PortConnectivityCheck proved reachable this cycle.
    # `specs["verified_ports"]` keeps only the external side for the backend; the rental probe
    # needs both to hand create_container the ports as the backend would.
    verified_port_pairs: list[tuple[int, int]] = field(default_factory=list)
    # DAH-5244: this cycle's verified ports and sysbox were republished from the last completed check's memory,
    # not measured; a consumer that keeps "last good ports" must not store them as fresh.
    port_check_deferred: bool = False
    # DAH-7833: why it was deferred ("disk_pressure" or "no_test_container"), so the withheld verdict and the rental
    # probe's skip name the same cause as the port check's own event
    port_check_deferred_cause: str = "disk_pressure"
    # False once RentalNetworkCheck reads a lium-rentals network the create refuses; the rental probe then skips its create
    rental_network_usable: bool = True
    # VerifyXCheck skipped its run for a standing rental-probe failure; RentalProbeCheck then never passes the cycle
    verifyx_skipped_for_standing_probe_failure: bool = False
    # CapabilityCheck has no all-cards work proof of every card this cycle (skipped, or deferred without a valid last
    # pass); RentalProbeCheck then never passes the cycle, so the node is not offered until its cards prove themselves
    allcards_not_proven: bool = False
    # DAH-5981: the error of this cycle's port probe when the SSH connection dropped mid-probe; None otherwise.
    # PortCountCheck then reports the lost connection, not a port shortfall it never measured.
    port_probe_connection_lost: str | None = None
    # DAH-2856: why the DinD probe's container never answered on sshd this cycle (a code and plain
    # words), read from the container's logs; DAH-3634: or why `docker run` refused it (the NVIDIA
    # hook, from docker's stderr). None when the probe passed or the cause is unknown.
    # SysboxRequiredCheck puts it into the SYSBOX_REQUIRED_MISSING event instead of "install sysbox",
    # and emits the NVIDIA_* reason code in place of SYSBOX_REQUIRED_MISSING for an NVIDIA_* cause,
    # DIND_PROBE_UNREACHABLE for DIND_SSHD_NOT_READY (DAH-5844).
    dind_probe_error: DindLogCause | None = None
    # the outside prober could not reach the ports: our filler's ports are behind the same firewall
    externally_unreachable: bool = False
    # DAH-5651: this cycle's DinD test container was started on the host and never answered, so the host's
    # container runtime is failing; reaches the backend as ExecutorSpecRequest.host_runtime_fault
    host_runtime_fault: bool = False
    # a rented node whose scrape saw sysbox-fs or sysbox-mgr down while `sysbox_runtime` keeps its last verified value;
    # reaches the backend as ExecutorSpecRequest.sysbox_daemon_down, never as host_runtime_fault
    sysbox_daemon_down: bool = False
    # the rented pods this cycle's pod checks judged, by pod id, each with its host-side fault codes ([] = clean);
    # None = no check judged a pod. Reaches the backend as ExecutorSpecRequest.rented_pod_faults
    rented_pod_faults: dict[str, list[str]] | None = None
    # DAH-7358: a rented node's check failures this cycle (fatal by default, `fatal=False` this run), in check order.
    # Reaches the backend as ExecutorSpecRequest.rental_held_failures
    rental_held_failures: list[ValidationEvent] = field(default_factory=list)
    # this cycle's outside reading was "blocked" (already recorded): a re-probe in the same cycle never adds a miss
    external_probe_blocked: bool = False
    # DAH-3338: per rented pod, the container state this cycle saw (TenantEnforcementCheck) and
    # the orphans the stale cleanup reaped (StaleContainerCleanupCheck). Reaches the backend as
    # ExecutorSpecRequest.pod_states.
    pod_states: list[PodContainerState] = field(default_factory=list)
    rented_data: RentedExecutorsResponse | None = None
    memory_health: MemoryHealthRead | None = None
    gpu_metrics: dict | None = None
    inspector_event: dict | None = None
    # DAH-2265 Plan 2: advisory result of the cached-template verification check.
    # True/False once measured; None = not measured this cycle (skipped/fail-open).
    # ResultHandler publishes it into executor.specs when not None.
    recommended_image_cached: bool | None = None
    # DAH-2265 digest: advisory digest-match for the recommended image. True = local
    # RepoDigest matches the backend's published manifest digest; False = differs (node
    # serves STALE content under an unchanged tag); None = not compared this cycle
    # (not cached / no backend digest / unreadable RepoDigest — strict fail-open).
    recommended_image_digest_match: bool | None = None
    # the cached-template check passed this cycle only because the node's executor has not yet had its pre-pull of a
    # new recommended image (UPDATE_PENDING): RentalProbeCheck skips, as its probe needs the current image
    recommended_image_update_pending: bool = False
    executor_image_report: ExecutorImageReport | None = None
    # The liumd transport's judged results for this cycle. None = not attempted; the capability
    # and VerifyX checks consume a result when present and run over SSH otherwise.
    liumd_matmul: ValidationResult | None = None
    liumd_verifyx: VerifyXResponse | None = None
    # DAH-5462: VerifyX's cold first sample, re-measured by VerifyXColdRetryCheck just before scoring
    verifyx_cold_retry: Any = None


class CheckResult(BaseModel):
    # what a pass measured that a later cycle may publish in place of a live run (CheckRunner); None: nothing to reuse
    measurement: Measurement | None = Field(default=None, exclude=True)
    passed: bool
    event: ValidationEvent
    updates: dict[str, Any] = {}
    halt: bool = False
    # A check may decide per run whether its failure stops the pipeline (a ban is fatal only
    # when the node has no live rental). None = fall back to the check's class default.
    fatal: bool | None = None
    # Events of checks this one ran inside itself, reported before its own (the scrape's GPU_LOST hold).
    extra_events: list[ValidationEvent] = []
    # The failure repeats an earlier read's verdict because this cycle's read got no answer: nothing was read off the
    # node, so a session that dropped under it is reconnected and read again, never ended on it as a finding.
    held_from_last_read: bool = False
    channel_open_stalled: bool = False


class YieldedToRecheck(Exception):
    """DAH-8886: the wave's check of a node stopped between two steps, because its provider asked for a recheck."""


@dataclass(frozen=True)
class RecheckYieldRequest:
    requested: asyncio.Event
    # None: this process has published no passed spec of the node yet (a restart)
    gpu_uuids_last_published_for_node: frozenset[str] | None
    # the wave must finish the node itself, e.g. it checks another miner's copy of it
    node_is_kept_for_the_wave: Callable[[], bool]


class Context(BaseModel):
    model_config = {"frozen": True, "arbitrary_types_allowed": True}
    pipeline_id: str
    # DAH-8886: set for the wave's check only
    recheck_yield_request: RecheckYieldRequest | None = None
    # time.monotonic() at the executor task's start; a best-effort step budgets against
    # the executor task's timeout from here.
    started_at_monotonic: float = Field(default_factory=time.monotonic)
    # an express recheck's own deadline (time.monotonic()), when it cancels the task before its timeout does
    deadline_monotonic: float | None = None
    # when the miner's answer this check connects from arrived (wall clock); None outside a miner job
    check_started_at: datetime | None = None
    executor: ExecutorSSHInfo
    miner_hotkey: str
    miner_coldkey: str | None = None
    miner_address: str
    miner_port: int
    ssh: asyncssh.SSHClientConnection
    runner: SSHCommandRunner
    verified: dict = {}
    settings: dict = {}
    encrypt_key: str | None = None
    # Already decrypted: pod recovery re-runs the rental start path, which opens its own
    # connection to the host rather than reusing `ssh`.
    executor_ssh_private_key: str | None = None
    # DAH-3436: the same key as the backend sent it (Fernet-encrypted with the validator's hotkey).
    # create_container and delete_container decrypt it themselves, so the rental probe hands them
    # this one and never re-encrypts.
    executor_ssh_private_key_encrypted: str | None = None
    default_extra: dict[str, Any] = {}
    services: ContextServices
    config: ContextConfig
    state: ContextState = Field(default_factory=ContextState)
    clear_verified_job_info: bool = False
    clear_verified_job_reason: str | None = None
    # DAH-3386: what the check that cleared the verified job saw — reason_code, check_id and, for a pod found not
    # running, the container's death diagnostics. Sent to the backend with the reset so the penalty it raises
    # carries the evidence (lium-platform DAH-3385). The pipeline fills reason_code/check_id from the event when
    # the check did not set it itself.
    clear_verified_job_evidence: dict[str, Any] | None = None
    # DAH-6784: the check that cleared the verified job meant it for an idle node only (it leaves rented nodes
    # alone, judged from rental reads older than the reset). Sent as its own field, not in the evidence the backend
    # may cut, and applied there only while no customer pod runs on the node. Set afresh by every clearing check.
    clear_verified_job_unrented_only: bool = False
    # DAH-6784: the check_ids of the idle-only checks (those that set clear_verified_job_unrented_only on a failure)
    # that ran in full this cycle and passed. A check says so with updates["idle_check_passed"]=True on its real pass
    # path only; the backend lifts a hold such a check left on a rented node only when that check is listed here.
    idle_checks_passed: tuple[str, ...] = ()
    # Set by GpuFingerprintCheck when the node lists a full set of other GPUs (full_set_changed): ResultHandler
    # makes this cycle's set the anchor, only once both identity checks below cleared it.
    gpu_reanchor: bool = False
    # Set on their pass by GpuAttestationIdentityCheck and HardwareIdentityCheck when this cycle re-anchors: a cycle
    # that stops before either, or fails either, keeps the old anchor.
    gpu_reanchor_identity_cleared: bool = False
    gpu_reanchor_hardware_cleared: bool = False
    # Set by GpuAttestationIdentityCheck's refusal, which also turns gpu_reanchor off, and by its shadow card hold: the
    # scraped set is not published to the backend, in every mode and whether or not the cycle passes.
    gpu_set_refused: bool = False
    # GPU UUID -> the record whose anchor held it when GpuAttestationIdentityCheck read it (None: no holder); an anchor
    # write keeps the old anchor when a holder changed since (another node took the card in the same cycle). Set only
    # by that check's pass with its reads finished; None (no such pass this cycle) sets no first anchor, renews no hold
    gpu_anchor_holders_seen: dict[str, str | None] | None = None
    # GPU UUID -> the identity that check's pass attested under it, cards with a pin finding left out: the anchor write
    # keeps it as the holder's proof
    gpu_attested_identities: dict[str, str] | None = None
    # GPU UUID -> every identity that check verified, pin findings included: what the anchor write compares a claim on
    # another hotkey's card with, the same comparison as the check's own hold test
    gpu_claimed_identities: dict[str, str] | None = None
    # per-card identity pin key -> [its value as that check's pass read it, the value to write]: committed only by a
    # passing anchor write, in its transaction, and only while each key still holds what was read
    gpu_identity_pins: dict[str, list] | None = None
    # gpu_attestation_identity.new_cards_withheld's verdict per listed GPU set, judged once per cycle: filled in place,
    # so every copy of this cycle's context (they share the dict) reads it
    gpu_cards_judged: dict[str, str | dict[str, str | None]] = Field(default_factory=dict)
    # DAH-7595: with gpu_reanchor, when no card of the anchored set stayed: the anchor it replaced and this cycle's scrape
    # list the check accepted in its place ({"previous": [...], "current": [...]})
    gpu_set_moved: dict[str, list[str]] | None = None
    # Set by SpecChangeCheck: the reset records this cycle's model:count, so the next cycle audits the node as it is now
    gpu_respec: bool = False
    collateral_deposited: bool = False
    contract_version: str | None = None
    is_rental_succeed: bool = False
    rented: bool = False
    # the rental snapshot whose listed pods the rented halt judged all closed: a later halt judges only a fresher read
    rentals_judged_closed: RentedExecutorsResponse | None = None
    renting_in_progress: bool = False
    ssh_pub_keys: list[str] | None = None
    port_count: int = 0
    score: float = 0.0
    job_score: float = 0.0
    score_warning: str | None = None
    log_status: str = "info"
    log_text: str | None = None
    success: bool = False
    is_provider_banned: bool = False
    tdx_attestation_passed: bool = False
    # False only once CpuTruthCheck sees a mismatch under enforcement; the score gate lives in
    # calculate_scores because the check is non-fatal and ScoreCheck runs after it.
    cpu_truth_passed: bool = True
    # False only once SpecFloorCheck fails a node under a live rental (fatal otherwise); gated in calculate_scores.
    spec_floor_passed: bool = True
    # False only once ProviderSideLoadCheck sees provider-side CPU/disk above the floors under
    # enforcement; the score gate lives in calculate_scores for the same reason as above.
    provider_side_load_passed: bool = True
    # False only once RentedPodResourcesCheck sees a pinned cpuset or a cut CPU quota under
    # enforcement; the score gate lives in calculate_scores for the same reason as above.
    rented_pod_resources_passed: bool = True
    # True when that failure is RENTED_POD_HOST_RAM_TAKEN (host memory outside the pods), not a CPU cut.
    rented_pod_host_ram_taken: bool = False
    # False only once RentedThroughputCheck reads two slow readings among a side's last three on a rented node;
    # non-fatal, so the score gate lives in calculate_scores.
    rented_throughput_passed: bool = True
    # True when that failure is RENTED_THROUGHPUT_NOT_RUN (no reading ran), not a slow reading.
    rented_throughput_not_run: bool = False
    # which side failed and its measured vs required value (slow_detail), for the score warning
    rented_throughput_slow_detail: str = ""
    # False only once GpuAttestationIdentityCheck finds a swap/mismatch under enforcement; the
    # check is non-fatal on a live rental, so the score gate lives in calculate_scores.
    gpu_attestation_identity_passed: bool = True
    # False only once the same check finds a multi-GPU CC B200/B300 below NVIDIA's minimum VBIOS under
    # CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED; same non-fatal rental mechanics as above.
    cc_vbios_passed: bool = True
    # False only once GpuFingerprintCheck fails on a node with a live rental: non-fatal there so the
    # rented-pod checks still run; the run still ends as that failure (_ended).
    gpu_fingerprint_passed: bool = True
    # False once HardwareIdentityCheck has a finding; non-fatal on a live rental, so the score
    # gate lives in calculate_scores.
    hardware_identity_passed: bool = True
    # with hardware_identity_passed False: the cause is the unreadable kernel GPU list, not an identity finding
    kernel_gpu_uuids_missing: bool = False
    # False only once BannedProviderCheck finds the kernel GPU view overlaid; the check is
    # non-fatal on a live rental, so the score gate lives in calculate_scores.
    kernel_gpu_view_passed: bool = True
    # False once GpuKernelCountCheck finds a kernel list shorter than the reported count; the
    # check is non-fatal on a live rental, so the score gate lives in calculate_scores.
    gpu_kernel_count_passed: bool = True
    # set with it when the finding is a reported card the create step cannot attach (every card listed)
    gpu_kernel_unattachable: bool = False
    # False once a card is below its reported GPU model (DAH-6241); non-fatal on a live rental, so the score
    # gate lives in calculate_scores.
    gpu_model_passed: bool = True
    # False once NodeAccountCheck finds the node on another account's machine (DAH-6539); non-fatal on a live
    # rental, so the score gate lives in calculate_scores.
    node_account_passed: bool = True
    # G1 — NVIDIA CC GPU attestation outcome: True/False when verified, None when
    # not performed (non-CVM node, no evidence supplied, or NRAS undeterminable).
    gpu_attestation_passed: bool | None = None


def should_yield_to_recheck(ctx: Context) -> bool:
    """Whether the wave's check stops before its next step. Never for a node the wave must finish itself: rented,
    on a RoCE or EFA fabric, or with other GPUs than last published (the cycle's duplicate pass decides those)."""
    from .checks.banned_provider import has_live_rental  # the checks import this module
    from .checks.node_account import CHECK_ID as NODE_ACCOUNT_CHECK_ID

    request = ctx.recheck_yield_request
    scraped_specs = ctx.state.specs
    if request is None or not request.requested.is_set() or not scraped_specs:
        return False
    scraped_gpu_uuids = frozenset(gpu_uuid_keys_of_spec(scraped_specs))
    published_gpu_uuids = request.gpu_uuids_last_published_for_node
    return (
        not request.node_is_kept_for_the_wave()
        # a passed rental check is cached for hours: the recheck would skip it and its row would lack the proof.
        # The node account check is read again by every run
        and all(passed.startswith(NODE_ACCOUNT_CHECK_ID) for passed in ctx.idle_checks_passed)
        and not has_live_rental(ctx)
        and not scraped_specs.get("infiniband_ports")
        and bool(scraped_gpu_uuids)
        and (published_gpu_uuids is None or scraped_gpu_uuids == published_gpu_uuids)
    )


class Check(Protocol):
    check_id: str
    fatal: bool

    async def run(self, ctx: Context) -> CheckResult: ...


class EventSink(Protocol):
    async def emit(self, event: ValidationEvent) -> None: ...


# DAH-3593: verdicts that describe the provider's state, not a fault of the node under test or of
# the validator. They are emitted on every cycle for as long as the state lasts (an old image,
# a banned provider, a host-side workload) and were 135,000 WARNING lines in two
# days. The event keeps its severity for the backend and the portal; when the event is a warning,
# only the log line is INFO (DEBUG when it repeats the previous cycle, see StatusChangeTracker). An
# error (an enforced EXECUTOR_IMAGE_OUTDATED, PROVIDER_SIDE_LOAD_ABOVE_LIMIT) stays ERROR every cycle.
PROVIDER_STATE_REASON_CODES: frozenset[str] = frozenset(
    {
        "EXECUTOR_IMAGE_OUTDATED",
        "EXECUTOR_IMAGE_UNOFFICIAL",
        "GRACE_HOST_ARCH_REJECTED_WHILE_RENTED",
        "PROVIDER_BANNED",
        "PROVIDER_SIDE_LOAD_ABOVE_LIMIT",
    }
)


class StatusChangeTracker:
    """The last outcome each executor had on each check, kept across pipeline runs.

    Every check emits one event per executor per cycle, and most of them repeat the previous cycle
    word for word. The sink logs a repeat at DEBUG and a change at INFO. The outcome is the event
    name, reason code and severity; `what_we_saw` and timings vary every cycle and are not part of it.
    """

    def __init__(self, max_entries: int = 200_000):
        self.max_entries = max_entries
        self._last: OrderedDict[tuple[str, str, str], tuple[str, ...]] = OrderedDict()

    def changed(
        self, miner_hotkey: str, executor_uuid: str, check_id: str, outcome: tuple[str, ...]
    ) -> bool:
        # the miner reports its executor UUIDs: keyed without the hotkey, one miner could replay another
        # provider's UUID and move that provider's lines between INFO and DEBUG
        key = (miner_hotkey, executor_uuid, check_id)
        previous = self._last.pop(key, None)
        self._last[key] = outcome
        if len(self._last) > self.max_entries:
            self._last.popitem(last=False)
        return previous != outcome


STEP_DURATION_LOGGER = "services.task.step_duration"


class LoggerSink:
    def __init__(self, logger_: logging.Logger, tracker: StatusChangeTracker | None = None):
        self.logger = logger_
        self.tracker = tracker
        # writes its message as the whole line: the shared JSON formatter adds ~280 bytes of fixed
        # fields, more than the step duration it carries on each repeated outcome
        self.duration_logger = logging.getLogger(STEP_DURATION_LOGGER)
        if not self.duration_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.duration_logger.addHandler(handler)
            self.duration_logger.propagate = False

    async def emit(self, event: ValidationEvent) -> None:
        level = {"info": "info", "warning": "warning", "error": "error"}[event.severity]
        extra = event.model_dump(mode="json")
        if level == "warning" and event.reason_code in PROVIDER_STATE_REASON_CODES:
            level = "info"
            extra["reason"] = "provider_state"
        if self._is_repeat(event) and level == "info":
            level = "debug"
            self._log_step_duration(event)
        getattr(self.logger, level)(_m(event.event, extra=extra))

    def _log_step_duration(self, event: ValidationEvent) -> None:
        # The step-duration panels unwrap extra.context.execution_time_ms per extra.check_id from
        # every validator line, so a repeat keeps those two fields at INFO in the same shape.
        execution_time_ms = event.context.get("execution_time_ms")
        if execution_time_ms is None or self.logger.isEnabledFor(logging.DEBUG):
            return
        line = {
            "level": "INFO",
            "logger": STEP_DURATION_LOGGER,
            "message": "Check step duration",
            "extra": {
                "check_id": event.check_id,
                "context": {"execution_time_ms": execution_time_ms},
            },
        }
        self.duration_logger.info(json.dumps(line, separators=(",", ":")))

    def _is_repeat(self, event: ValidationEvent) -> bool:
        executor_uuid = event.context.get("executor_uuid")
        if self.tracker is None or not executor_uuid or not event.check_id:
            return False
        outcome: tuple[str, ...] = (
            event.event,
            event.reason_code,
            event.severity,
            _vloopback_outcome(event),
        )
        if event.reason_code == HostKtlsBlockMessages.STATE.reason:
            outcome += (str(event.context.get("job_batch_id") or ""),)
        changed = self.tracker.changed(
            str(event.context.get("miner_hotkey") or ""),
            executor_uuid,
            event.check_id,
            outcome,
        )
        # The run's last event carries the per-step summary; it stays at INFO as one line per run.
        return not changed and "steps_total_s" not in event.what_we_saw


def _vloopback_outcome(event: ValidationEvent) -> str:
    # SCRAPE_OK stays SCRAPE_OK when the vloopback mount test fails, so its verdict joins the outcome
    storage_limit = event.what_we_saw.get("storage_limit")
    vloopback = storage_limit.get("vloopback") if isinstance(storage_limit, dict) else None
    if not isinstance(vloopback, dict):
        return ""
    return f"{vloopback.get('verdict')}:{vloopback.get('reason_code')}"


def updates_with_clear_verified_job_evidence(
    res: CheckResult, check_id: str, idle_checks_passed: tuple[str, ...] = ()
) -> dict[str, Any]:
    """The check's updates, with ``clear_verified_job_evidence`` filled when the check clears the verified job.

    DAH-3386: every check that sets ``clear_verified_job_info`` names itself to the backend — its event's
    reason_code and its check_id — so an EXECUTOR_INACTIVE_MID_RENTAL raised from the reset says which check
    fired instead of the bare DEFAULT/POD_NOT_RUNNING enum. A check that already attached richer evidence (the
    rented-machine check adds the container's death diagnostics) keeps it; only the two names are filled in.
    """
    updates = dict(res.updates)
    # DAH-6784: never a Context field of its own; a passing check's mark becomes its id in the run's list, or the ids
    # of the parts it proved when it names them (node_account: a hold one part left lifts only on proof of that part)
    mark = updates.pop("idle_check_passed", False)
    if res.passed and mark is True:
        updates["idle_checks_passed"] = (*idle_checks_passed, res.event.check_id or check_id)
    elif (
        res.passed
        and isinstance(mark, tuple)
        and mark
        and all(isinstance(part, str) for part in mark)
    ):
        updates["idle_checks_passed"] = (*idle_checks_passed, *mark)
    if not updates.get("clear_verified_job_info"):
        return updates
    evidence = dict(updates.get("clear_verified_job_evidence") or {})
    evidence.setdefault("reason_code", res.event.reason_code)
    evidence.setdefault("check_id", res.event.check_id or check_id)
    updates["clear_verified_job_evidence"] = evidence
    # a later clearing check never inherits an earlier one's idle-only mark
    updates["clear_verified_job_unrented_only"] = (
        updates.get("clear_verified_job_unrented_only") is True
    )
    return updates


def summarize_steps(
    steps: list[tuple[str, int]], elapsed_time_ms: int, failed_check_id: str | None = None
) -> dict[str, Any]:
    """What the run spent its time on, for the last event's `what_we_saw` (DAH-3012).

    The last event is the one the backend stores as the executor's `log_text` and the portal shows
    as `last_validation`, so this is how per-step durations reach the provider without a new
    field anywhere downstream.
    """
    # DAH-3019: every step the run executed, not only the slow ones. The provider's node page lists
    # this summary, and a list that silently drops the quick checks reads as "only 3 checks ran".
    summary: dict[str, Any] = {
        # a tenth of a second for the steps that carry the run's time, three decimals below a
        # second so a 4 ms check does not read as 0.0
        "steps": {
            check_id: round(ms / 1000, 1) if ms >= 1000 else round(ms / 1000, 3)
            for check_id, ms in steps
        },
        "steps_total_s": round(elapsed_time_ms / 1000, 1),
    }
    if failed_check_id:
        summary["steps_failed"] = failed_check_id
    return summary


class ParallelStage:
    """Lanes of checks with no data dependency between them, run at once on one Context.

    Validation fast path: each lane runs its checks in order on its own copy of the context it was
    given, exactly as the serial pipeline would. The first lane to stop — a fatal failure, a halt
    or an exception — cancels the other lanes: their in-flight check is interrupted and no later
    check of theirs starts. What a cancelled check had already asked of the outside completes
    there (a rental verification in flight is still rented and deleted by the backend; the DinD
    probe removes its container on the way out). The pipeline then applies the completed results
    in lane order — events, step timings, context updates — so a run reads like the serial one:
    the stopping check's event ends it, a check's `updates` land the way they do today, and
    `state` changes are merged field by field (`specs` key by key) because each lane changed a
    disjoint part of it. Checks the sibling lane completed before the cancel have run but are not
    emitted and not counted in the step summary. Two lanes stopping in the same loop turn are
    resolved in whichever order `asyncio.wait` hands them back. Lane checks must let
    CancelledError propagate (all of today's do): one that swallows it keeps its lane running to
    the end, and that lane's later results would be emitted. Nothing here decides pass or fail;
    every check keeps its own verdict.
    """

    check_id = "pipeline.parallel"
    fatal = False

    def __init__(self, lanes: list[list[Check]]):
        self.lanes = [list(lane) for lane in lanes if lane]

    @property
    def checks(self) -> list[Check]:
        return [chk for lane in self.lanes for chk in lane]

    async def run(self, ctx: Context) -> CheckResult:
        # The pipeline runs the lanes itself (Pipeline._run_step); a stage is not a check of its own.
        raise NotImplementedError("ParallelStage is run by Pipeline, lane by lane")


@dataclass(frozen=True)
class _RanCheck:
    check: Check
    result: CheckResult
    before_state: ContextState
    started: float
    finished: float
    # False for the run's end on a dead session, which reuses the check's id and took no time of its own
    in_steps: bool = True
    # made non-fatal because the run ends on a lost session, not held by a live rental
    relabelled: bool = False


def merge_state(current: ContextState, before: ContextState, after: ContextState) -> ContextState:
    """`current` with every field one lane changed (`before` → `after`) applied to it.

    `specs` is merged key by key so two lanes that each wrote their own keys (VerifyX: ram/network/
    hard_disk; ports: verified_ports) both land; a key both wrote takes the later lane's value, the
    way the later check wins in the serial pipeline.
    """
    changes: dict[str, Any] = {}
    for f in fields(ContextState):
        before_value = getattr(before, f.name)
        after_value = getattr(after, f.name)
        if after_value is before_value or after_value == before_value:
            continue
        if f.name == "specs" and isinstance(before_value, dict) and isinstance(after_value, dict):
            merged_specs = dict(getattr(current, "specs") or {})
            for key in set(before_value) - set(after_value):
                merged_specs.pop(key, None)
            for key, value in after_value.items():
                if key not in before_value or before_value[key] != value:
                    merged_specs[key] = value
            changes["specs"] = merged_specs
            continue
        changes[f.name] = after_value
    return replace(current, **changes) if changes else current


def _stops_run(chk: Check, res: CheckResult) -> bool:
    fatal = res.fatal if res.fatal is not None else getattr(chk, "fatal", False)
    return (not res.passed and fatal) or res.halt


def _held_by_live_rental(chk: Check, res: CheckResult, ctx: Context) -> bool:
    """A rented node's failure of a check that is fatal by default: reported in rental_held_failures."""
    from .checks.banned_provider import has_live_rental  # the checks import this module

    return (
        not res.passed
        and res.fatal is False
        and getattr(chk, "fatal", False)
        and has_live_rental(ctx)
    )


def _ended(
    events: list[ValidationEvent], ctx: Context
) -> tuple[bool, list[ValidationEvent], Context]:
    """A run that got through. A GPU set change under a live rental ran on through the rented-pod checks for
    their reports only: the run still ends as that failure (its event last, score 0, not rented), as it did
    when the check halted it."""
    if ctx.gpu_fingerprint_passed:
        return True, events, ctx
    failure = next(e for e in events if e.check_id == "gpu.validate.fingerprint")
    events = [e for e in events if e is not failure] + [failure]
    return (
        False,
        events,
        ctx.model_copy(update={"rented": False, "score": 0.0, "job_score": 0.0, "success": False}),
    )


async def _session_dropped(ssh: asyncssh.SSHClientConnection) -> bool:
    # asyncssh marks a lost connection closed one loop tick after the drop
    await asyncio.sleep(0)
    return ssh.is_closed() is True


TRANSPORT_REASONS = frozenset(
    {
        TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason,
        RentalVerificationMessages.FILLER_TRANSPORT_UNREACHABLE.reason,
    }
)


def _ending_decides_publication(passed: bool, events: list[ValidationEvent]) -> bool:
    """A failed run ended by a reason that hides the node at once, keeps the stored list, or lost the transport
    (nothing was read, so nothing is published): its publication."""
    return (
        not passed
        and bool(events)
        and events[-1].reason_code
        in REASONS_THAT_HIDE_AT_ONCE | REASONS_THAT_KEEP_STORED | TRANSPORT_REASONS
    )


def _not_terminal(ran: _RanCheck) -> _RanCheck:
    return replace(
        ran, result=ran.result.model_copy(update={"fatal": False, "halt": False}), relabelled=True
    )


_NOT_THE_ACCOUNTS_MACHINE = frozenset(
    {NodeAccountMessages.MISMATCH.reason, NodeAccountMessages.BINDING_UNVERIFIED.reason}
)


def _a_finding(ran: _RanCheck) -> bool:
    # a fault the check finished reading stays the run's verdict: hiding the node and publishing it key on the last event;
    # its extra events count too (the GPU recheck's failure carries GPU_LOST there)
    # NODE_ACCOUNT_UNVERIFIED is a read that did not finish, not a fault read off the node: a dropped session is
    # reconnected and the read run again (DAH-6539, Sergej lio#2288 at 72215ea)
    if ran.result.held_from_last_read:
        return False
    return any(
        (event.is_availability_error or event.reason_code in REASONS_THAT_HIDE_AT_ONCE)
        and event.reason_code != AvailabilityErrorCode.NODE_ACCOUNT_UNVERIFIED
        for event in [ran.result.event, *ran.result.extra_events]
    )


def _session_lost(
    ran: list[_RanCheck], ctx: Context, step: "Check | ParallelStage | None" = None
) -> _RanCheck:
    # the failed check names the event; after a failed reconnect the run may have no failure (or nothing ran)
    failed = next((r for r in ran if not r.result.passed), ran[-1] if ran else None)
    if failed is None:
        chk = step.checks[-1] if isinstance(step, ParallelStage) else step
        before, at = ctx.state, time.perf_counter()
    else:
        chk, before, at = failed.check, failed.before_state, failed.finished
    event = render_message(
        TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE,
        ctx=ctx,
        check_id=chk.check_id,
        what={
            "executor_uuid": ctx.executor.uuid,
            "transport_error": "SSH session closed under the check",
        },
    )
    result = CheckResult(passed=False, event=event, fatal=True)
    return _RanCheck(chk, result, before, at, at, in_steps=False)


def _replays_after_session_drop(step: "Check | ParallelStage") -> bool:
    # opt-in: only a check that writes nothing to Redis or the host before it returns is run again on a new session
    checks = step.checks if isinstance(step, ParallelStage) else [step]
    return all(getattr(chk, "replays_after_session_drop", False) for chk in checks)


class Pipeline:
    def __init__(
        self,
        checks: list[Check],
        sink: EventSink,
        reconnect: Callable[[], Awaitable[asyncssh.SSHClientConnection]] | None = None,
        check_runner: "CheckRunner | None" = None,
    ):
        """`reconnect` opens a fresh session to the same node; without it a dropped session ends the run as before."""
        # DAH-6442: a check with `on_completion` runs once the run has ended, however it ended (passed, a fatal
        # failure or a halt), so a fatal check before it can never leave its host-side cleanup undone
        self.checks = [chk for chk in checks if not getattr(chk, "on_completion", False)]
        self.on_completion = [chk for chk in checks if getattr(chk, "on_completion", False)]
        self.check_runner = check_runner
        self.sink = sink
        self.reconnect = reconnect
        # one reconnect per run: a session that drops again stands as the transport failure it is
        self.reconnected = False

    async def _run_check(self, chk: Check, ctx: Context) -> _RanCheck:
        started = time.perf_counter()
        res = await self.check_runner.run(chk, ctx) if self.check_runner else await chk.run(ctx)
        finished = time.perf_counter()
        return _RanCheck(
            check=chk, result=res, before_state=ctx.state, started=started, finished=finished
        )

    async def _run_lane(self, lane: list[Check], ctx: Context, ran: list[_RanCheck]) -> None:
        """One lane of a ParallelStage, serially, stopping where the serial pipeline would.

        Completed checks are appended to `ran` as they finish, so a lane cancelled by its sibling
        still hands over what it completed."""
        current = ctx
        for chk in lane:
            step = await self._run_check(chk, current)
            ran.append(step)
            res = step.result
            if _stops_run(chk, res):
                return
            if res.updates:
                current = current.model_copy(
                    update=updates_with_clear_verified_job_evidence(
                        res, chk.check_id, current.idle_checks_passed
                    )
                )

    async def _run_stage(self, stage: ParallelStage, ctx: Context) -> list[_RanCheck]:
        """Run the lanes at once; the first lane to stop (fatal, halt or exception) cancels the rest."""
        lane_results: list[list[_RanCheck]] = [[] for _ in stage.lanes]
        tasks = [
            asyncio.ensure_future(self._run_lane(lane, ctx, lane_results[index]))
            for index, lane in enumerate(stage.lanes)
        ]
        first_error: BaseException | None = None
        try:
            pending = set(tasks)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                stop = False
                for task in done:
                    exc = asyncio.CancelledError() if task.cancelled() else task.exception()
                    if exc is not None:
                        first_error = first_error or exc
                        stop = True
                        continue
                    index = tasks.index(task)
                    if lane_results[index] and _stops_run(
                        lane_results[index][-1].check, lane_results[index][-1].result
                    ):
                        stop = True
                if stop:
                    break
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if first_error is not None:
            raise first_error
        return [ran for lane in lane_results for ran in lane]

    async def _run_step(self, step: Check | ParallelStage, ctx: Context) -> list[_RanCheck]:
        if isinstance(step, ParallelStage):
            return await self._run_stage(step, ctx)
        return [await self._run_check(step, ctx)]

    async def _attempt(
        self, step: Check | ParallelStage, ctx: Context
    ) -> tuple[list[_RanCheck], BaseException | None]:
        try:
            return await self._run_step(step, ctx), None
        except (asyncssh.Error, OSError) as exc:
            return [], exc

    async def _run_step_surviving_a_dropped_session(
        self, step: Check | ParallelStage, ctx: Context
    ) -> tuple[list[_RanCheck], Context]:
        """Run the step; if the open session died under it, reconnect once and run the step again on the new one.

        Whatever the step returned or raised, the session decides: still open, the step stands as it ran. Closed,
        it runs once more on a fresh session and that run stands. A failure on a session that is closed at the end
        (the reconnect failed, the rerun dropped too, or the step is not replayable) ends the run as the transport
        failure it is (EXECUTOR_TRANSPORT_UNREACHABLE, which the executor-image rollout window withholds while a
        release recreates containers); the check's own events and updates stay, so a fault it finished reading
        is still published. A connect that fails at the start of the run never gets here."""
        ran, error = await self._attempt(step, ctx)
        # A late channel may still occupy the old session. Replay only these standalone reads,
        # never a parallel stage or the pipeline prefix, and share the dropped-session budget.
        stalled_read = (
            not isinstance(step, ParallelStage)
            and len(ran) == 1
            and ran[0].result.channel_open_stalled
            and step.check_id
            in {
                "executor.validate.host_pid_max",
                "executor.validate.host_ip_forward",
                "executor.validate.rental_network",
            }
        )
        if (
            self.reconnect is not None
            and not self.reconnected
            and _replays_after_session_drop(step)
            # a fault the step already finished reading stands: a replay could read nothing and pass over it
            and not any(_a_finding(r) for r in ran if not r.result.passed)
            and (stalled_read or await _session_dropped(ctx.ssh))
        ):
            self.reconnected = True
            if stalled_read:
                ctx.ssh.abort()
            try:
                fresh = await self.reconnect()
            except (asyncssh.Error, OSError) as exc:
                logger.warning(
                    _m(
                        "SSH session dropped mid-check; reconnect failed",
                        extra={**ctx.default_extra, "error": repr(exc)[:300]},
                    )
                )
                # the node refused the new session: the run ends here on the transport failure, whether the step
                # passed or raised, never carrying on over the dead session or ending with no verdict
                return [*(_not_terminal(r) for r in ran), _session_lost(ran, ctx, step)], ctx
            else:
                logger.warning(
                    _m(
                        "SSH session dropped mid-check; reconnected, running the check again",
                        extra={**ctx.default_extra, "error": repr(error)[:300]},
                    )
                )
                ctx = ctx.model_copy(
                    update={"ssh": fresh, "runner": SSHCommandRunner(fresh, max_retries=1)}
                )
                if should_yield_to_recheck(ctx):
                    raise YieldedToRecheck
                ran, error = await self._attempt(step, ctx)
        if (
            error is None
            and self.reconnect is not None
            and any(not r.result.passed for r in ran)
            # a check that already names the dead session keeps its own event and check_id
            and not any(r.result.event.reason_code in TRANSPORT_REASONS for r in ran)
            and await _session_dropped(ctx.ssh)
        ):
            findings = [r for r in ran if not r.result.passed and _a_finding(r)]
            if findings:
                # a fault the check finished reading ends the run as itself: the hide, its publication and the
                # rollout window all read the last event
                fault = findings[-1]
                fatal = replace(fault, result=fault.result.model_copy(update={"fatal": True}))
                ran = [*(_not_terminal(r) for r in ran if r is not fault), fatal]
            else:
                # any other failure the check returned on a session that died is the transport's, not the node's:
                # the run ends on the dead session, and what the check finished (its updates) stays in the result
                ran = [*(_not_terminal(r) for r in ran), _session_lost(ran, ctx)]
        if error is not None:
            raise error
        return ran, ctx

    def _apply(self, current_ctx: Context, ran: _RanCheck, parallel: bool) -> Context:
        res = ran.result
        if not res.updates:
            return current_ctx
        updates = updates_with_clear_verified_job_evidence(
            res, ran.check.check_id, current_ctx.idle_checks_passed
        )
        if parallel and "state" in updates:
            updates["state"] = merge_state(current_ctx.state, ran.before_state, updates["state"])
        return current_ctx.model_copy(update=updates)

    async def run(self, ctx: Context) -> tuple[bool, list[ValidationEvent], Context]:
        passed, events, end_ctx = await self._run_checks(ctx)
        # another account's machine answered, or the machine could not be confirmed as the account's (a read that
        # still failed after the reconnect, which a relay can cause): no completion step touches it (DAH-6539)
        # a non-root login runs nothing on the host either: completion steps need the root login every script uses
        if any(
            event.reason_code in _NOT_THE_ACCOUNTS_MACHINE
            or event.reason_code == LoginUserMessages.NOT_ROOT.reason
            for event in events
        ):
            return passed, events, end_ctx
        for chk in self.on_completion:
            try:
                res = await chk.run(end_ctx)
            except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
                # the validator's own Redis: what it holds is unknown, so the cycle is withheld, never sent without it
                raise
            except Exception as exc:  # noqa: BLE001 — a completion step never changes the run's verdict
                logger.warning(
                    _m(
                        "Completion check failed",
                        extra={**end_ctx.default_extra, "error": repr(exc)[:300]},
                    )
                )
                continue
            # reported, but not one of the run's events: the verdict and its publication read the last of those
            await self.sink.emit(res.event)
            # except an availability error it holds (a confirmed miss a run that ended early never re-read): the run
            # sends it too, ahead of the last event, so the node stays hidden and the verdict is unchanged. A run hidden
            # at once or that lost the transport is left as it is; a partial report (the stored list kept) carries it,
            # since the backend replaces only the reason codes such a report carries
            if (
                res.event.is_availability_error
                and all(e.reason_code != res.event.reason_code for e in events)
                and (
                    not _ending_decides_publication(passed, events)
                    or events[-1].reason_code in REASONS_THAT_KEEP_STORED
                )
            ):
                events.insert(max(len(events) - 1, 0), res.event)
        return passed, events, end_ctx

    async def _run_checks(self, ctx: Context) -> tuple[bool, list[ValidationEvent], Context]:
        events: list[ValidationEvent] = []
        current_ctx = ctx
        pipeline_start_time = time.perf_counter()
        steps: list[tuple[str, int]] = []
        last_index = len(self.checks) - 1

        for index, step in enumerate(self.checks):
            if should_yield_to_recheck(current_ctx):
                # no completion step either: the recheck that follows runs them all on the same node
                raise YieldedToRecheck
            parallel = isinstance(step, ParallelStage)
            step_started = time.perf_counter()
            try:
                ran_checks, current_ctx = await self._run_step_surviving_a_dropped_session(
                    step, current_ctx
                )
            except asyncio.CancelledError:
                # any cancellation inside a step (the per-node or whole-miner limit, shutdown) names the step it
                # cut; a cancellation outside the steps (connect, context build, result handling) writes nothing
                step_check_ids = (
                    [chk.check_id for chk in step.checks] if parallel else [step.check_id]
                )
                logger.warning(
                    _m(
                        "Validation cancelled mid-step",
                        extra={
                            **current_ctx.default_extra,
                            "cancelled_check_ids": step_check_ids,
                            "cancelled_step_elapsed_ms": int(
                                (time.perf_counter() - step_started) * 1000
                            ),
                            "elapsed_time_ms": int(
                                (time.perf_counter() - pipeline_start_time) * 1000
                            ),
                            "steps": dict(steps),
                        },
                    )
                )
                raise
            for ran in ran_checks:
                ran.result.event.context["execution_time_ms"] = int(
                    (ran.finished - ran.started) * 1000
                )
                ran.result.event.context["elapsed_time_ms"] = int(
                    (ran.finished - pipeline_start_time) * 1000
                )

            # A stage's wall time is its slowest lane's, whichever lane's event carries the summary.
            stage_elapsed_ms = max(
                ran.result.event.context["elapsed_time_ms"] for ran in ran_checks
            )
            for position, ran in enumerate(ran_checks):
                chk, res = ran.check, ran.result
                # Only emitted checks enter the summary: a sibling lane's checks completed before
                # the cancel ran, but the run does not report them.
                if ran.in_steps:
                    steps.append((chk.check_id, res.event.context["execution_time_ms"]))
                elapsed_time_ms = (
                    stage_elapsed_ms if parallel else res.event.context["elapsed_time_ms"]
                )
                failed = not res.passed and (
                    res.fatal if res.fatal is not None else getattr(chk, "fatal", False)
                )
                last_of_run = index == last_index and position == len(ran_checks) - 1
                if failed or res.halt or last_of_run:
                    # the failed event's own check: a composite check (the cold retry's disk judgement) fails
                    # with another check's event, and the provider timeline names the step from this
                    res.event.what_we_saw.update(
                        summarize_steps(
                            steps,
                            elapsed_time_ms,
                            failed_check_id=(res.event.check_id or chk.check_id)
                            if failed
                            else None,
                        )
                    )

                for extra_event in res.extra_events:
                    await self.sink.emit(extra_event)
                    events.append(extra_event)
                await self.sink.emit(res.event)
                events.append(res.event)

                current_ctx = self._apply(current_ctx, ran, parallel)
                if not ran.relabelled and _held_by_live_rental(chk, res, current_ctx):
                    current_ctx = current_ctx.model_copy(
                        update={
                            "state": replace(
                                current_ctx.state,
                                rental_held_failures=[
                                    *current_ctx.state.rental_held_failures,
                                    res.event,
                                ],
                            )
                        }
                    )

                if failed:
                    return False, events, current_ctx

                if res.halt:
                    return _ended(events, current_ctx)

        return _ended(events, current_ctx)
