import asyncio
import json
import logging
import os
import secrets
import shlex
import time
import uuid as uuid4
from ctypes import CDLL, POINTER, c_char_p, c_longlong, c_void_p
from dataclasses import dataclass

import asyncssh

from core.config import settings
from core.utils import _m, get_extra_info
from services import executor_payload
from services.gpu_spec_table import (
    MATMUL_PROOF_SECONDS_PER_GB,
    matmul_proof_seconds_per_gb,
    name_reported_by_driver,
    matmul_probe_vram_mb,
)

logger = logging.getLogger(__name__)
_rng = secrets.SystemRandom()

# Hard cap on the remote matmul run. Real runs finish in 4-27s; without a cap a wedged
# GPU (e.g. VRAM held by an orphaned container, DAH-2364) hangs the whole pipeline until
# the outer JOB_TIME_OUT cancellation, which dies silently without a reason_code (DAH-2365).
MATRIX_VERIFY_TIMEOUT_SECONDS = 120

# DAH-2671 item 3: aggregate wall-clock (seconds) per wave of MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS cards for the
# all-claimed-cards work-proof; a 9-14 card host runs in two waves (the gate below). Rationale: DAH-6576.
# DAH-7388: a calibrated model's wave gets MARGIN x its measured time for the work it is sized to
# (gpu_spec_table.MATMUL_PROOF_SECONDS_PER_GB); an uncalibrated model uses the slowest calibrated rate, with 90 s
# only as its floor. The margin stays
# under 2: a host running the claim on half the cards serialises two runs per card and takes twice as long.
MATMUL_ALLCARDS_WALL_CLOCK_SECONDS = 90
MATMUL_ALLCARDS_WALL_CLOCK_MARGIN = 1.5

# Cards probed at once. Each card takes an SSH channel on one connection and MAX_GPU_COUNT is 14,
# while OpenSSH defaults to MaxSessions 10 — 8 keeps the concurrency signal (a count lie still
# serialises) and stays clear of that ceiling on the widest honest hosts.
MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS = 8

# A run with a timeout and no wrong answer is retried once as a whole, after the first run's processes are killed;
# the retry decides, and a card that times out again fails (`timeout_after_retry`). Rationale: DAH-6576.
# DAH-7388 review: each card's transport deadline is its wave's bound (allcards_wall_clock_seconds, never under
# MATRIX_VERIFY_TIMEOUT_SECONDS), unless the executor task's remaining time (task_seconds_left, less the single-card
# run that follows) cannot fit the runs still to go; then the task time sets it, and a card that times out under it
# is `task_time_ran_out`: our budget, not the card's speed, and never a silent cancel of the task. When every failed
# card is that, the run is no verdict either way: no pass and no fail (the stored listing stands), and the next cycle
# runs the proof again; any other card failure is a verdict.
ALLCARDS_TASK_TIME_REASON = "task_time_ran_out"
# the least an all-cards proof needs to reach a verdict: a first run and its retry at the transport floor, one wave
ALLCARDS_MIN_PROOF_SECONDS = 2 * MATRIX_VERIFY_TIMEOUT_SECONDS
ALLCARDS_TASK_TIME_LOG = "All-cards GPU work-proof cut short by the validator's task time"

# VRAM (MB) the work-proof leaves untouched: a quarter of the card, clamped between the two.
# The reserve must clear what an idle card may legally hold (GPU_HELD_VRAM_MB_LIMIT, 2048 MB —
# a B200 in confidential-computing mode sits just under it at 1766 MB) plus the probe's own CUDA
# context, ~600 MB on Blackwell; under the old flat 2 GB, d_A fit and d_B OOMed (DAH-2850).
# Constants, not host-reported memory_used_mb — an executor could use that to shrink its own
# challenge. The floor keeps 3-6 GB consumer cards on the 2 GB they have always run with.
MATMUL_VRAM_RESERVE_MAX_MB = 4096
MATMUL_VRAM_RESERVE_MIN_MB = 2048


class DMCompVerifyWrapper:
    def __init__(self, lib_name: str):
        """
        Constructor, differentiate miner vs validator libs.
        """
        self._initialized = False
        lib_path = os.path.join(os.path.dirname(__file__), lib_name)
        self._lib = CDLL(lib_path)
        self._setup_lib_functions()

    def _setup_lib_functions(self):
        """
        Set up function signatures for the library.
        """
        # Set up function signatures for the library.
        self._lib.DMCompVerify_new.argtypes = [c_longlong, c_longlong]  # Parameters (long m_dim_n, long m_dim_k)
        self._lib.DMCompVerify_new.restype = POINTER(c_void_p)  # Return type is a pointer to a structure.

        self._lib.setDimension.argtypes = [POINTER(c_void_p), c_longlong, c_longlong]  # Parameters (long m_dim_n, long m_dim_k)
        self._lib.setDimension.restype = POINTER(c_void_p)  # Return type is a pointer to a structure.

        self._lib.generateChallenge.argtypes = [POINTER(c_void_p), c_longlong, c_char_p, c_char_p]
        self._lib.generateChallenge.restype = None
        
        self._lib.getCipherText.argtypes = [c_void_p]
        self._lib.getCipherText.restype = c_char_p

        # unsealResult is optional: present only on sealing-aware .so builds. It
        # authenticates+decrypts the executor's sealed {uuid, metrics} blob using the
        # generate-side object's key. An older .so without the symbol still loads.
        self._has_sealed = hasattr(self._lib, "unsealResult")
        if self._has_sealed:
            self._lib.unsealResult.argtypes = [POINTER(c_void_p), c_char_p]
            self._lib.unsealResult.restype = c_char_p

        self._lib.free.argtypes = [c_void_p]
        self._lib.free.restype = None

        self._initialized = True

    def DMCompVerify_new(self, m_dim_n: int, m_dim_k: int):
        """
        Wrap the C++ function DMCompVerify_new.
        Creates a new DMCompVerify object in C++.
        """
        return self._lib.DMCompVerify_new(m_dim_n, m_dim_k)

    def generateChallenge(self, verifier_ptr: POINTER(c_void_p), seed: int, machine_info: str, uuid: str):
        """
        Wrap the C++ function generateChallenge.
        Generates a challenge using the provided DMCompVerify pointer.
        """
        machine_info_bytes = machine_info.encode('utf-8')
        uuid_bytes = uuid.encode('utf-8')
        self._lib.generateChallenge(verifier_ptr, seed, machine_info_bytes, uuid_bytes)

    def getCipherText(self, verifier_ptr: POINTER(c_void_p)) -> str:
        """
        Wrap the C++ function getCipherText.
        Retrieves the cipher text as a string.
        """
        # Fetch the cipher text from the C++ function (assumes it's returned as a char*).
        cipher_text_ptr = self._lib.getCipherText(verifier_ptr)

        if cipher_text_ptr:
            cipher_text = c_char_p(cipher_text_ptr).value  # Decode the C string
            # self.free(cipher_text_ptr)
            return cipher_text.decode('utf-8')
        else:
            return None

    def unsealResult(self, verifier_ptr: POINTER(c_void_p), sealed_hex: str) -> str:
        """
        Wrap the C++ function unsealResult. Authenticates + decrypts the executor's
        sealed blob using THIS object's generate-side key. Returns the inner JSON
        ('{"uuid": "...", "metrics": {...}}') or "" on malformed input / auth failure.
        """
        if not getattr(self, "_has_sealed", False) or not sealed_hex:
            return ""
        result_ptr = self._lib.unsealResult(verifier_ptr, sealed_hex.encode('utf-8'))
        if result_ptr:
            value = c_char_p(result_ptr).value
            return value.decode('utf-8') if value else ""
        return ""

    def setDimension(self, ptr: c_void_p, m_dim_n: int, m_dim_k: int):
        self._lib.setDimension(ptr, m_dim_n, m_dim_k)

    def free(self, ptr: c_void_p):
        """
        Frees memory allocated for the given pointer.
        """
        self._lib.free(ptr)

@dataclass
class VerifierParams:
    def __init__(self, dim_n: int = 1000, dim_k: int = 10000, seed: int = 0, uuid: str = ""):
        self.dim_n = dim_n
        self.dim_k = dim_k
        self.seed = seed
        self.uuid = uuid
        self.cipher_text = ""

    def generate(self):
        # You can modify the range for more randomness or based on specific needs
        self.dim_n = _rng.randint(1900, 2000)  # Random dim_n between 1900 and 2000
        self.dim_k = _rng.randint(2000000, 2586932)  # Random dim_k between 2000000 and 2586932
        # Unpredictable, and inside the positive 31-bit range the clock value it replaces had.
        self.seed = secrets.randbelow(2**31 - 1) + 1
        self.uuid = str(uuid4.uuid4())

    def __str__(self) -> str:
        return f"--dim_n {self.dim_n} --dim_k {self.dim_k} --seed {self.seed} --cipher_text {self.cipher_text}"


# The error a probe that ran and answered no (or a wrong) uuid gets. CapabilityCheck classifies
# only this failure by the probe's output (stderr and stdout): the other empty-uuid results (a sealed blob that failed
# authentication, a stdout that could not be parsed) are not the probe's answer.
UUID_MISMATCH_ERROR_PREFIX = "UUID mismatch"
ALL_CARDS_FAILED_ERROR_PREFIX = "All-cards GPU work-proof failed"

# Whose clock `ValidationResult.elapsed_seconds` is: the validator's around the SSH run, or the
# executor's own word for the step when the answer came through the local transport.
ELAPSED_SOURCE_VALIDATOR = "validator_wall_clock"
ELAPSED_SOURCE_EXECUTOR = "executor_reported"


@dataclass
class ValidationResult:
    """Result of GPU validation with detailed debugging information."""
    success: bool
    expected_uuid: str = ""
    returned_uuid: str = ""
    stdout: str = ""
    stderr: str = ""
    error_message: str = ""
    metrics: dict | None = None
    timed_out: bool = False
    # What the run measured, for the speed log only; no verdict reads these. `sealed` is True when
    # uuid and metrics came out of an authenticated sealed blob, False when they are the executor's
    # plaintext, None when no answer was judged. `elapsed_seconds` is the wall-clock of the run and
    # `elapsed_source` says whose clock it is.
    sealed: bool | None = None
    elapsed_seconds: float | None = None
    elapsed_source: str | None = None
    dim_n: int | None = None
    dim_k: int | None = None
    # True when the run failed on the validator's side (SSH, our cipher, our own exception), not
    # because of the executor's answer.
    validator_error: bool = False
    # DAH-6241: card index -> the sealed metrics the all-cards probe read off that card alone
    # (None when the probe did not run); device 0's own are in `metrics`.
    card_metrics: dict[int, dict] | None = None
    # The all-cards work-proof failed with no card answering at all (see AllCardsProbe.no_card_answered).
    all_cards_no_answer: bool = False
    # The all-cards work-proof failed and at least one card gave a wrong answer (DAH-6332).
    all_cards_wrong_answer: bool = False
    # DAH-7388: the validator's task time cut the all-cards work-proof short: no verdict either way
    all_cards_out_of_task_time: bool = False

    def __bool__(self) -> bool:
        """Allow using ValidationResult in boolean context for backward compatibility."""
        return self.success


@dataclass
class AllCardsProbe:
    """Outcome of the all-claimed-cards work-proof (DAH-2671 item 3).

    Honesty (validator-side only, never sent to the host): this proves N cards' worth of capacity
    existed in the window, NOT that the cards share one chassis — a relay to a genuine 8-GPU host
    still passes. Chassis-binding (NCCL) is a follow-on ticket. A card passes only with the right
    (sealed) answer to the challenge keyed to it alone.
    """

    passed: bool
    failure_reason: str
    elapsed_seconds: float
    over_wall_clock: bool
    per_card: list[dict]
    # the validator's task time, not the cards' work, ended the run: our budget, never charged to a card
    out_of_task_time: bool = False

    @property
    def no_card_answered(self) -> bool:
        """True when NO card answered (every card timed out, lost its channel or gave no answer); only then may
        CapabilityCheck apply its live-workload waiver. A wrong answer never qualifies. Rationale: DAH-6576."""
        return bool(self.per_card) and all(
            not c.get("ok") and c.get("reason") != "wrong_answer" for c in self.per_card
        )


def _not_probed(reason: str) -> AllCardsProbe:
    # a multi-card claim the probe could not run: no card proven, so not a pass
    return AllCardsProbe(
        passed=False, failure_reason=f"not probed: {reason}", elapsed_seconds=0.0, over_wall_clock=False, per_card=[]
    )


def allcards_wall_clock_seconds(gpu_model: str, sized_vram_mb: int) -> float:
    """Wall-clock bound for one wave of the all-cards work-proof: the time this model's card takes for the work it is
    sized to, with the margin (DAH-7388). A model without a calibrated rate gets the slowest calibrated rate, so its
    bound still grows with its work; for it the fixed 90 s is only a floor."""
    rate = matmul_proof_seconds_per_gb(gpu_model)
    if rate is not None:
        return round(MATMUL_ALLCARDS_WALL_CLOCK_MARGIN * rate * sized_vram_mb / 1024, 1)
    slowest = max(MATMUL_PROOF_SECONDS_PER_GB.values())
    return max(MATMUL_ALLCARDS_WALL_CLOCK_SECONDS, round(MATMUL_ALLCARDS_WALL_CLOCK_MARGIN * slowest * sized_vram_mb / 1024, 1))


class ValidationService:
    def __init__(self):
        """
        Constructor, differentiate miner vs validator libs.
        """
        self.wrapper = DMCompVerifyWrapper("/usr/lib/libdmcompverify.so")
        self.verifier_ptr = self.wrapper.DMCompVerify_new(10, 10)

    def encrypt_challenge(self, m_dim_n, m_dim_k, seed, machine_info, uuid):
        try:
            # Example of usage:
            # Create a new DMCompVerify object
            self.wrapper.setDimension(self.verifier_ptr, m_dim_n, m_dim_k)

            self.wrapper.generateChallenge(self.verifier_ptr, seed, machine_info, uuid)

            cipher_text = self.wrapper.getCipherText(self.verifier_ptr)
            return cipher_text
        except Exception as e:
            logger.error("Failed encrypt challenge request: %s", str(e))
            return ""
    
    def get_gpu_memory(self, machine_spec: dict) -> bool:
        """
        Check if machine has data center GPUs (A100, H100, H200 or similar with >40GB memory)
        A data center GPU, or Graphics Processing Unit, is a specialized electronic circuit that speeds up tasks in data centers. 
        GPUs are used to perform parallel processing, which is ideal for workloads that require simultaneous computations. 
        Args:
            machine_spec: Machine specification dictionary

        Returns:
            bool: is_data_center
        """
        if machine_spec.get("gpu", {}).get("count", 0) > 0:
            details = machine_spec["gpu"].get("details", [])
            if len(details) > 0:
                gpu_memory = details[0].get("capacity", 0)  # Memory in MB

                return gpu_memory

        return 0

    def get_max_matrix_dimensions(self, gpu_memory, dim_n):
        reserved_mb = min(
            MATMUL_VRAM_RESERVE_MAX_MB, max(MATMUL_VRAM_RESERVE_MIN_MB, gpu_memory // 4)
        )
        max_memory = (gpu_memory - reserved_mb) * (1024.0 ** 2)

        element_size = 8  # 8 bytes for double precision

        # Calculate maximum number of elements that can fit in the available memory
        max_elements = max_memory // element_size

        max_dim_k = max_elements // (2 * dim_n) - dim_n

        return max_dim_k

    async def _kill_remote_matmul(self, ssh_client, run_tag: str, log_extra: dict) -> bool:
        """True when the cancellation is complete (kill_runs exited 0): no run of `run_tag` can still start or hold VRAM."""
        # best-effort kill of the leaked matmul process so it stops holding GPU memory; only this validation's
        # (its run tag) in the executor's mount namespace, never another validation's on the same host. The launcher's
        # process group goes too, so a run cancelled while its script is still being written never starts a matmul.
        try:
            # SIGKILL: a SIGTERM can be ignored/slow on a wedged process; -9 is strictly
            # more reliable outside pure D-state (where no signal lands anyway)
            result = await ssh_client.run(
                executor_payload.kill_runs("matrix", executor_payload.MATRIX, run_tag), timeout=10, check=False
            )
            if result.exit_status == 0:
                return True
            logger.warning(_m(f"Remote matmul cancellation incomplete (exit {result.exit_status})", extra=get_extra_info(log_extra)))
            return False
        except Exception as e:
            logger.warning(
                _m(
                    f"Failed to kill remote matmul process: {e}",
                    extra=get_extra_info(log_extra),
                )
            )
            return False

    async def probe_all_claimed_cards(
        self, ssh_client, executor_info, default_extra: dict, machine_spec: dict, seconds_left: float | None = None
    ) -> AllCardsProbe | None:
        # concurrent per-card work-proof: one independent challenge per claimed card (own seed + own
        # uuid + own cipher), each pinned with CUDA_VISIBLE_DEVICES=<card UUID>, sized from the registry
        # SKU (not host self-report), aggregate timed on the validator. Returns None only for a single
        # claimed card, whose proof is the caller's single-card run; a multi-card claim it cannot run
        # (no card details, no registry size, our cipher failed) is a failed probe, never a skip.
        gpu = machine_spec.get("gpu", {}) or {}
        gpu_count = gpu.get("count", 0) or 0
        details = gpu.get("details", []) or []
        if gpu_count <= 1:
            return None
        # A multi-card claim the probe cannot size or key fails closed: skipping it would leave
        # cards 1..N-1 unproven (every model in GPU_MODEL_RATES has a registry size).
        if not details:
            return _not_probed(f"{gpu_count} cards claimed with no card details")
        gpu_model = details[0].get("name", "") or ""
        sized_vram_mb = matmul_probe_vram_mb(gpu_model, details[0].get("capacity"))
        if not sized_vram_mb:
            return _not_probed(f"no work-proof size for GPU model {gpu_model!r}")

        # one tag for every card's run of this attempt: the kill reaches these and nothing else
        run_tag = executor_payload.new_run_tag()

        # DAH-6241: one challenge per card, pinned to that card's UUID and keyed to it alone (the
        # executor's .so sees only that card), so each answer is sealed and its metrics are the card's
        card_uuids = [
            (details[index].get("uuid", "") or "") if index < len(details) else ""
            for index in range(gpu_count)
        ]
        waves = -(-gpu_count // MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
        wave_bound = allcards_wall_clock_seconds(gpu_model, sized_vram_mb)
        work_deadline = max(MATRIX_VERIFY_TIMEOUT_SECONDS, wave_bound)
        # the single-card run follows in the same task, so its own timeout is kept out of ours
        task_ends = None if seconds_left is None else time.monotonic() + seconds_left - MATRIX_VERIFY_TIMEOUT_SECONDS

        def card_deadline(runs_to_go: int) -> tuple[float, bool]:
            """(per-card deadline, set by task time rather than the card's work)."""
            if task_ends is None:
                return work_deadline, False
            fits = (task_ends - time.monotonic()) / (runs_to_go * waves)
            return (fits, True) if fits < work_deadline else (work_deadline, False)

        def log_cut_by_task_time() -> None:
            # one line per node and occurrence, so a node that keeps hitting it is visible before enforcement
            logger.warning(
                _m(
                    ALLCARDS_TASK_TIME_LOG,
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "gpu_model": gpu_model,
                            "gpu_count_claimed": gpu_count,
                            "task_seconds_left_at_start": None if seconds_left is None else round(seconds_left, 1),
                            "work_deadline_seconds": work_deadline,
                            "waves": waves,
                        }
                    ),
                )
            )

        card_timeout, by_task_time = card_deadline(runs_to_go=2)
        if card_timeout <= 0:
            log_cut_by_task_time()
            return AllCardsProbe(
                passed=False,
                failure_reason=f"not probed: {ALLCARDS_TASK_TIME_REASON} before the run",
                elapsed_seconds=0.0,
                over_wall_clock=False,
                per_card=[],
                out_of_task_time=True,
            )
        run = await self._run_all_cards(
            ssh_client, executor_info, run_tag, gpu_model, sized_vram_mb, card_uuids, default_extra, card_timeout
        )
        if run is None:
            return _not_probed("cipher text generation failed (native error)")
        per_card, elapsed = run
        wall_clock_threshold = wave_bound * waves
        timed_out = any(outcome["reason"] == "timeout" for outcome in per_card)
        # a slow run where every card answered right is retried the same way (DAH-6576)
        slow = elapsed > wall_clock_threshold and all(outcome["ok"] for outcome in per_card)
        # the whole run again, together, so the retry is as concurrent as the first try; only once the first run is
        # fully cancelled: a retry beside one that may still hold VRAM would measure the node against our own leftover,
        # so then the first run's result stands
        if (
            (timed_out or slow)
            and all(outcome["reason"] != "wrong_answer" for outcome in per_card)
            and await self._kill_remote_matmul(ssh_client, run_tag, {**default_extra, "retry": "all_cards"})
        ):
            # a fresh tag: the kill left the first one's cancel marker, which stops any run started under it
            run_tag = executor_payload.new_run_tag()
            card_timeout, by_task_time = card_deadline(runs_to_go=1)
            # no task time left for the retry the card is owed: the first run's timeouts are then ours too
            if card_timeout > 0:
                retry = await self._run_all_cards(
                    ssh_client, executor_info, run_tag, gpu_model, sized_vram_mb, card_uuids, default_extra, card_timeout
                )
                if retry is None:
                    return _not_probed("cipher text generation failed (native error)")
                per_card, elapsed = retry
                for outcome in per_card:
                    outcome["retried"] = True
                    if outcome["reason"] == "timeout":
                        outcome["reason"] = "timeout_after_retry"

        # a timeout under a deadline the task time set is our budget running out, not the card being slow: another
        # card answering in time does not prove this one stuck, since an honest card can be slower than its peers
        if by_task_time:
            for outcome in per_card:
                if outcome["reason"] in ("timeout", "timeout_after_retry"):
                    outcome["reason"] = ALLCARDS_TASK_TIME_REASON
        # no verdict only when every failed card ran out of our task time; any other failure is the node's
        out_of_task_time = any(outcome["reason"] == ALLCARDS_TASK_TIME_REASON for outcome in per_card) and all(
            outcome["ok"] or outcome["reason"] == ALLCARDS_TASK_TIME_REASON for outcome in per_card
        )
        if out_of_task_time:
            log_cut_by_task_time()

        failed_cards = [outcome for outcome in per_card if not outcome["ok"]]
        over_wall_clock = elapsed > wall_clock_threshold
        passed = not failed_cards and not over_wall_clock
        if out_of_task_time:
            failure_reason = f"not probed: {ALLCARDS_TASK_TIME_REASON} ({len(failed_cards)}/{gpu_count} card(s) unanswered)"
        elif failed_cards:
            failure_reason = f"{len(failed_cards)}/{gpu_count} card(s) failed device work-proof"
        elif over_wall_clock:
            failure_reason = (
                f"aggregate wall-clock {elapsed:.1f}s over {wall_clock_threshold}s "
                f"(serialisation on fewer real cards than claimed)"
            )
        else:
            failure_reason = ""

        log_extra = {
            **default_extra,
            "gpu_count_claimed": gpu_count,
            "gpu_model": gpu_model,
            "sized_vram_mb": sized_vram_mb,
            "elapsed_seconds": round(elapsed, 3),
            "wall_clock_threshold_seconds": wall_clock_threshold,
            "over_wall_clock": over_wall_clock,
            "per_card": per_card,
            "passed": passed,
            "out_of_task_time": out_of_task_time,
            "enforced": settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED,
        }
        log = logger.info if passed else logger.warning
        log(_m("All-cards GPU work-proof", extra=get_extra_info(log_extra)))

        if any(self._leaves_matmul_running(outcome) for outcome in per_card):
            # asyncssh's timeout only abandons the local wait; a timed-out remote matmul keeps
            # running and holding VRAM. The fatal single-card capability matmul runs next in this
            # same call, so sweep the orphans first or it OOMs on device 0 — mirrors the legacy path.
            await self._kill_remote_matmul(ssh_client, run_tag, log_extra)

        return AllCardsProbe(
            passed=passed,
            failure_reason=failure_reason,
            elapsed_seconds=elapsed,
            over_wall_clock=over_wall_clock,
            per_card=per_card,
            out_of_task_time=out_of_task_time,
        )

    async def _run_all_cards(
        self,
        ssh_client,
        executor_info,
        run_tag: str,
        gpu_model: str,
        sized_vram_mb: int,
        card_uuids: list[str],
        default_extra: dict,
        card_timeout: float,
    ) -> tuple[list[dict], float] | None:
        """Every claimed card's own challenge, concurrently, timed on the validator: (per-card
        outcomes, elapsed seconds), or None when our own cipher failed (nothing was sent)."""
        challenges: list[MatmulChallenge] = []
        for card_uuid in card_uuids:
            challenge = self._card_challenge(gpu_model, sized_vram_mb, card_uuid, default_extra)
            # A native error yields an empty cipher. Nothing is sent; the cards stay unproven, so the
            # probe fails closed, as the single-card path does on the same error.
            if challenge is None:
                for prepared in challenges:
                    prepared.close()
                logger.warning(
                    _m(
                        "All-cards matmul not run: cipher text generation failed (native error)",
                        extra=get_extra_info(default_extra),
                    )
                )
                return None
            challenges.append(challenge)

        # One SSH channel per card on a single connection, so the fan-out has to stay under the
        # executor's sshd MaxSessions (OpenSSH defaults to 10). A 12-14 card host would otherwise
        # push the tail channels into the ssh_error branch and read as a failed work-proof.
        gate = asyncio.Semaphore(MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)

        async def run_gated(index: int, challenge: MatmulChallenge) -> dict:
            async with gate:
                return await self._run_one_card(
                    ssh_client, executor_info, run_tag, index, challenge, card_uuids[index], timeout=card_timeout
                )

        start = time.perf_counter()
        try:
            per_card = await asyncio.gather(
                *(run_gated(index, challenge) for index, challenge in enumerate(challenges))
            )
        except asyncio.CancelledError:
            # the cycle's deadline or the fast path cancelled us: the remote matmuls keep the cards
            # busy into the next run, so kill them (shielded: a second cancel must not stop the kill)
            # and stay cancelled, as the single-card run does
            await asyncio.shield(
                self._kill_remote_matmul(ssh_client, run_tag, {**default_extra, "cancelled": "all_cards"})
            )
            raise
        finally:
            for challenge in challenges:
                challenge.close()
        return list(per_card), time.perf_counter() - start

    @staticmethod
    def _leaves_matmul_running(outcome: dict) -> bool:
        # the per-card failures where the remote matmul may still hold VRAM: a timeout abandons only
        # the local wait, and a channel that dies mid-run (ssh_error) leaves the process untouched
        reason = outcome.get("reason") or ""
        return reason in ("timeout", "timeout_after_retry", ALLCARDS_TASK_TIME_REASON) or reason.startswith("ssh_error")

    def _card_challenge(
        self, gpu_model: str, sized_vram_mb: int, card_uuid: str, default_extra: dict
    ) -> "MatmulChallenge | None":
        # the same machine_info a run pinned to one card builds (prepare_matmul_challenge with
        # gpu_uuid), so the executor's key matches and the answer comes back sealed
        machine_info = json.dumps(
            {"uuids": card_uuid, "gpu_count": 1, "gpu_model": name_reported_by_driver(gpu_model)}, sort_keys=True
        )
        params = VerifierParams()
        params.generate()
        params.dim_k = int(self.get_max_matrix_dimensions(sized_vram_mb, params.dim_n))
        gen_ptr = None
        try:
            gen_ptr = self.wrapper.DMCompVerify_new(10, 10)
            self.wrapper.setDimension(gen_ptr, params.dim_n, params.dim_k)
            self.wrapper.generateChallenge(gen_ptr, params.seed, machine_info, params.uuid)
            params.cipher_text = self.wrapper.getCipherText(gen_ptr) or ""
        except Exception as e:
            logger.error("Failed encrypt challenge request (all-cards): %s", str(e))
            params.cipher_text = ""
        challenge = MatmulChallenge(
            params=params,
            gen_ptr=gen_ptr,
            machine_info=machine_info,
            log_extra={**default_extra, "card_uuid": card_uuid},
            service=self,
        )
        if not params.cipher_text:
            challenge.close()
            return None
        return challenge

    async def _run_one_card(
        self,
        ssh_client,
        executor_info,
        run_tag: str,
        index: int,
        challenge: "MatmulChallenge",
        card_uuid: str = "",
        timeout: float = MATRIX_VERIFY_TIMEOUT_SECONDS,
    ) -> dict:
        # run the challenge pinned to one card (its UUID; the index when the card has none); a count
        # lie fails device selection here or serialises onto the one real card, caught by the
        # aggregate wall-clock. The command sent to the executor is unchanged except the
        # CUDA_VISIBLE_DEVICES env prefix, and never reveals which card/signal disagreed (anti-treadmill).
        pin = shlex.quote(card_uuid) if card_uuid else str(index)
        command = executor_payload.run_once(
            "matrix", executor_payload.MATRIX, str(challenge.params), env=f"CUDA_VISIBLE_DEVICES={pin} ", tag=run_tag
        )
        try:
            result = await ssh_client.run(command, timeout=timeout)
        except (TimeoutError, asyncssh.TimeoutError):
            return {"card_index": index, "ok": False, "reason": "timeout"}
        except Exception as e:
            return {"card_index": index, "ok": False, "reason": f"ssh_error: {e}"}

        exit_status = getattr(result, "exit_status", 0)
        stdout = getattr(result, "stdout", "") or ""
        if exit_status != 0:
            return {"card_index": index, "ok": False, "reason": f"exit_status={exit_status}"}
        if not stdout.strip():
            return {"card_index": index, "ok": False, "reason": "empty_output"}
        # The card passes only with the right answer to its own challenge (evaluate_matmul_output
        # also rejects a forged or missing seal from a seal-aware library). A card CUDA cannot see
        # still exits 0 and prints `UUID:  None`, so exit status alone proves nothing.
        try:
            judged = self.evaluate_matmul_output(
                challenge, stdout=stdout.strip(), stderr=(getattr(result, "stderr", "") or "").strip()
            )
        except Exception as e:
            logger.warning("All-cards per-card answer check failed: %s", str(e))
            return {"card_index": index, "ok": False, "reason": "validator_error"}
        if not judged.success:
            no_answer = (judged.error_message or "").startswith(UUID_MISMATCH_ERROR_PREFIX) and (
                (judged.returned_uuid or "").strip().lower() in ("", "none", "null")
            )
            return {
                "card_index": index,
                "ok": False,
                "reason": "no_answer" if no_answer else "wrong_answer",
                "error": (judged.error_message or "")[:200],
                "stderr_tail": (judged.stderr or "")[-200:],
            }
        outcome = {"card_index": index, "ok": True, "reason": ""}
        # DAH-6241: the card's sealed answer gives its own cc and SM count
        outcome["seal_ok"] = bool(judged.sealed)
        if outcome["seal_ok"] and judged.metrics:
            outcome["metrics"] = judged.metrics
        return outcome

    def prepare_matmul_challenge(
        self,
        machine_spec: dict,
        default_extra: dict,
        vram_budget_mb: int | None = None,
        gpu_uuid: str | None = None,
    ) -> "MatmulChallenge":
        """Size and encrypt one capability challenge; the caller decides how it reaches the executor.

        The SSH path runs `decrypt_challenge.py {challenge.params}` over the shell; the local path
        (liumd phase 1, `POST /verify`) sends the same four arguments in the intent. Either way
        the output comes back to `evaluate_matmul_output`, which holds the only pass/fail logic, so
        both transports are judged by one function. The returned object owns the generate-side
        seal key (`gen_ptr`): call `close()` once the output has been evaluated.
        """
        # vram_budget_mb (DAH-3011): size the matmul from min(card VRAM, budget) instead of the whole
        # card. Same challenge, seal and UUID check — a wrong/absent GPU or a spoofed UUID still
        # fails; only the "fill the card" capacity proof is deferred. None = today's full-card size.
        gpu_model = ""
        if machine_spec.get("gpu", {}).get("count", 0) > 0:
            details = machine_spec["gpu"].get("details", [])
            if len(details) > 0:
                gpu_model = details[0].get("name", "")

        gpu_details = machine_spec.get("gpu", {}).get("details", [])
        gpu_count = machine_spec.get("gpu", {}).get("count", 0)
        gpu_uuids = ','.join([detail.get('uuid', '') for detail in gpu_details])
        if gpu_uuid is not None:
            # A run pinned to one card: the executor's .so then sees only that card, so its key
            # is built from that card alone.
            gpu_uuids, gpu_count = gpu_uuid, 1

        # NOTE: machine_info MUST exactly match what the executor's libdmcompverify
        # reconstructs locally via getGPUInfo() — otherwise the hash-derived AES key
        # will not match and the executor's decrypt will fail. Adding any new field
        # to this JSON (e.g. gpu_capacity_mb) requires a corresponding change in the
        # .so's getGPUInfo(). The Python-side pre-check below uses gpu_capacity_mb
        # as a separate local variable; it is NEVER embedded into machine_info.
        gpu_info = {
            "uuids": gpu_uuids,
            "gpu_count": gpu_count,
            # a modded model's classified name is not what the executor's driver reports (DAH-5508)
            "gpu_model": name_reported_by_driver(gpu_model),
        }
        machine_info = json.dumps(gpu_info, sort_keys=True)

        # GPU model<->VRAM consistency is gated earlier in the pipeline by
        # GpuVramPrecheck (before the rented short-circuit), so it is NOT
        # repeated here. gpu_capacity_mb is still needed to size the matmul.
        gpu_capacity_mb = self.get_gpu_memory(machine_spec)
        if vram_budget_mb and gpu_capacity_mb:
            gpu_capacity_mb = min(gpu_capacity_mb, vram_budget_mb)

        verifier_params = VerifierParams()
        verifier_params.generate()
        verifier_params.dim_k = int(self.get_max_matrix_dimensions(gpu_capacity_mb, verifier_params.dim_n))

        # Generate the challenge on a dedicated per-call object (mirrors the legacy
        # encrypt_challenge flow, but its key is retained for the post-transport unseal).
        gen_ptr = None
        try:
            gen_ptr = self.wrapper.DMCompVerify_new(10, 10)
            self.wrapper.setDimension(gen_ptr, verifier_params.dim_n, verifier_params.dim_k)
            self.wrapper.generateChallenge(
                gen_ptr, verifier_params.seed, machine_info, verifier_params.uuid
            )
            verifier_params.cipher_text = self.wrapper.getCipherText(gen_ptr) or ""
        except Exception as e:
            logger.error("Failed encrypt challenge request: %s", str(e))
            verifier_params.cipher_text = ""

        log_extra = {
            **default_extra,
            "dim_n": verifier_params.dim_n,
            "dim_k": verifier_params.dim_k,
            "sized_vram_mb": gpu_capacity_mb,
            "seed": verifier_params.seed,
            "uuid": verifier_params.uuid,
            "cipher_text": verifier_params.cipher_text,
            "machine_info": machine_info,
        }
        return MatmulChallenge(
            params=verifier_params, gen_ptr=gen_ptr, machine_info=machine_info, log_extra=log_extra, service=self
        )

    def evaluate_matmul_output(
        self,
        challenge: "MatmulChallenge",
        *,
        stdout: str,
        stderr: str = "",
    ) -> ValidationResult:
        """Judge the executor's `decrypt_challenge.py` output — the one place that decides.

        `stdout`/`stderr` are the process's, however they travelled (SSH capture or the `/verify`
        result document). The sealed blob is authoritative and is unsealed with THIS challenge's
        generate-side key, so a transport cannot change the verdict.
        """
        verifier_params = challenge.params
        gen_ptr = challenge.gen_ptr
        log_extra = challenge.log_extra
        stdout = stdout.strip()
        stderr = stderr.strip() if stderr else ""

        # Extract the result from stdout. Prefer the combined RESULT_JSON marker
        # (carries uuid + TFLOPS metrics); fall back to the legacy "UUID:" line for
        # backward compatibility with older executors. A malformed RESULT_JSON also
        # falls back to the legacy line rather than failing the check. The library
        # prints many debug lines, so we take the LAST RESULT_JSON match.
        metrics = None
        sealed_blob = ""
        try:
            lines = stdout.splitlines()
            result_json_line = next(
                (line for line in reversed(lines) if line.startswith("RESULT_JSON:")),
                None,
            )
            uuid = ""
            if result_json_line is not None:
                try:
                    parsed = json.loads(result_json_line[len("RESULT_JSON:"):].strip())
                except (ValueError, TypeError):
                    parsed = None
                # Only trust a well-formed object carrying a *string* uuid. Stdout is
                # miner-controlled, so a crafted uuid of list/int/dict type must fall
                # back to the legacy UUID: line rather than erroring out the whole
                # check. (UUID comparison stays fail-closed regardless.)
                if isinstance(parsed, dict) and isinstance(parsed.get("uuid"), str):
                    uuid = parsed["uuid"].strip()
                    metrics = parsed.get("metrics")
                    # The sealed blob (when present) is authoritative; verified below.
                    if isinstance(parsed.get("sealed"), str):
                        sealed_blob = parsed["sealed"]
                else:
                    result_json_line = None  # malformed/unusable → fall through to legacy parse
            if result_json_line is None:
                uuid_line = next((line for line in lines if line.startswith("UUID:")), None)
                uuid = uuid_line.split("UUID:")[1].strip() if uuid_line else ""
        except Exception as e:
            error_msg = f"Failed to extract UUID from stdout: {str(e)}"
            logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
            return ValidationResult(
                success=False,
                expected_uuid=verifier_params.uuid,
                returned_uuid="",
                stdout=stdout,
                stderr=stderr,
                error_message=error_msg
            )

        # Anti-spoof gate: when the executor returns a sealed (authenticated-encrypted)
        # blob, it is AUTHORITATIVE. We decrypt it with OUR generate-side key and take
        # uuid+metrics from inside, so a miner who only edits the (untrusted) Python
        # wrapper cannot forge or inflate the result. If a sealed blob is present but
        # fails authentication, we REJECT — we do not fall back to the miner-controlled
        # plaintext line. An executor that sends no blob fails here when our library can
        # unseal (below); only a validator library without unseal still reads the plaintext.
        if getattr(self.wrapper, "_has_sealed", False) and sealed_blob:
            inner = self.wrapper.unsealResult(gen_ptr, sealed_blob)
            inner_obj = None
            if inner:
                try:
                    inner_obj = json.loads(inner)
                except (ValueError, TypeError):
                    inner_obj = None
            if not isinstance(inner_obj, dict) or not isinstance(inner_obj.get("uuid"), str):
                error_msg = "Sealed result failed authentication (tampered/forged executor output)"
                logger.error(_m("Matrix Multiplication Verification Failed", extra=get_extra_info({**log_extra, "error": error_msg})))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    returned_uuid="",
                    stdout=stdout,
                    stderr=stderr,
                    error_message=error_msg,
                )
            # Authenticated: these override anything in the plaintext line.
            uuid = inner_obj["uuid"].strip()
            metrics = inner_obj.get("metrics")
        elif getattr(self.wrapper, "_has_sealed", False) and (
            uuid in verifier_params.uuid.split(",")
        ):
            # A seal-aware library got no sealed blob: the uuid and metrics are the executor's plaintext,
            # which its own wrapper can edit, and the metrics reach the published specs. Only a
            # matching plaintext uuid is a real answer that skipped the seal; a probe that never
            # answered (out of memory, `sealed: null`) falls through to the mismatch below, which
            # the capability check can still waive for a busy GPU.
            logger.warning(_m("MATMUL_RESULT_UNSEALED", extra=get_extra_info(log_extra)))
            return ValidationResult(
                success=False,
                expected_uuid=verifier_params.uuid,
                returned_uuid="",
                stdout=stdout,
                stderr=stderr,
                error_message="Unsealed result from a seal-aware verifier",
                sealed=False,
            )

        try:
            uuid_array = verifier_params.uuid.split(",")
            if uuid in uuid_array:
                logger.info(_m("Matrix Multiplication Verification Succeed", extra=get_extra_info(log_extra)))
                return ValidationResult(
                    success=True,
                    expected_uuid=verifier_params.uuid,
                    returned_uuid=uuid,
                    stdout=stdout,
                    stderr=stderr,
                    metrics=metrics,
                    sealed=self._answer_was_sealed(sealed_blob),
                    dim_n=verifier_params.dim_n,
                    dim_k=verifier_params.dim_k,
                )
            else:
                error_msg = (
                    f"{UUID_MISMATCH_ERROR_PREFIX}: "
                    f"expected '{verifier_params.uuid}', got '{uuid}'"
                )
                logger.error(_m("Matrix Multiplication Verification Failed", extra=get_extra_info({**log_extra, "returned_uuid": uuid, "error": error_msg})))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    returned_uuid=uuid,
                    stdout=stdout,
                    stderr=stderr,
                    error_message=error_msg,
                    metrics=metrics,
                    sealed=self._answer_was_sealed(sealed_blob),
                    dim_n=verifier_params.dim_n,
                    dim_k=verifier_params.dim_k,
                )
        except Exception as e:
            # only the executor's answer is read here, so a failure is theirs, not a validator_error
            error_msg = f"Error during UUID verification: {str(e)}"
            logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
            return ValidationResult(
                success=False,
                expected_uuid=verifier_params.uuid,
                returned_uuid=uuid if 'uuid' in locals() else "",
                stdout=stdout,
                stderr=stderr,
                error_message=error_msg,
            )

    def _answer_was_sealed(self, sealed_blob: str) -> bool:
        """True when the judged uuid and metrics came out of the sealed blob. A blob that fails
        authentication never gets this far: `evaluate_matmul_output` rejects it first."""
        return bool(sealed_blob) and bool(getattr(self.wrapper, "_has_sealed", False))

    async def validate_gpu_model_and_process_job(
        self,
        ssh_client,
        executor_info,
        default_extra: dict,
        machine_spec: dict,
        vram_budget_mb: int | None = None,
        probe_all_cards: bool = True,
        gpu_uuid: str | None = None,
        seconds_left: float | None = None,
    ) -> ValidationResult:
        # The SSH transport of the capability matmul: prepare_matmul_challenge → one remote
        # `decrypt_challenge.py` run → evaluate_matmul_output. The local transport (checks/
        # local_verify.py) calls the same two functions around `POST /verify`.
        # DAH-2671 item 3: all-claimed-cards work-proof. Shadow (MATMUL_ALLCARDS_CHECK_ENABLED
        # without enforcement) logs timing + per-card outcome and NEVER changes the returned result;
        # enforcement fails any claimed card without its own right answer, and the aggregate
        # wall-clock. Only a single-card host skips it (probe returns None): the single-card run
        # below is that card's proof. A filler-node sample runs beside the filler, so it pins one
        # card per sample instead (checks/capability.py, enforced there).
        all_cards = None
        if settings.MATMUL_ALLCARDS_CHECK_ENABLED and probe_all_cards:
            all_cards = await self.probe_all_claimed_cards(
                ssh_client, executor_info, default_extra, machine_spec, seconds_left=seconds_left
            )
            if (
                settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED
                and all_cards is not None
                and not all_cards.passed
            ):
                # cut short by our own task time: no verdict either way, never a pass on the single-card run
                # (capability reports it as not run on the validator, and the stored listing stands)
                return ValidationResult(
                    success=False,
                    error_message=f"{ALL_CARDS_FAILED_ERROR_PREFIX}: {all_cards.failure_reason}",
                    all_cards_no_answer=all_cards.no_card_answered and not all_cards.out_of_task_time,
                    all_cards_wrong_answer=any(c.get("reason") == "wrong_answer" for c in all_cards.per_card),
                    all_cards_out_of_task_time=all_cards.out_of_task_time,
                )

        # Per-call verifier object: its key MUST survive the SSH round-trip so we can
        # unseal the executor's authenticated response. A shared object would be clobbered
        # by concurrent validations across the `await` below. Freed in `finally`.
        challenge = None
        try:
            run_tag = executor_payload.new_run_tag()
            challenge = self.prepare_matmul_challenge(
                machine_spec, default_extra, vram_budget_mb, gpu_uuid=gpu_uuid
            )
            verifier_params = challenge.params
            log_extra = challenge.log_extra

            # Short-circuit if encrypt_challenge returned empty. This happens when
            # the native call raised. No point SSHing an empty cipher to the
            # executor — it would surface as a misleading "UUID mismatch" downstream.
            if not verifier_params.cipher_text:
                error_msg = "Cipher text generation failed (native error)"
                logger.warning(_m(error_msg, extra=get_extra_info(log_extra)))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    error_message=error_msg,
                    validator_error=True,
                )

            # gpu_uuid comes from host-reported specs, so it is quoted
            env = f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu_uuid)} " if gpu_uuid is not None else ""
            command = executor_payload.run_once(
                "matrix", executor_payload.MATRIX, f"{verifier_params}", env=env, tag=run_tag
            )

            logger.info(_m("Matrix Multiplication Python Script Command", extra=get_extra_info(log_extra)))

            # Run the script
            run_started = time.perf_counter()
            try:
                result = await ssh_client.run(command, timeout=MATRIX_VERIFY_TIMEOUT_SECONDS)
            except (TimeoutError, asyncssh.TimeoutError):
                # asyncssh's timeout only abandons the local wait — the remote process keeps
                # running and holding GPU memory, so it must be killed explicitly.
                error_msg = (
                    f"Matrix multiplication timed out after {MATRIX_VERIFY_TIMEOUT_SECONDS}s"
                )
                logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
                await self._kill_remote_matmul(ssh_client, run_tag, log_extra)
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    error_message=error_msg,
                    timed_out=True,
                )
            except asyncio.CancelledError:
                # DAH-4366: the fast path cancels this lane when the host lane fails first. The
                # remote matmul would keep the GPU busy into the next cycle's retry, so kill it
                # (shielded, a second cancel must not stop the kill) and stay cancelled.
                await asyncio.shield(self._kill_remote_matmul(ssh_client, run_tag, log_extra))
                raise
            except Exception as e:
                error_msg = f"Failed to execute SSH command: {str(e)}"
                logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    error_message=error_msg,
                    validator_error=True,
                )

            logger.info(f"matmul run {run_tag}: {result}")

            if result is None:
                error_msg = "GPU model validation job failed: result is None"
                logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    error_message=error_msg,
                    validator_error=True,
                )

            try:
                stdout = result.stdout.strip()
                stderr = result.stderr.strip() if hasattr(result, 'stderr') else ""
            except AttributeError:
                error_msg = "Result object missing stdout attribute"
                logger.error(_m(error_msg, extra=get_extra_info(log_extra)))
                return ValidationResult(
                    success=False,
                    expected_uuid=verifier_params.uuid,
                    error_message=error_msg,
                    validator_error=True,
                )

            run_seconds = time.perf_counter() - run_started
            judged = self.evaluate_matmul_output(challenge, stdout=stdout, stderr=stderr)
            # The validator's own clock around the remote run: SSH round trip, process start,
            # allocation, the challenge and the node's benchmark together.
            judged.elapsed_seconds = run_seconds
            judged.elapsed_source = ELAPSED_SOURCE_VALIDATOR
            if all_cards is not None:
                judged.card_metrics = {
                    outcome["card_index"]: outcome["metrics"]
                    for outcome in all_cards.per_card
                    if outcome.get("metrics")
                }
            return judged

        except Exception as e:
            error_msg = f"Unexpected error in validate_gpu_model_and_process_job: {str(e)}"
            logger.error(_m(error_msg, extra=default_extra))
            return ValidationResult(
                success=False,
                error_message=error_msg,
                validator_error=True,
            )
        finally:
            # Always release the per-call verifier object (it held the seal key).
            if challenge is not None:
                challenge.close()


@dataclass
class MatmulChallenge:
    """One prepared capability challenge and the key that judges its answer (see
    `ValidationService.prepare_matmul_challenge`)."""

    params: VerifierParams
    gen_ptr: object
    machine_info: str
    log_extra: dict
    service: ValidationService

    def close(self) -> None:
        if self.gen_ptr is not None:
            try:
                self.service.wrapper.free(self.gen_ptr)
            except Exception as exc:
                # The native free failing leaks one generator; nothing to roll back, the verdict stands.
                logger.warning(
                    _m(
                        "Matmul challenge generator free failed",
                        extra=get_extra_info({**self.log_extra, "error": str(exc)}),
                    )
                )
            self.gen_ptr = None
