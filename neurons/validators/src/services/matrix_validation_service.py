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
    matmul_memory_mb,
    matmul_probe_vram_mb,
    matmul_proof_seconds_per_gb,
    name_reported_by_driver,
)

logger = logging.getLogger(__name__)
_rng = secrets.SystemRandom()

# Hard cap on the remote matmul run. Real runs finish in 4-27s; without a cap a wedged
# GPU (e.g. VRAM held by an orphaned container, DAH-2364) hangs the whole pipeline until
# the outer JOB_TIME_OUT cancellation, which dies silently without a reason_code (DAH-2365).
MATRIX_VERIFY_TIMEOUT_SECONDS = 120

# DAH-2671 item 3: aggregate wall-clock (seconds) per wave of MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS cards for the
# all-claimed-cards work-proof; a 9-14 card host runs in two waves (the gate below). Rationale: DAH-6576.
# DAH-7388: a calibrated model's wave gets MARGIN x its slowest honest pass for the work it is sized to
# (gpu_spec_table.MATMUL_PROOF_SECONDS_PER_GB), never more than the fixed bound; an uncalibrated model keeps the fixed
# bound. The margin is under 2 (reasoning on the ticket).
MATMUL_ALLCARDS_WALL_CLOCK_SECONDS = 90
MATMUL_ALLCARDS_WALL_CLOCK_MARGIN = 1.5

# Cards probed at once. Each card takes an SSH channel on one connection and MAX_GPU_COUNT is 14,
# while OpenSSH defaults to MaxSessions 10 — 8 keeps the concurrency signal (a count lie still
# serialises) and stays clear of that ceiling on the widest honest hosts.
MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS = 8

# A run with a timeout and no wrong answer is retried once as a whole, after the first run's processes are killed;
# the retry decides, and a card that times out again fails (`timeout_after_retry`). Worst case: two runs of
# MATRIX_VERIFY_TIMEOUT_SECONDS per wave plus the kill in between. Rationale: DAH-6576.
MATMUL_KILL_TIMEOUT_SECONDS = 10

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
        # executor-controlled both ways: bytes that cannot encode or decode must fail authentication, not raise
        result_ptr = self._lib.unsealResult(verifier_ptr, sealed_hex.encode('utf-8', 'replace'))
        if result_ptr:
            value = c_char_p(result_ptr).value
            return value.decode('utf-8', 'replace') if value else ""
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
# CUDA's messages for a card that is there but held by another workload: its memory (cudaErrorMemoryAllocation) or,
# in EXCLUSIVE_PROCESS compute mode, the whole card (cudaErrorDevicesUnavailable). Lowercase.
GPU_HELD_BY_ANOTHER_WORKLOAD_MARKERS = ("out of memory", "busy or unavailable")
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
    # The all-cards work-proof this run made (None: one card, or not asked for); CapabilityCheck judges a failed one
    # card by card (checks/capability.py `judge_all_cards`), DAH-6332 reads its `wrong_answer`, and its `card_refused`
    # (enforced or not) revokes the rental probe pass.
    all_cards: "AllCardsProbe | None" = None
    # Unlike validator_error, excludes transport failures and missing executor output.
    validator_local_error: bool = False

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
    # the SSH connection to the node was closed when the run ended (not just one card's channel)
    connection_closed: bool = False
    cipher_failed: bool = False

    @property
    def validator_local_error(self) -> bool:
        """Only our cipher or evaluation failed. Any independent verdict takes precedence."""
        if self.passed or self.over_wall_clock:
            return False
        if not self.per_card:
            return self.cipher_failed
        failures = [c for c in self.per_card if not c.get("ok")]
        return bool(failures) and all(c.get("reason") == "validator_error" for c in failures)

    @property
    def wrong_answer(self) -> bool:
        """A card answered its challenge wrong: never waived or deferred."""
        return any(c.get("reason") == "wrong_answer" for c in self.per_card)

    @property
    def unanswered_cards(self) -> list[int]:
        """The cards that failed without a wrong answer (no answer, a timeout, a lost channel, no exit status)."""
        return [c["card_index"] for c in self.per_card if not c.get("ok") and c.get("reason") != "wrong_answer"]

    @property
    def channel_cut_on_live_connection(self) -> bool:
        """A card's run lost its channel (an SSH error, or no exit status) while the connection stayed open. A card a
        workload holds answers late, wrong or out of memory; it does not close its channel, so this is never waived."""
        return not self.connection_closed and any(
            not c.get("ok") and ((c.get("reason") or "").startswith("ssh_error") or c.get("reason") == "exit_status=None")
            for c in self.per_card
        )

    @property
    def connection_lost(self) -> bool:
        """The SSH connection to the whole node was lost: every card's run raised an SSH error, or the connection itself
        was closed when the run ended and every card that failed lost its run to it (an SSH error, or no exit status:
        asyncssh ends a run pending on an aborted connection with exit_status None, not an exception). One card's
        channel failing on a live connection, or a run that ended without an exit status there, is the card's verdict."""
        failed = [c for c in self.per_card if not c.get("ok")]
        if not failed:
            return False
        reasons = [c.get("reason") or "" for c in failed]
        if not self.connection_closed:
            return len(failed) == len(self.per_card) and all(r.startswith("ssh_error") for r in reasons)
        return all(r.startswith("ssh_error") or r == "exit_status=None" for r in reasons)

    @property
    def card_refused(self) -> bool:
        """A claimed card the node itself could not run the challenge on (CUDA cannot select it, it gave no or a
        wrong answer), as a card it lists but does not have does. Not a timeout (a slow model) or our side."""
        return any(
            not c.get("ok") and c.get("reason") not in _NOT_THE_NODES_REFUSAL
            and not str(c.get("reason", "")).startswith("ssh_error")
            for c in self.per_card
        )


@dataclass
class AllCardsPlan:
    """The per-card challenges one all-cards attempt uses; `close()` releases their seal keys."""

    gpu_model: str
    sized_vram_mb: int
    card_uuids: list[str]
    challenges: list["MatmulChallenge"]

    def close(self) -> None:
        for challenge in self.challenges:
            challenge.close()


# per-card outcomes that say nothing against the card being there: slowness, the transport, our own error. A busy
# card is a refusal too; it costs at most one probe per interval (revoke_rental_probe_pass_for_card_refusal)
_NOT_THE_NODES_REFUSAL = frozenset({"timeout", "timeout_after_retry", "validator_error"})


def _not_probed(reason: str, *, cipher_failed: bool = False) -> AllCardsProbe:
    # a multi-card claim the probe could not run: no card proven, so not a pass
    return AllCardsProbe(
        passed=False,
        failure_reason=f"not probed: {reason}",
        elapsed_seconds=0.0,
        over_wall_clock=False,
        per_card=[],
        cipher_failed=cipher_failed,
    )


def allcards_wall_clock_seconds(gpu_model: str, sized_vram_mb: int) -> float:
    """Wall-clock bound for one wave of the all-cards work-proof: the margin over this model's slowest honest pass for
    the work it is sized to, capped at the fixed bound (DAH-7388). A model with no calibrated rate keeps the fixed bound."""
    rate = matmul_proof_seconds_per_gb(gpu_model)
    if rate is None:
        return MATMUL_ALLCARDS_WALL_CLOCK_SECONDS
    return min(MATMUL_ALLCARDS_WALL_CLOCK_SECONDS, round(MATMUL_ALLCARDS_WALL_CLOCK_MARGIN * rate * sized_vram_mb / 1024, 1))


def allcards_wall_clock_thresholds(plan: "AllCardsPlan") -> tuple[float, float]:
    """(deciding bound, per-model bound) for the whole run. The fixed bound decides; the per-model one is only logged
    (statistics, Mikhail on DAH-7388 14 Dec)."""
    waves = -(-len(plan.card_uuids) // MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
    model_wall_clock_threshold = allcards_wall_clock_seconds(plan.gpu_model, plan.sized_vram_mb) * waves
    return MATMUL_ALLCARDS_WALL_CLOCK_SECONDS * waves, model_wall_clock_threshold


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
                executor_payload.kill_runs("matrix", executor_payload.MATRIX, run_tag),
                timeout=MATMUL_KILL_TIMEOUT_SECONDS,
                check=False,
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

    def prepare_all_cards(
        self, machine_spec: dict, default_extra: dict
    ) -> AllCardsPlan | AllCardsProbe | None:
        """One challenge per claimed card, or the reason the claim cannot be probed. None = single card."""
        gpu = machine_spec.get("gpu", {}) or {}
        gpu_count = gpu.get("count", 0) or 0
        details = gpu.get("details", []) or []
        if gpu_count <= 1:
            return None
        if not details:
            return _not_probed(f"{gpu_count} cards claimed with no card details")
        gpu_model = details[0].get("name", "") or ""
        sized_vram_mb = matmul_probe_vram_mb(gpu_model, details[0].get("capacity"))
        if not sized_vram_mb:
            return _not_probed(f"no work-proof size for GPU model {gpu_model!r}")
        card_uuids = [
            (details[index].get("uuid", "") or "") if index < len(details) else ""
            for index in range(gpu_count)
        ]
        challenges: list["MatmulChallenge"] = []
        for card_uuid in card_uuids:
            challenge = self._card_challenge(gpu_model, sized_vram_mb, card_uuid, default_extra)
            if challenge is None:
                for prepared in challenges:
                    prepared.close()
                logger.warning(
                    _m(
                        "All-cards matmul not run: cipher text generation failed (native error)",
                        extra=get_extra_info(default_extra),
                    )
                )
                return _not_probed("cipher text generation failed (native error)", cipher_failed=True)
            challenges.append(challenge)
        return AllCardsPlan(gpu_model, sized_vram_mb, card_uuids, challenges)

    def judge_all_cards(
        self, plan: AllCardsPlan, per_card: list[dict], elapsed: float
    ) -> AllCardsProbe:
        """Judge the per-card outcomes one transport returned; the only all-cards verdict logic."""
        gpu_count = len(plan.card_uuids)
        wall_clock_threshold, _ = allcards_wall_clock_thresholds(plan)
        failed_cards = [outcome for outcome in per_card if not outcome["ok"]]
        over_wall_clock = elapsed > wall_clock_threshold
        passed = not failed_cards and not over_wall_clock
        if failed_cards:
            failure_reason = f"{len(failed_cards)}/{gpu_count} card(s) failed device work-proof"
        elif over_wall_clock:
            failure_reason = (
                f"aggregate wall-clock {elapsed:.1f}s over {wall_clock_threshold}s "
                "(serialisation on fewer real cards than claimed)"
            )
        else:
            failure_reason = ""
        return AllCardsProbe(
            passed=passed,
            failure_reason=failure_reason,
            elapsed_seconds=elapsed,
            over_wall_clock=over_wall_clock,
            per_card=per_card,
        )

    def judge_card_output(
        self,
        index: int,
        challenge: "MatmulChallenge",
        *,
        status: str,
        stdout: str = "",
        stderr: str = "",
        exit_status: int | None = None,
        reason: str | None = None,
    ) -> dict:
        """Judge one card's raw output; both transports use this and only this."""
        if status not in {"ok", "failed", "timeout", "skipped", "missing"}:
            status, reason = "failed", "malformed_status"
        if isinstance(exit_status, bool) or (
            exit_status is not None and not isinstance(exit_status, int)
        ):
            status, reason = "failed", "malformed_exit_status"
        if status == "ok" and exit_status not in (None, 0):
            status, reason = "failed", f"exit_status={exit_status}"
        stdout = (stdout or "").strip()
        stderr = (stderr or "").strip()
        output = f"{stderr}\n{stdout}".lower()
        vram_busy = any(marker in output for marker in GPU_HELD_BY_ANOTHER_WORKLOAD_MARKERS)
        if status == "timeout":
            return {"card_index": index, "ok": False, "reason": "timeout"}
        if status == "missing":
            return {"card_index": index, "ok": False, "reason": "missing"}
        if status != "ok":
            if reason is None:
                if vram_busy:
                    reason = "vram_busy"
                elif exit_status is not None:
                    reason = f"exit_status={exit_status}"
                else:
                    reason = f"step_{status}"
            return {"card_index": index, "ok": False, "reason": reason[:100]}
        if not stdout:
            return {"card_index": index, "ok": False, "reason": "empty_output"}
        try:
            judged = self.evaluate_matmul_output(challenge, stdout=stdout, stderr=stderr)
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
                "reason": ("vram_busy" if vram_busy else "no_answer") if no_answer else "wrong_answer",
                "error": (judged.error_message or "")[:200],
                "stderr_tail": (judged.stderr or "")[-200:],
            }
        outcome = {"card_index": index, "ok": True, "reason": ""}
        outcome["seal_ok"] = bool(judged.sealed)
        if outcome["seal_ok"] and judged.metrics:
            outcome["metrics"] = judged.metrics
        return outcome

    def judge_primary(
        self,
        challenge: "MatmulChallenge",
        *,
        stdout: str,
        stderr: str,
        elapsed_seconds: float | None,
        elapsed_source: str,
        all_cards: AllCardsProbe | None = None,
    ) -> ValidationResult:
        """Judge the primary card's raw output; both transports use this and only this."""
        stdout, stderr = (stdout or "").strip(), (stderr or "").strip()
        try:
            judged = self.evaluate_matmul_output(challenge, stdout=stdout, stderr=stderr)
        except Exception:
            # Malformed executor answers are returned as failed judgements by the evaluator.
            logger.exception("Primary matmul evaluator raised")
            return ValidationResult(
                success=False,
                validator_error=True,
                validator_local_error=bool(stdout),
                error_message="Matmul evaluator failed",
            )
        judged.elapsed_seconds = elapsed_seconds
        judged.elapsed_source = elapsed_source
        if all_cards is not None:
            judged.all_cards = all_cards
            judged.card_metrics = {
                outcome["card_index"]: outcome["metrics"]
                for outcome in all_cards.per_card
                if outcome.get("metrics")
            }
        return judged

    def all_cards_failure(self, all_cards: AllCardsProbe | None) -> ValidationResult | None:
        if (
            settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED
            and all_cards is not None
            and not all_cards.passed
        ):
            return ValidationResult(
                success=False,
                error_message=f"{ALL_CARDS_FAILED_ERROR_PREFIX}: {all_cards.failure_reason}",
                validator_local_error=all_cards.validator_local_error,
                all_cards=all_cards,
            )
        return None

    async def probe_all_claimed_cards(
        self, ssh_client, executor_info, default_extra: dict, machine_spec: dict
    ) -> AllCardsProbe | None:
        # The SSH transport of the all-cards plan. The liumd transport prepares the same plan and
        # feeds the same judge; only this runner and its retry are SSH-specific.
        plan = self.prepare_all_cards(machine_spec, default_extra)
        if plan is None or isinstance(plan, AllCardsProbe):
            return plan
        run_tag = executor_payload.new_run_tag()
        per_card, elapsed = await self._run_all_cards(
            ssh_client, executor_info, run_tag, plan, default_extra
        )
        gpu_count = len(plan.card_uuids)
        wall_clock_threshold, model_wall_clock_threshold = allcards_wall_clock_thresholds(plan)
        first_attempt = None
        timed_out = any(outcome["reason"] == "timeout" for outcome in per_card)
        slow = elapsed > wall_clock_threshold and all(outcome["ok"] for outcome in per_card)
        if (
            (timed_out or slow)
            and all(outcome["reason"] != "wrong_answer" for outcome in per_card)
            and await self._kill_remote_matmul(
                ssh_client, run_tag, {**default_extra, "retry": "all_cards"}
            )
        ):
            first_attempt = self.judge_all_cards(plan, per_card, elapsed)
            retry_plan = self.prepare_all_cards(machine_spec, default_extra)
            if isinstance(retry_plan, AllCardsProbe):
                return first_attempt if retry_plan.validator_local_error else retry_plan
            if retry_plan is None:
                return _not_probed("all-cards plan disappeared on retry")
            run_tag = executor_payload.new_run_tag()
            per_card, elapsed = await self._run_all_cards(
                ssh_client, executor_info, run_tag, retry_plan, default_extra
            )
            for outcome in per_card:
                outcome["retried"] = True
                if outcome["reason"] == "timeout":
                    outcome["reason"] = "timeout_after_retry"

        probe = self.judge_all_cards(plan, per_card, elapsed)
        log_extra = {
            **default_extra,
            "gpu_count_claimed": gpu_count,
            "gpu_model": plan.gpu_model,
            "sized_vram_mb": plan.sized_vram_mb,
            "elapsed_seconds": round(elapsed, 3),
            "wall_clock_threshold_seconds": wall_clock_threshold,
            "over_wall_clock": probe.over_wall_clock,
            "model_wall_clock_threshold_seconds": model_wall_clock_threshold,
            "over_model_wall_clock": elapsed > model_wall_clock_threshold,
            "per_card": per_card,
            "passed": probe.passed,
            "enforced": settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED,
        }
        log = logger.info if probe.passed else logger.warning
        log(_m("All-cards GPU work-proof", extra=get_extra_info(log_extra)))

        is_closed = getattr(ssh_client, "is_closed", None)
        probe.connection_closed = bool(callable(is_closed) and is_closed())
        if any(self._leaves_matmul_running(outcome) for outcome in per_card):
            await self._kill_remote_matmul(ssh_client, run_tag, log_extra)
        # A broken validator on retry cannot erase the original timeout or wall-clock verdict.
        if first_attempt is not None and probe.validator_local_error:
            return first_attempt
        return probe

    async def _run_all_cards(
        self, ssh_client, executor_info, run_tag: str, plan: AllCardsPlan, default_extra: dict
    ) -> tuple[list[dict], float]:
        """Run every prepared card challenge over SSH; the plan's challenges are closed here."""
        gate = asyncio.Semaphore(MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)

        async def run_gated(index: int, challenge: "MatmulChallenge") -> dict:
            async with gate:
                return await self._run_one_card(
                    ssh_client, executor_info, run_tag, index, challenge, plan.card_uuids[index]
                )

        start = time.perf_counter()
        try:
            per_card = await asyncio.gather(
                *(run_gated(index, challenge) for index, challenge in enumerate(plan.challenges))
            )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._kill_remote_matmul(
                    ssh_client, run_tag, {**default_extra, "cancelled": "all_cards"}
                )
            )
            raise
        finally:
            plan.close()
        return list(per_card), time.perf_counter() - start

    @staticmethod
    def _leaves_matmul_running(outcome: dict) -> bool:
        # the per-card failures where the remote matmul may still hold VRAM: a timeout abandons only
        # the local wait, and a channel that dies mid-run (ssh_error) leaves the process untouched
        reason = outcome.get("reason") or ""
        return reason in ("timeout", "timeout_after_retry") or reason.startswith("ssh_error")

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
            result = await ssh_client.run(command, timeout=MATRIX_VERIFY_TIMEOUT_SECONDS)
        except (TimeoutError, asyncssh.TimeoutError):
            return {"card_index": index, "ok": False, "reason": "timeout"}
        except Exception as e:
            return {"card_index": index, "ok": False, "reason": f"ssh_error: {e}"}

        exit_status = getattr(result, "exit_status", 0)
        if exit_status is None and getattr(result, "exit_signal", None) is None and ssh_client.is_closed() is True:
            # the connection is gone, so this is the transport, not the card's answer
            return {"card_index": index, "ok": False, "reason": "ssh_error: channel closed with no exit status"}
        stdout = getattr(result, "stdout", "") or ""
        stderr = getattr(result, "stderr", "") or ""
        reason = None
        if exit_status != 0:
            output = f"{stderr}\n{stdout}".lower()
            vram_busy = any(marker in output for marker in GPU_HELD_BY_ANOTHER_WORKLOAD_MARKERS)
            reason = "vram_busy" if vram_busy else f"exit_status={exit_status}"
        return self.judge_card_output(
            index,
            challenge,
            status="ok" if exit_status == 0 else "failed",
            stdout=stdout,
            stderr=stderr,
            exit_status=exit_status,
            reason=reason,
        )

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
        gpu_capacity_mb = matmul_memory_mb(gpu_model, self.get_gpu_memory(machine_spec))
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
    ) -> ValidationResult:
        # The SSH transport of the capability matmul: prepare_matmul_challenge → one remote
        # `decrypt_challenge.py` run → evaluate_matmul_output. The local transport (checks/
        # transport) calls the same two functions around `liumd run`.
        # DAH-2671 item 3: all-claimed-cards work-proof. Under MATMUL_ALLCARDS_ENFORCEMENT_ENABLED it fails
        # any claimed card without its own right answer, and the aggregate wall-clock (off: shadow, it only logs
        # and never changes the returned result); the caller judges a failed probe card by card
        # (`ValidationResult.all_cards`). Only a single-card host skips it (probe returns None): the
        # single-card run below is that card's proof. A filler-node sample runs beside the filler, so
        # it pins one card per sample instead (checks/capability.py).
        all_cards = None
        if probe_all_cards:
            all_cards = await self.probe_all_claimed_cards(
                ssh_client, executor_info, default_extra, machine_spec
            )
            failure = self.all_cards_failure(all_cards)
            if failure is not None:
                return failure

        # Per-call verifier object: its key MUST survive the SSH round-trip so we can
        # unseal the executor's authenticated response. A shared object would be clobbered
        # by concurrent validations across the `await` below. Freed in `finally`.
        challenge = None
        try:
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
                    validator_local_error=True,
                )

            # gpu_uuid comes from host-reported specs, so it is quoted
            env = f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu_uuid)} " if gpu_uuid is not None else ""
            try:
                run_tag = executor_payload.new_run_tag()
                command = executor_payload.run_once(
                    "matrix", executor_payload.MATRIX, f"{verifier_params}", env=env, tag=run_tag
                )
            except Exception:
                logger.exception("Could not build the validator matmul command")
                return ValidationResult(
                    success=False,
                    validator_error=True,
                    validator_local_error=True,
                    error_message="Could not build matmul command",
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
            # The validator's own clock around the remote run: SSH round trip, process start,
            # allocation, the challenge and the node's benchmark together.
            return self.judge_primary(
                challenge,
                stdout=stdout,
                stderr=stderr,
                elapsed_seconds=run_seconds,
                elapsed_source=ELAPSED_SOURCE_VALIDATOR,
                all_cards=all_cards,
            )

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
