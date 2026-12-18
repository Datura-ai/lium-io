import asyncio
import ctypes
import json
import math
import secrets
import os
import logging
import re
import shlex
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, NamedTuple, Optional, Tuple, List

import asyncssh

from core.config import FeatureFlag, settings
from services import executor_payload
from services.verifyx_network_probe import (
    is_cloudflare_probe_failure as _is_cloudflare_probe_failure,
    is_positive_number as _is_positive_number,
)
from core.utils import _m, get_extra_info
from core.checksums import (
    ARM_VERIFIER_NOT_AVAILABLE,
    ARM_VERIFIER_NOT_AVAILABLE_ERROR,
    EXECUTOR_ARCH_UNKNOWN,
    EXECUTOR_ARCH_UNKNOWN_ERROR,
    aarch64_lib_path,
    executor_arch,
    sha256_from_executor,
    sha256_from_path,
)


logger = logging.getLogger(__name__)

GB_TO_BYTES = 1024 * 1024 * 1024

# Minimum length of a valid cipher response from verifyx_executor.py stdout.
# Shorter stdout is treated as empty/truncated (OOM, disk-full, etc.).
MIN_CIPHER_LEN = 64

# Cap on stderr bytes captured per failure. Last 2 KB is kept when longer.
STDERR_TAIL_BYTES = 2048

# Hard cap on the remote verifyx run. Memory/storage/network probes can legitimately take
# minutes, so this is generous — it only cuts true hangs (same silent-hang class as the
# matrix check, DAH-2365) instead of blocking until the outer JOB_TIME_OUT cancellation.
VERIFYX_COMMAND_TIMEOUT_SECONDS = 600
# AsyncSSH applies run(timeout=) only once the channel is open, so the cleanup is bounded from outside too
VERIFYX_KILL_TIMEOUT_SECONDS = 10

# LIB_PATH is the Cloudflare capacity build (celium-gpu-verifier#25).
LIB_PATH = "/usr/lib/libverifyx.so"
# Cloudflare's own 429 on either direction, in the verifier's words (celium-gpu-verifier network.rs
# validate_speedtest_response). A download 429 means the verifier skipped the upload; an upload 429
# came after a measured download. The reqwest transport error is left out on purpose: it prints no
# cause, so a host can produce it by blocking speed.cloudflare.com and keep an old upload EMA
# forever. A direction timeout is left out too: a link under ~30 Mbps ends the same way.
_CLOUDFLARE_RATE_LIMIT_RX = re.compile(
    r"\bCloudflare (?:upload|download) request failed for \S+ with HTTP 429\b"
)


class VerifyXFailureClass(str, Enum):
    SSH_TRANSPORT = "SSH_TRANSPORT"
    EXECUTOR_CRASH = "EXECUTOR_CRASH"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    CIPHER_REJECTED = "CIPHER_REJECTED"
    UNKNOWN = "UNKNOWN"


# printed to stderr by the bounded run's wrapper once its deadline has passed on the host
VERIFYX_DEADLINE_MARKER = "lium-verifyx-deadline-reached"


class SSHCapture(NamedTuple):
    """Result of an SSH command. `transport_error` is None on normal completion (even if exit_status != 0)."""

    stdout: str | None = None
    stderr: str | None = None
    exit_status: int | None = None
    transport_error: str | None = None


def _classify_failure(
    exit_status: int | None,
    stdout: str | None,
    stderr: str | None,
    transport_error: str | None,
) -> VerifyXFailureClass:
    # A non-zero exit is a stronger signal than stdout shape — a crashing process can still
    # flush partial output or a traceback to stdout before dying, and we must not mislabel
    # that as a cipher rejection.
    if transport_error is not None:
        return VerifyXFailureClass.SSH_TRANSPORT
    if exit_status is not None and exit_status != 0:
        return VerifyXFailureClass.EXECUTOR_CRASH
    stdout_stripped = (stdout or "").strip()
    if len(stdout_stripped) >= MIN_CIPHER_LEN:
        return VerifyXFailureClass.CIPHER_REJECTED
    # Short/empty stdout, no crash, no transport error. EMPTY_RESPONSE when we have *some*
    # signal (zero exit code OR non-empty stdout); UNKNOWN only when we have no signal at all.
    if stdout_stripped or exit_status == 0:
        return VerifyXFailureClass.EMPTY_RESPONSE
    return VerifyXFailureClass.UNKNOWN


def _tail_stderr(stderr: str | None) -> str | None:
    if stderr is None:
        return None
    data = stderr.encode("utf-8")
    if len(data) <= STDERR_TAIL_BYTES:
        return stderr
    # errors="ignore" drops any leading partial UTF-8 sequence from the cut.
    return data[-STDERR_TAIL_BYTES:].decode("utf-8", errors="ignore")


DOCKER_BIN = "/usr/bin/docker"
VERIFYX_CONTAINER_UNAVAILABLE_EXIT = 65
_DOCKER_START_UNAVAILABLE_EXITS = frozenset({125, 126, 127})
VERIFYX_CONTAINER_NET_MARKER = "lium_verifyx_net="
VERIFYX_CONTAINER_UNAVAILABLE_MARKER = "lium_verifyx_container_unavailable="
_IMAGE_ID_RX = re.compile(r"^(?:sha256:)?[0-9a-f]{12,64}$")
_CONTAINER_NAME_UNSAFE_RX = re.compile(r"[^A-Za-z0-9_.-]+")
_EXECUTOR_IMAGE_LOOKUP_TIMEOUT_SECONDS = 15


def container_name_for_run(run_dir: str | None) -> str:
    if run_dir:
        slug = _CONTAINER_NAME_UNSAFE_RX.sub("-", run_dir.lstrip(".")).strip(".-")
        if slug:
            return f"lium-{slug}"
    return f"lium-verifyx-{secrets.token_hex(8)}"


def _parse_container_network(stderr: str | None) -> str | None:
    for line in (stderr or "").splitlines():
        if line.startswith(VERIFYX_CONTAINER_NET_MARKER):
            net = line[len(VERIFYX_CONTAINER_NET_MARKER) :].strip()
            if net in ("lium-rentals", "bridge"):
                return net
    return None


def _container_unavailable_reason(capture: SSHCapture) -> str | None:
    if capture.transport_error is not None:
        return None
    if capture.exit_status == VERIFYX_CONTAINER_UNAVAILABLE_EXIT:
        for line in (capture.stderr or "").splitlines():
            if line.startswith(VERIFYX_CONTAINER_UNAVAILABLE_MARKER):
                detail = line[len(VERIFYX_CONTAINER_UNAVAILABLE_MARKER) :].strip()
                if detail:
                    return detail
        return "container_setup_failed"
    if capture.exit_status in _DOCKER_START_UNAVAILABLE_EXITS:
        return f"docker_start_exit_{capture.exit_status}"
    return None


def container_command(
    image: str,
    seed: int,
    cipher_text: str,
    expected_sha256: str,
    *,
    container_name: str | None = None,
    timeout_seconds: int = VERIFYX_COMMAND_TIMEOUT_SECONDS,
    run_dir: str | None = None,
) -> str:
    docker = shlex.quote(DOCKER_BIN)
    name = container_name or container_name_for_run(run_dir)
    name_q = shlex.quote(name)
    gone_guard = f"[ ! -e {shlex.quote(run_dir)}/gone ] || exit 1; " if run_dir else ""
    inner = (
        "set -e; "
        f'got=$(sha256sum /usr/lib/libverifyx.so | cut -d" " -f1); [ "$got" = {expected_sha256} ] || '
        '{ echo "library digest $got" >&2; exit 3; }; '
        f"exec python3 /tmp/verifyx_executor.py --lib /usr/lib/libverifyx.so --seed {seed} "
        f"--cipher_text {cipher_text}"
    )
    install = executor_payload.install("verifyx", executor_payload.VERIFYX, parent=".")
    unavail = VERIFYX_CONTAINER_UNAVAILABLE_EXIT
    return (
        "set -e; "
        f"{gone_guard}"
        f"{install}; "
        "trap 'rm -rf \"$d\"' EXIT HUP INT TERM; "
        f"net=bridge; {docker} network inspect lium-rentals >/dev/null 2>&1 && net=lium-rentals; "
        f'printf \'{VERIFYX_CONTAINER_NET_MARKER}%s\\n\' "$net" >&2; '
        f"{gone_guard}"
        f'c=$({docker} create --name {name_q} --network "$net" --gpus all '
        f"-e NVIDIA_DRIVER_CAPABILITIES=utility --entrypoint /bin/sh {shlex.quote(image)} "
        f"-c {shlex.quote(inner)}) || "
        f'{{ {gone_guard}echo "{VERIFYX_CONTAINER_UNAVAILABLE_MARKER}docker_create" >&2; exit {unavail}; }}; '
        f"trap '{docker} rm -f \"$c\" >/dev/null 2>&1; rm -rf \"$d\"' EXIT HUP INT TERM; "
        f"{gone_guard}"
        f'{docker} cp /usr/lib/libverifyx.so "$c":/usr/lib/libverifyx.so || '
        f'{{ {gone_guard}echo "{VERIFYX_CONTAINER_UNAVAILABLE_MARKER}docker_cp_lib" >&2; exit {unavail}; }}; '
        f'{docker} cp "$d"/verifyx_executor.py "$c":/tmp/verifyx_executor.py || '
        f'{{ {gone_guard}echo "{VERIFYX_CONTAINER_UNAVAILABLE_MARKER}docker_cp_script" >&2; exit {unavail}; }}; '
        f"{gone_guard}"
        f'rc=0; timeout -k 10 {int(timeout_seconds)} {docker} start -a "$c" & wait $! || rc=$?; '
        f'{docker} rm -f "$c" >/dev/null 2>&1 || true; '
        'exit "$rc"'
    )


class VerifyXValidator:
    def __init__(self, lib_name: str, seed: int):
        lib_path = os.path.join(os.path.dirname(__file__), lib_name)
        self.lib = ctypes.CDLL(lib_path)
        self._setup_signatures()
        self.service = self._create_service()
        self.seed = seed

    def _setup_signatures(self):
        self.lib.service_new.restype = ctypes.POINTER(ctypes.c_void_p)
        self.lib.generate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.lib.generate.restype = ctypes.c_int
        self.lib.get_cipher_text.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.get_cipher_text.restype = ctypes.POINTER(ctypes.c_char)
        self.lib.verify.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_uint64,
        ]
        self.lib.verify.restype = ctypes.POINTER(ctypes.c_char)
        self.lib.service_del.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.str_del.argtypes = [ctypes.POINTER(ctypes.c_char)]

    def _create_service(self):
        return self.lib.service_new()

    def __del__(self):
        self.lib.service_del(self.service)

    def _decode_string(self, ptr):
        return ctypes.string_at(ptr).decode("utf-8") if ptr else None

    def generate_challenge(self, challenge_input) -> str:
        challenge_input_json = json.dumps(challenge_input).encode("utf-8")
        if self.lib.generate(self.service, challenge_input_json) != 0:
            raise RuntimeError("Failed to generate challenge")
        cipher_ptr = self.lib.get_cipher_text(self.service)
        cipher_hex = self._decode_string(cipher_ptr)
        self.lib.str_del(cipher_ptr)
        return cipher_hex

    def verify_response(self, response_cipher_hex: str) -> Dict[str, Any]:
        verify_ptr = self.lib.verify(self.service, response_cipher_hex.encode("utf-8"), self.seed)
        if not verify_ptr:
            raise RuntimeError("Failed to verify challenge response")
        try:
            verify_result = self._decode_string(verify_ptr)
            verify_data = json.loads(verify_result)
            return verify_data
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}")
        finally:
            self.lib.str_del(verify_ptr)


@dataclass
class VerifyXResponse:
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    diagnostics: Optional[Dict[str, Any]] = None


OUTDATED_LIBRARY_ERROR = (
    "Executor using outdated VerifyX library. Run docker compose restart to update to the latest executor image"
)


@dataclass
class VerifyXChallenge:
    """One prepared VerifyX challenge and the validator object that judges its answer (see
    `VerifyXValidationService.prepare_verifyx_challenge`)."""

    validator: "VerifyXValidator"
    seed: int
    cipher_text: str
    challenge_input: Dict[str, Any]
    log_extra: Dict[str, Any]
    # sha256 of the validator's own libverifyx.so; the executor's must match before its answer counts.
    expected_lib_sha256: str


@dataclass
class NetworkGateTally:
    """DAH-2774: the download-EMA floor (checks/verifyx.py) counted per node since the last
    summary. `probe_fallback` is a Cloudflare failure that used the package download instead of
    feeding the EMA a zero."""

    capacity_pass: int = 0
    capacity_fail: int = 0
    unmeasured: int = 0
    probe_failed: int = 0
    probe_fallback: int = 0

    def record(self, capacity_ema: float | None, floor_mbps: float, fallback: bool = False) -> None:
        # probe_fallback is incremented in `_package_fallback_stats` once per probe, not here.
        if capacity_ema is None:
            self.unmeasured += 1
            return
        if capacity_ema >= floor_mbps:
            self.capacity_pass += 1
        else:
            self.capacity_fail += 1

    def record_probe_failed(self) -> None:
        self.probe_failed += 1

    def log_and_reset(self, floor_mbps: float, default_extra: dict) -> dict[str, int]:
        counts = {name: getattr(self, name) for name in self.__dataclass_fields__}
        message = (
            "VerifyX network gate summary "
            f"floor_mbps={floor_mbps:.0f} "
            + " ".join(f"{name}={value}" for name, value in counts.items())
        )
        logger.info(
            _m(
                message,
                extra=get_extra_info({**default_extra, "floor_mbps": floor_mbps, **counts}),
            )
        )
        for name in counts:
            setattr(self, name, 0)
        return counts


# One per process: the validator and the ioc container each build a VerifyXValidationService.
NETWORK_GATE_TALLY = NetworkGateTally()


# DAH-5933: `timeout -k 10 SECONDS CMD...` for a host without it: the watchdog leads its own process group, which
# kill_remote_verifyx kills by the recorded PID; at the deadline TERM to the group, then KILL after 10 s.
_PYTHON_WATCHDOG = (
    "import os,signal,subprocess,sys\n"
    "os.setpgid(0,0)\n"
    "p=subprocess.Popen(sys.argv[2:])\n"
    "try:\n sys.exit(p.wait(float(sys.argv[1])))\n"
    "except subprocess.TimeoutExpired:\n pass\n"
    "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
    # the marker is best effort: a closed SSH reader (EPIPE) must never stop the kill below
    f"try:\n os.write(2,{(VERIFYX_DEADLINE_MARKER + chr(10)).encode()!r})\nexcept OSError:\n pass\n"
    "os.killpg(0,signal.SIGTERM)\n"
    "try:\n p.wait(10)\n"
    "except subprocess.TimeoutExpired:\n os.killpg(0,signal.SIGKILL)\n"
    "sys.exit(124)\n"
)


class VerifyXValidationService:
    def __init__(self):
        self.lib_name = LIB_PATH
        self._lib_sha256s: dict[str, str] = {}

    def gated_lib_name(self) -> str:
        """The one library: libverifyx.so."""
        return self.lib_name

    def lib_sha256(self, lib_name: str | None = None) -> str:
        """sha256 of one of the validator's own libraries (the gated one by default), read once per process.

        The files change only with a validator upgrade, which restarts the process, so both readers
        (the SSH path's checksum gate and the challenge's `expected_lib_sha256`) share one digest.
        """
        lib_name = lib_name or self.gated_lib_name()
        if lib_name not in self._lib_sha256s:
            self._lib_sha256s[lib_name] = sha256_from_path(lib_name)
        return self._lib_sha256s[lib_name]

    def prepare_verifyx_challenge(
        self,
        machine_spec: dict,
        default_extra: dict,
        challenge_config_overrides: dict | None = None,
        *,
        lib_name: str | None = None,
    ) -> "VerifyXChallenge":
        """Encrypt one VerifyX challenge; the caller decides how it reaches the executor.

        The SSH path runs `verifyx_executor.py --seed … --cipher_text …` over the shell; the local
        path (liumd phase 1, `POST /verify`) sends the same two arguments in the intent. Either way
        the response comes back to `evaluate_verifyx_capture`, the one place that decides.
        `lib_name` defaults to the gated library.
        """
        # challenge_config_overrides (DAH-3011): keys of the challenge `config` block to replace for
        # this run — a first, unscored verification writes less RAM/disk. None = today's config.
        lib_name = lib_name or self.gated_lib_name()
        gpu_details = machine_spec.get("gpu", {}).get("details", [])
        gpu_count = machine_spec.get("gpu", {}).get("count", 0)
        gpu_uuids = ",".join([detail.get("uuid", "") for detail in gpu_details])
        gpu_model = gpu_details[0].get("name", "") if gpu_details else ""

        gpu_info = {"uuids": gpu_uuids, "gpu_count": gpu_count, "gpu_model": gpu_model}

        seed = secrets.randbits(64)
        verifyx_validator = VerifyXValidator(lib_name, seed)

        challenge_config = {
            "memory_allocation_percentage": settings.verifyx.MEMORY_ALLOCATION_PERCENTAGE,
            "memory_min_test_gb": settings.verifyx.MEMORY_MIN_TEST_GB,
            "memory_max_test_gb": settings.verifyx.MEMORY_MAX_TEST_GB,
            "storage_min_available_gb": settings.verifyx.STORAGE_MIN_AVAILABLE_GB,
            "storage_throughput_test_gb": settings.verifyx.STORAGE_THROUGHPUT_TEST_GB,
            "network_timeout_seconds": settings.verifyx.NETWORK_TIMEOUT_SECONDS,
            # every run, not only the first pass: without the floor each speed-test direction waits the whole
            # timeout and one slow leg stretches the test far past it (package tries keep the full timeout)
            "network_floor_mbps": min(
                settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS, settings.verifyx.NETWORK_MIN_PACKAGE_DOWNLOAD_SPEED_MBPS
            ),
            "network_min_timeout_seconds": settings.VERIFYX_NETWORK_MIN_TIMEOUT_SECONDS,
            "enable_xet_challenge": True,
        }
        if challenge_config_overrides:
            challenge_config.update(challenge_config_overrides)
        challenge_input = {
            "seed": seed,
            "machine_info": gpu_info,
            "config": challenge_config,
        }

        cipher_text = verifyx_validator.generate_challenge(challenge_input)
        log_extra = {
            **default_extra,
            "seed": seed,
            "cipher_text": cipher_text,
            "challenge_input": challenge_input,
        }
        return VerifyXChallenge(
            validator=verifyx_validator,
            seed=seed,
            cipher_text=cipher_text,
            challenge_input=challenge_input,
            log_extra=log_extra,
            expected_lib_sha256=self.lib_sha256(self._executor_lib_path(lib_name, machine_spec)),
        )

    @staticmethod
    def _executor_lib_path(lib_name: str, machine_spec: dict) -> str:
        """The library the executor holds: the aarch64 build on an ARM host (when this validator has it),
        so `/verify` and the SSH checksum gate accept the same file for one architecture."""
        if machine_spec.get("machine_arch") == "aarch64":
            return aarch64_lib_path(lib_name) or lib_name
        return lib_name

    def evaluate_verifyx_capture(
        self,
        challenge: "VerifyXChallenge",
        capture: SSHCapture,
        default_extra: dict,
        *,
        record_tally: bool = True,
    ) -> "VerifyXResponse":
        """Judge the executor's `verifyx_executor.py` output — SSH capture or `/verify` step alike.

        `record_tally=False` is the evaluation-only mode (the liumd shadow): the verdict is the
        same, but nothing is counted in the process-wide NETWORK_GATE_TALLY."""
        if capture.transport_error is not None:
            return self._failure_response(
                error=f"SSH transport error ({capture.transport_error})",
                ssh_capture=capture,
                default_extra=default_extra,
            )

        challenge_response = (capture.stdout or "").strip()

        logger.info(_m("Challenge response received", extra=get_extra_info({**challenge.log_extra, "challenge_response": challenge_response})))

        # A crashing process may flush partial output before dying; exit_status wins over stdout shape.
        if capture.exit_status is not None and capture.exit_status != 0:
            return self._failure_response(
                error=f"Executor process exited with status {capture.exit_status}",
                ssh_capture=capture,
                default_extra=default_extra,
            )

        if len(challenge_response) < MIN_CIPHER_LEN:
            return self._failure_response(
                error=f"Executor returned empty or truncated response (stdout_len={len(challenge_response)})",
                ssh_capture=capture,
                default_extra=default_extra,
            )

        try:
            payload = challenge.validator.verify_response(challenge_response)
            verification_result = _perform_verification_checks(payload, record_tally=record_tally)
            _log_verifyx_network_speeds(
                verification_result.get("network") or {}, payload["response_data"], default_extra
            )
            return VerifyXResponse(data=verification_result)
        except Exception as e:
            return self._failure_response(
                error=f"challenge verification failed ({str(e)})",
                ssh_capture=capture,
                default_extra=default_extra,
            )

    def judge_step(
        self,
        challenge: "VerifyXChallenge",
        *,
        status: str,
        ms: int,
        stdout: str | None,
        stderr_tail: str | None,
        exit_status: int | None,
        default_extra: dict,
        record_tally: bool = True,
    ) -> tuple["VerifyXResponse | None", str | None]:
        """Judge one already-captured step; the liumd transport and a future local one share this."""
        if status != "ok" or stdout is None:
            return None, f"step_{status}"
        if ms > VERIFYX_COMMAND_TIMEOUT_SECONDS * 1000:
            return None, "step_overtime"
        response = self.evaluate_verifyx_capture(
            challenge,
            SSHCapture(stdout=stdout, stderr=stderr_tail, exit_status=exit_status),
            default_extra,
            record_tally=record_tally,
        )
        if response.data and response.data.get("success"):
            return response, None
        return response, "local_failed"
    async def _executor_library(self, shell, default_extra: dict):
        """The library this executor is to run and its digest, after the checksum gate and any allowed refresh.

        A `VerifyXResponse` is the gate's own failure: both transports carry this library, so neither runs without it.
        """
        lib_name = self.gated_lib_name()
        source = lib_name
        # the CPU first: an ARM host holding the x86 build matches the native digest and must not pass as current
        try:
            arch = await executor_arch(shell)
        except (asyncssh.Error, OSError) as e:
            capture = SSHCapture(transport_error=f"{type(e).__name__}: {e}")
            return self._failure_response(
                error=f"SSH transport error ({capture.transport_error})",
                ssh_capture=capture,
                default_extra=default_extra,
            )
        if arch == "aarch64":
            # an ARM executor holds the aarch64 build: check it against (and send) the validator's copy of that
            source = aarch64_lib_path(lib_name)
            if source is None:
                logger.warning(_m(ARM_VERIFIER_NOT_AVAILABLE, extra=get_extra_info(default_extra)))
                return VerifyXResponse(
                    error=ARM_VERIFIER_NOT_AVAILABLE_ERROR,
                    diagnostics={"event": ARM_VERIFIER_NOT_AVAILABLE, "executor_arch": "aarch64"},
                )
        local_checksum = self.lib_sha256(source)
        executor_checksum = await sha256_from_executor(shell, lib_name)

        if local_checksum != executor_checksum:
            if arch is None:
                logger.warning(_m(EXECUTOR_ARCH_UNKNOWN, extra=get_extra_info(default_extra)))
                return VerifyXResponse(
                    error=EXECUTOR_ARCH_UNKNOWN_ERROR, diagnostics={"event": EXECUTOR_ARCH_UNKNOWN}
                )
            mismatch_extra = {
                **default_extra,
                "local_sha256": local_checksum,
                "executor_sha256": executor_checksum,
            }
            if not settings.verifyx.LIBRARY_REFRESH_ENABLED:
                logger.warning(
                    _m(
                        "VERIFYX_LIBRARY_MISMATCH_NO_REFRESH",
                        extra=get_extra_info(mismatch_extra),
                    )
                )
                return VerifyXResponse(
                    error=OUTDATED_LIBRARY_ERROR,
                    diagnostics={"event": "VERIFYX_LIBRARY_MISMATCH_NO_REFRESH"},
                )
            if not await self._executor_can_write_lib(shell):
                logger.warning(
                    _m(
                        "VERIFYX_LIBRARY_WRITE_DENIED",
                        extra=get_extra_info(mismatch_extra),
                    )
                )
                return VerifyXResponse(
                    error=(
                        "Executor libverifyx.so hash mismatch and /usr/lib is not writable; "
                        "library was not replaced"
                    ),
                    diagnostics={"event": "VERIFYX_LIBRARY_WRITE_DENIED"},
                )
            refreshed = await self._refresh_executor_library(
                shell, local_checksum, default_extra, source=source
            )
            if not refreshed:
                return VerifyXResponse(error=OUTDATED_LIBRARY_ERROR)
            executor_checksum = await sha256_from_executor(shell, lib_name)
            if local_checksum != executor_checksum:
                logger.warning(
                    _m(
                        "VerifyX library hash still mismatched after one fetch",
                        extra=get_extra_info(
                            {
                                **default_extra,
                                "local_sha256": local_checksum,
                                "executor_sha256": executor_checksum,
                            }
                        ),
                    )
                )
                return VerifyXResponse(error=OUTDATED_LIBRARY_ERROR)
        return lib_name, local_checksum

    async def _resolve_container_image(self, ctx, machine_spec: dict) -> str | None:
        configured = (getattr(settings, "VERIFYX_CONTAINER_IMAGE", "") or "").strip()
        if configured:
            return configured
        docker_bin = shlex.quote(DOCKER_BIN)
        docker_spec = machine_spec.get("docker") if isinstance(machine_spec, dict) else None
        container_id = docker_spec.get("container_id") if isinstance(docker_spec, dict) else None
        if isinstance(container_id, str) and container_id.strip():
            cmd = f"{docker_bin} inspect --format '{{{{.Image}}}}' {shlex.quote(container_id.strip())}"
        else:
            cmd = (
                f'id=$({docker_bin} ps -q --filter label=com.docker.compose.service=executor | head -n 1); '
                f'[ -n "$id" ] && {docker_bin} inspect --format \'{{{{.Image}}}}\' "$id"'
            )
        result = await ctx.runner.run(
            cmd,
            timeout=_EXECUTOR_IMAGE_LOOKUP_TIMEOUT_SECONDS,
            retryable=False,
        )
        if result.error_type is not None or result.exit_code != 0:
            return None
        image_id = (result.stdout or "").strip()
        return image_id if _IMAGE_ID_RX.match(image_id) else None

    async def validate_verifyx_in_container(
        self,
        ctx,
        machine_spec: dict,
        challenge_config_overrides: dict | None = None,
        *,
        run_dir: str | None = None,
        deadline_monotonic: float | None = None,
    ) -> "VerifyXResponse | None":
        container_network: str | None = None
        try:
            gate = await self._executor_library(ctx.services.shell, ctx.default_extra)
            if isinstance(gate, VerifyXResponse):
                return gate
            lib_name, library_sha256 = gate

            image = await self._resolve_container_image(ctx, machine_spec)
            if not image:
                return VerifyXResponse(
                    error="Container image unavailable",
                    diagnostics={"container_unavailable": "image_unavailable"},
                )

            challenge = self.prepare_verifyx_challenge(
                machine_spec, ctx.default_extra, challenge_config_overrides, lib_name=lib_name
            )

            configured_timeout = getattr(
                settings, "VERIFYX_CONTAINER_TIMEOUT_SECONDS", VERIFYX_COMMAND_TIMEOUT_SECONDS
            )
            seconds = min(int(configured_timeout), VERIFYX_COMMAND_TIMEOUT_SECONDS)
            cut = None
            if deadline_monotonic is not None:
                remaining = deadline_monotonic - time.monotonic()
                left = int(remaining)
                if left <= 0:
                    return None
                seconds = min(seconds, left + VERIFYX_KILL_TIMEOUT_SECONDS)
                cut = remaining if remaining < VERIFYX_COMMAND_TIMEOUT_SECONDS + VERIFYX_KILL_TIMEOUT_SECONDS else None

            container_name = container_name_for_run(run_dir)
            cmd = container_command(
                image,
                challenge.seed,
                challenge.cipher_text,
                library_sha256,
                container_name=container_name,
                timeout_seconds=seconds,
                run_dir=run_dir,
            )
            runner_timeout = (
                int(math.ceil(cut)) + VERIFYX_KILL_TIMEOUT_SECONDS
                if cut is not None
                else seconds + VERIFYX_KILL_TIMEOUT_SECONDS
            )
            try:
                result = await asyncio.wait_for(
                    ctx.runner.run(cmd, timeout=runner_timeout, retryable=False),
                    cut,
                )
            except TimeoutError:
                return None
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                return None

            container_network = _parse_container_network(result.stderr)
            transport_error = result.error_type
            if transport_error and getattr(result, "error_message", None):
                transport_error = f"{transport_error}: {result.error_message}"
            capture = SSHCapture(
                stdout=result.stdout,
                stderr=_tail_stderr(result.stderr),
                exit_status=result.exit_code,
                transport_error=transport_error,
            )
            unavailable_reason = _container_unavailable_reason(capture)
            if unavailable_reason is not None:
                return VerifyXResponse(
                    error=f"Container probe unavailable ({unavailable_reason})",
                    diagnostics={
                        "container_unavailable": unavailable_reason,
                        "container_network": container_network,
                        "exit_status": capture.exit_status,
                        "stderr_tail": capture.stderr,
                    },
                )

            logger.info(
                _m(
                    "VerifyX container probe",
                    extra=get_extra_info(
                        {
                            **ctx.default_extra,
                            "container_image": image,
                            "container_name": container_name,
                            "container_network": container_network,
                        }
                    ),
                )
            )
            response = self.evaluate_verifyx_capture(challenge, capture, ctx.default_extra)
            if isinstance(response, VerifyXResponse):
                diagnostics = {**(response.diagnostics or {}), "transport": "container"}
                if container_network:
                    diagnostics["container_network"] = container_network
                response.diagnostics = diagnostics
            return response
        except Exception as e:
            diagnostics = {
                "failure_class": VerifyXFailureClass.UNKNOWN.value,
                "internal_error": f"{type(e).__name__}: {e}",
                "transport": "container",
                **({"container_network": container_network} if container_network else {}),
            }
            logger.error(_m("VerifyX validation failed", extra=get_extra_info({**ctx.default_extra, **diagnostics})))
            return VerifyXResponse(error=f"unexpected error ({e})", diagnostics=diagnostics)

    async def validate_verifyx_and_process_job(
        self,
        shell,
        executor_info,
        default_extra: dict,
        machine_spec: dict,
        challenge_config_overrides: dict | None = None,
        run_dir: str | None = None,
        deadline_monotonic: float | None = None,
    ):
        """`deadline_monotonic` (time.monotonic()) bounds a run the validator cuts off: the remote run gets what is
        left of it after the checksum and the challenge, under a watchdog of its own, and None comes back without a
        launch once nothing is left (DAH-5933 review)."""
        # The SSH transport: library checksum over the shell → prepare_verifyx_challenge → one
        # remote `verifyx_executor.py` run → evaluate_verifyx_capture. The local transport
        # The liumd transport calls the same prepare/evaluate around `liumd run`.
        try:
            # Verify checksum before proceeding with validation
            gate = await self._executor_library(shell, default_extra)
            if isinstance(gate, VerifyXResponse):
                return gate
            lib_name, _ = gate

            challenge = self.prepare_verifyx_challenge(
                machine_spec, default_extra, challenge_config_overrides, lib_name=lib_name
            )

            seconds = VERIFYX_COMMAND_TIMEOUT_SECONDS
            cut = None
            if deadline_monotonic is not None:
                remaining = deadline_monotonic - time.monotonic()
                left = int(remaining)
                if left <= 0:
                    return None
                # The caller's own wait, on this clock, cuts the run at the deadline and kills it
                # (checks/verifyx.py `_verifyx_within`); the host's watchdog is only the backstop for a kill that never
                # lands, so it fires after that cut and the kill's own timeout. A run that returns before the cut is
                # judged as any run: the host's clock never decides a cut (review at ea74f37). Never past the fixed
                # command cap, which a budget near it would otherwise exceed by the kill's timeout.
                seconds = min(seconds, left + VERIFYX_KILL_TIMEOUT_SECONDS)
                # cut only at the deadline, and only when the budget cannot afford the full command and the kill: a
                # budget that can keeps the uncut 600 s wait, so a run answering before the deadline is always judged
                # (review r4656251199)
                cut = remaining if remaining < VERIFYX_COMMAND_TIMEOUT_SECONDS + VERIFYX_KILL_TIMEOUT_SECONDS else None
            command = self._verifyx_command(
                executor_info, challenge, lib_name, run_dir, deadline_monotonic is not None, seconds
            )

            logger.info(_m("VerifyX Python Script Command", extra=get_extra_info(challenge.log_extra)))

            try:
                ssh_capture = await asyncio.wait_for(self._run_ssh_command(shell, command), cut)
            except TimeoutError:
                return None  # cut, as by the caller's wait: the caller kills the run
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                return None  # answered past the deadline (a watchdog the cap fired near it): the caller's cut, not a verdict
            return self.evaluate_verifyx_capture(challenge, ssh_capture, default_extra)

        except Exception as e:
            # Pre-SSH failure (checksum fetch, challenge generation, etc.) — emit a structured
            # log line and classify as UNKNOWN so the exception text is not mistaken for SSH transport.
            diagnostics = {
                "failure_class": VerifyXFailureClass.UNKNOWN.value,
                "internal_error": f"{type(e).__name__}: {e}",
            }
            logger.error(_m("VerifyX validation failed", extra=get_extra_info({**default_extra, **diagnostics})))
            return VerifyXResponse(error=f"unexpected error ({e})", diagnostics=diagnostics)

    async def _executor_can_write_lib(self, shell) -> bool:
        """True when the SSH user can replace LIB_PATH. Checked before a mismatch is fatal
        under LIBRARY_REFRESH_ENABLED, so a read-only root does not go through a failed mv."""
        lib = shlex.quote(LIB_PATH)
        parent = shlex.quote(os.path.dirname(LIB_PATH))
        cmd = (
            f"if [ -w {parent} ] && {{ [ ! -e {lib} ] || [ -w {lib} ]; }}; "
            f"then echo WRITE_OK:1; else echo WRITE_OK:0; fi"
        )
        capture = await self._run_ssh_command(shell, cmd, timeout=15)
        if capture.transport_error is not None:
            return False
        return "WRITE_OK:1" in (capture.stdout or "")

    def _log_library_replaced(self, default_extra: dict, **fields) -> None:
        logger.warning(
            _m(
                "VERIFYX_LIBRARY_REPLACED",
                extra=get_extra_info({**default_extra, **fields}),
            )
        )

    async def _refresh_executor_library(
        self, shell, expected_sha256: str, default_extra: dict, source: str = LIB_PATH
    ) -> bool:
        """One attempt to put the validator's libverifyx.so on the executor.

        Caller must have LIBRARY_REFRESH_ENABLED and a passing write check. Curl the raw
        GitHub URL, install, check the hash. If the fetch fails or the hash differs,
        upload the validator's own file (the source of truth). Log every outcome,
        including the fetch error. Returns True when the executor hash matches.
        """
        # the aarch64 build is published next to the x86 one under its own file name
        url = settings.verifyx.LIBRARY_FETCH_URL.replace(os.path.basename(LIB_PATH), os.path.basename(source))
        tmp = "/tmp/libverifyx.so.fetch"
        curl_cmd = (
            f"curl -fsSL --max-time 60 -o {shlex.quote(tmp)} {shlex.quote(url)}; "
            f"echo CURL_RC:$?; "
            f"if [ -f {shlex.quote(tmp)} ]; then sha256sum {shlex.quote(tmp)}; fi"
        )
        capture = await self._run_ssh_command(shell, curl_cmd, timeout=90)
        fetch_error = capture.transport_error or ""
        stdout = capture.stdout or ""
        curl_rc = None
        fetched_sha = ""
        for line in stdout.splitlines():
            if line.startswith("CURL_RC:"):
                try:
                    curl_rc = int(line.split(":", 1)[1].strip())
                except ValueError:
                    curl_rc = None
            parts = line.split()
            if parts and len(parts[0]) == 64 and all(c in "0123456789abcdef" for c in parts[0]):
                fetched_sha = parts[0]
        if curl_rc == 0 and fetched_sha == expected_sha256:
            move = await self._run_ssh_command(
                shell,
                f"mv {shlex.quote(tmp)} {shlex.quote(LIB_PATH)}",
                timeout=30,
            )
            if move.transport_error is None and (move.exit_status in (None, 0)):
                self._log_library_replaced(
                    default_extra, sha256=fetched_sha, url=url, method="curl"
                )
                return True
            fetch_error = move.transport_error or f"mv exit {move.exit_status}"
        elif curl_rc not in (0, None):
            fetch_error = fetch_error or f"curl exit {curl_rc}: {(capture.stderr or stdout)[-400:]}"
        elif fetched_sha and fetched_sha != expected_sha256:
            fetch_error = (
                fetch_error
                or f"fetched sha256 {fetched_sha} != validator {expected_sha256}"
            )
        logger.warning(
            _m(
                "VerifyX library fetch failed; installing the validator's file",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "url": url,
                        "fetch_error": fetch_error,
                        "fetched_sha256": fetched_sha or None,
                        "expected_sha256": expected_sha256,
                    }
                ),
            )
        )
        put_error = await self._put_validator_library(shell, source)
        if put_error:
            logger.warning(
                _m(
                    "VerifyX library install on the executor failed",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "fetch_error": fetch_error,
                            "put_error": put_error,
                        }
                    ),
                )
            )
            return False
        self._log_library_replaced(
            default_extra, sha256=expected_sha256, url=url, method="sftp"
        )
        return True

    async def _put_validator_library(self, shell, source: str = LIB_PATH) -> str | None:
        """SFTP the validator's libverifyx.so onto the executor. Returns an error string or None."""
        start = getattr(getattr(shell, "ssh_client", None), "start_sftp_client", None)
        if start is None:
            return "no SFTP client"
        try:
            async with start() as sftp:
                await sftp.put(source, LIB_PATH)
        except TypeError:
            try:
                sftp = start()
                await sftp.put(source, LIB_PATH)
            except Exception as e:
                return f"{type(e).__name__}: {e}"
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        return None

    def _verifyx_command(
        self,
        executor_info,
        challenge: "VerifyXChallenge",
        lib_name: str,
        run_dir: str | None = None,
        python_watchdog: bool = False,
        seconds: int = VERIFYX_COMMAND_TIMEOUT_SECONDS,
    ) -> str:
        # the script and interpreter are the validator's (services.executor_payload), not the executor's reported paths
        command = (
            f"{executor_payload.run(executor_payload.VERIFYX)} "
            f"--seed {challenge.seed} --cipher_text {challenge.cipher_text}"
        )
        if run_dir is None:
            return executor_payload.run_once(
                "verifyx", executor_payload.VERIFYX, f"--seed {challenge.seed} --cipher_text {challenge.cipher_text}"
            )
        # A run the validator may cut off: its own scratch dir (cwd, so the disk-test file lands in
        # it on the same filesystem) and its PID on record, for kill_remote_verifyx.
        d = shlex.quote(run_dir)
        # inside the run's dir, so the removal below and kill_remote_verifyx's take the script with it
        install = executor_payload.install("verifyx", executor_payload.VERIFYX, parent=".")
        if python_watchdog:
            # DAH-5933 review F-29/F-32: the bounded first sample runs under the executor's own Python watchdog, the
            # backstop that stops it after the validator's own cut if that cut's kill never landed. Its marker,
            # written right before its kill, is a diagnostic in the stderr tail only: nothing decides on it.
            # the watchdog runs under the validator's interpreter, never the executor's reported python_path (DAH-6681).
            # -I: a `-c` program puts its working dir first on sys.path, so a look-alike stdlib module there would run
            start = (
                f"mkdir {d} && cd {d} || exit 1; "
                f"{install}; "
                f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I -c {shlex.quote(_PYTHON_WATCHDOG)} "
                f"{int(seconds)} {command} & "
            )
        else:
            # a host whose `timeout` lacks -k (busybox) skips the retry, so the first sample stands
            start = (
                f"timeout -k 1 1 true 2>/dev/null || {{ echo 'no timeout -k' >&2; exit 1; }}; "
                f"mkdir {d} && cd {d} || exit 1; {install}; timeout -k 10 {int(seconds)} {command} & "
            )
        # a remote deadline of its own: the run cannot outlive its budget even if the kill never lands
        # the pid appears whole (mv), then the run reads the cleanup's `gone` mark: a cleanup writes that mark before
        # it reads the pid, so either it reads this pid and kills the run, or the run reads its mark and stops itself.
        # A run that cannot record itself stops too. The leader first: one that has not made its group yet dies
        # before it can start the run, and the group signal then takes any run it started
        return (
            f"{start}{{ echo $! > pid.new && mv pid.new pid && [ ! -e gone ]; }} 2>/dev/null || kill -KILL $! -$! 2>/dev/null; "
            f"wait $!; rc=$?; cd .. && rm -rf {d}; exit $rc"
        )

    async def kill_remote_verifyx(self, shell, run_dir: str, default_extra: dict) -> bool:
        """Kill a VerifyX run started with `run_dir` and cut off by the validator; True once it is gone or bound to stop.

        First it marks the run's dir `gone`, making the dir if the run has not yet: a run not yet at its own mkdir
        then fails it and never starts, and one past it reads the mark right after recording its pid. Then it kills
        only the recorded PID's process group (the executor runs with the host PID namespace, so a pattern kill could
        hit a renter's process), and only while that PID still works in the run's dir (a reused PID is spared), and
        removes the scratch dir with any half-written disk-test file, which a SIGKILL leaves behind. With no pid it
        leaves the dir: the run removes it when it stops, and a mark no run took is cleared 30 min on."""
        d = shlex.quote(run_dir)
        docker = shlex.quote(DOCKER_BIN)
        cname = shlex.quote(container_name_for_run(run_dir))
        try:
            capture = await asyncio.wait_for(
                self._run_ssh_command(
                    shell,
                    "find . -maxdepth 2 -path './.verifyx-*/gone' -mmin +30 2>/dev/null "
                    '| while read -r g; do rm -rf "${g%/gone}"; done; '
                    f'mkdir {d} 2>/dev/null; : > {d}/gone || exit 1; '
                    f'if [ -x {docker} ] && {docker} inspect {cname} >/dev/null 2>&1; then '
                    f'{docker} rm -f {cname} >/dev/null 2>&1 || exit 1; fi; '
                    f'p=$(cat {d}/pid 2>/dev/null); [ -n "$p" ] || exit 0; '
                    f'[ /proc/"$p"/cwd -ef {d} ] && kill -KILL -"$p" "$p" 2>/dev/null; rm -rf {d} && [ ! -e {d} ]',
                    timeout=VERIFYX_KILL_TIMEOUT_SECONDS,
                ),
                timeout=VERIFYX_KILL_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            capture = SSHCapture(transport_error="TimeoutError: cleanup SSH did not finish")
        if capture.transport_error is None and capture.exit_status == 0:
            return True
        logger.warning(
            _m(
                "Failed to kill remote VerifyX process",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "transport_error": capture.transport_error,
                        "exit_status": capture.exit_status,
                    }
                ),
            )
        )
        return False

    async def _run_ssh_command(
        self, shell, command: str, timeout: float = VERIFYX_COMMAND_TIMEOUT_SECONDS
    ) -> SSHCapture:
        """Run SSH command; on transport failure populate `transport_error`, else the payload fields."""
        try:
            result = await shell.ssh_client.run(command, timeout=timeout)
        except Exception as e:
            return SSHCapture(transport_error=f"{type(e).__name__}: {e}")

        if result is None:
            return SSHCapture(transport_error="SSH command returned no result")

        try:
            return SSHCapture(
                stdout=result.stdout,
                stderr=_tail_stderr(getattr(result, "stderr", None)),
                exit_status=getattr(result, "exit_status", None),
            )
        except AttributeError:
            return SSHCapture(transport_error="SSH result missing stdout")

    def _failure_response(
        self,
        *,
        error: str,
        ssh_capture: SSHCapture,
        default_extra: dict,
    ) -> "VerifyXResponse":
        """Classify the SSH capture, emit one ERROR log line, and return a populated VerifyXResponse."""
        failure_class = _classify_failure(
            ssh_capture.exit_status,
            ssh_capture.stdout,
            ssh_capture.stderr,
            ssh_capture.transport_error,
        )
        diagnostics = {
            "failure_class": failure_class.value,
            "exit_status": ssh_capture.exit_status,
            "stdout_len": len(ssh_capture.stdout) if ssh_capture.stdout is not None else None,
            "stderr_tail": ssh_capture.stderr,
            "transport_error": ssh_capture.transport_error,
        }
        logger.error(
            _m("VerifyX validation failed", extra=get_extra_info({**default_extra, **diagnostics, "error": error}))
        )
        return VerifyXResponse(error=error, diagnostics=diagnostics)


def _get_memory_stats(memory_execution: dict, success: bool) -> dict:
    return {
        "total": memory_execution["stats"]["total_bytes"] / 1024,
        "used": memory_execution["stats"]["used_bytes"] / 1024,
        "free": memory_execution["stats"]["free_bytes"] / 1024,
        "available": memory_execution["stats"]["available_bytes"] / 1024,
        "utilization": (
            (memory_execution["stats"]["used_bytes"] / memory_execution["stats"]["total_bytes"]) * 100
            if memory_execution["stats"]["total_bytes"] > 0
            else 0
        ),
        "success": success,
        "execution_time_ms": memory_execution["execution_time_ms"],
    }


def _get_storage_stats(storage_execution: dict, success: bool) -> dict:
    return {
        "total": storage_execution["stats"]["total_bytes"] / 1024,
        "used": storage_execution["stats"]["used_bytes"] / 1024,
        "free": storage_execution["stats"]["free_bytes"] / 1024,
        "utilization": storage_execution["stats"]["utilization_percent"],
        "success": success,
        "write_throughput_mb_s": storage_execution["write_throughput_mb_s"],
        "read_throughput_mb_s": storage_execution["read_throughput_mb_s"],
        "execution_time_ms": storage_execution["execution_time_ms"],
    }


def _verify_memory_test(challenge_data: dict, response_data: dict) -> Tuple[dict, List[str]]:
    memory_execution = response_data["memory_execution"]

    if not memory_execution["success"]:
        return _get_memory_stats(memory_execution, False), [memory_execution["error"]]
    errors = []
    success = True

    memory_challenge = challenge_data["memory_challenge"]
    min_size_bytes = memory_challenge["min_test_gb"] * GB_TO_BYTES
    if memory_execution["allocated_bytes"] < min_size_bytes:
        allocated_gb = memory_execution["allocated_bytes"] / GB_TO_BYTES
        required_gb = min_size_bytes / GB_TO_BYTES
        errors.append(f"Insufficient memory: {allocated_gb:.0f} GB allocated, {required_gb:.0f} GB required")
        success = False

    stats = _get_memory_stats(memory_execution, success)

    return stats, errors


def _verify_network_test(
    challenge_data: dict, response_data: dict, *, record_tally: bool = True
) -> Tuple[dict, List[str]]:
    """The gated answer's network: Cloudflare capacity is the number. A Cloudflare probe
    failure (429, timeout, outage) falls back to the package download instead of a zero."""
    return _verify_network_capacity_test(challenge_data, response_data, record_tally=record_tally)


def _verify_network_package_test(challenge_data: dict, response_data: dict) -> Tuple[dict, List[str]]:
    """The package (integrity object) download check; also the Cloudflare fallback."""
    network_execution = response_data["network_execution"]

    if not network_execution["success"]:
        return {"success": False}, [f"Network execution failed: {network_execution.get('error', 'Unknown error')}"]

    errors = []
    success = True

    expected_download = challenge_data["network_challenge"]["download"]
    download_result = network_execution["download"]
    if download_result["pkg"] != expected_download["pkg"]:
        errors.append(f"Resource validation failed: {download_result['pkg']}")
        success = False

    if download_result["size"] != expected_download["size"]:
        errors.append(f"Size validation failed for {download_result['pkg']}")
        success = False

    if download_result["hash"] != expected_download["hash"]:
        errors.append(f"Integrity check failed for {download_result['pkg']}")
        success = False

    download_speed = network_execution["download"]["speed_mbps"]
    upload_speed = network_execution.get("speedtest", {}).get("upload_mbps")

    if download_speed < settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:
        errors.append(
            f"Network download speed inadequate: {download_speed:.2f} Mbps achieved, {settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:.0f} Mbps required"
        )
        success = False

    stats = {
        "download_speed": download_speed,
        "upload_speed": upload_speed,
        "success": success,
        "execution_time_ms": network_execution["execution_time_ms"],
    }

    return stats, errors


def _cloudflare_upload_mark(network_execution: dict) -> dict:
    """`{"cloudflare_upload_fallback": True}` when the upload of 0.0 the probe reports is no
    measurement of the host: Cloudflare answered 429 on the upload, or on the download so the
    verifier never ran the upload. Empty otherwise, a transport error or a direction timeout
    included, so a host cannot keep its upload EMA by failing the probe itself."""
    upload = (network_execution.get("speedtest") or {}).get("upload_mbps")
    if _is_positive_number(upload):
        return {}
    if _CLOUDFLARE_RATE_LIMIT_RX.search(str(network_execution.get("error") or "")):
        return {"cloudflare_upload_fallback": True}
    return {}


def _package_fallback_stats(
    network_execution: dict,
    *,
    capacity_speed,
    package_speed,
    upload_speed,
    errors: list[str],
    record_tally: bool = True,
) -> Tuple[dict, List[str]]:
    """Use the package download as the gated number when Cloudflare failed. Never feed 0.
    `record_tally=False` (an evaluation-only judgement) leaves NETWORK_GATE_TALLY untouched and
    logs nothing: this warning carries no transport marker, so it would read as a live fallback."""
    if record_tally:
        NETWORK_GATE_TALLY.probe_fallback += 1
        logger.warning(
            "VerifyX Cloudflare probe failed; using the package download reading "
            f"package_mbps={_format_mbps(package_speed)} "
            f"error={network_execution.get('error', 'Unknown error')}"
        )
    success = True
    if package_speed < settings.verifyx.NETWORK_MIN_PACKAGE_DOWNLOAD_SPEED_MBPS:
        errors.append(
            f"Package download speed inadequate: {package_speed:.2f} Mbps achieved, "
            f"{settings.verifyx.NETWORK_MIN_PACKAGE_DOWNLOAD_SPEED_MBPS:.0f} Mbps required"
        )
        success = False
    stats = {
        "download_speed": package_speed,
        "upload_speed": upload_speed if _is_speed_reading(upload_speed) else None,
        "package_download_speed": package_speed,
        "capacity_download_speed": capacity_speed if _is_positive_number(capacity_speed) else None,
        "success": success,
        "cloudflare_fallback": True,
        "execution_time_ms": network_execution.get("execution_time_ms"),
        # the download fell back on a Cloudflare fault, so the verifier never ran the upload: its 0.0
        # is no measurement (review 5695182456); verifyx.py caps the kept probes at MAX_KEPT_UPLOAD_PROBES
        **({} if _is_positive_number(upload_speed) else {"cloudflare_upload_fallback": True}),
    }
    return stats, errors


def _verify_network_capacity_test(
    challenge_data: dict, response_data: dict, *, record_tally: bool = True
) -> Tuple[dict, List[str]]:
    """libverifyx.so's network: `download_speed` is the Cloudflare capacity. A Cloudflare
    probe failure falls back to the package download instead of a zero. The package download
    keeps its own floor and is published as `package_download_speed`."""
    network_execution = response_data["network_execution"]

    if not network_execution["success"]:
        # The probe fails as a whole when either direction fails, but the directions are
        # independent (celium-gpu-verifier#25): an upload that could not move its payload still
        # leaves real download readings from the same run. Keep the capacity reading so the fatal
        # download EMA (checks/verifyx.py) is fed the measured value, not a 0; success and
        # upload_speed carry the failure. A Cloudflare outage/429/timeout with a package
        # reading uses that package number instead of feeding the EMA a zero.
        speedtest = network_execution.get("speedtest") or {}
        capacity_speed = speedtest.get("download_mbps")
        package_speed = (network_execution.get("download") or {}).get("speed_mbps")
        upload_speed = speedtest.get("upload_mbps")
        if _is_cloudflare_probe_failure(network_execution) and _is_positive_number(package_speed):
            return _package_fallback_stats(
                network_execution,
                capacity_speed=capacity_speed,
                package_speed=package_speed,
                upload_speed=upload_speed,
                record_tally=record_tally,
                errors=[
                    f"Network execution failed: {network_execution.get('error', 'Unknown error')}"
                ],
            )
        stats = {
            "download_speed": capacity_speed if _is_positive_number(capacity_speed) else None,
            # 0.0 is how the probe reports the failed direction; anything that is not a number is
            # a malformed payload and reads as "no upload measurement" like the download above.
            "upload_speed": upload_speed if _is_speed_reading(upload_speed) else None,
            "package_download_speed": package_speed if _is_positive_number(package_speed) else None,
            "success": False,
            "capacity_download_speed": capacity_speed if _is_positive_number(capacity_speed) else None,
            "execution_time_ms": network_execution.get("execution_time_ms"),
            **_cloudflare_upload_mark(network_execution),
        }
        return stats, [f"Network execution failed: {network_execution.get('error', 'Unknown error')}"]

    errors = []
    success = True

    expected_download = challenge_data["network_challenge"]["download"]
    download_result = network_execution["download"]
    if download_result["pkg"] != expected_download["pkg"]:
        errors.append(f"Resource validation failed: {download_result['pkg']}")
        success = False

    if download_result["size"] != expected_download["size"]:
        errors.append(f"Size validation failed for {download_result['pkg']}")
        success = False

    if download_result["hash"] != expected_download["hash"]:
        errors.append(f"Integrity check failed for {download_result['pkg']}")
        success = False

    speedtest = network_execution.get("speedtest") or {}
    upload_speed = speedtest.get("upload_mbps")
    capacity_speed = speedtest.get("download_mbps")
    package_download_speed = download_result.get("speed_mbps")
    download_speed = capacity_speed
    stats = {
        "download_speed": download_speed,
        "upload_speed": upload_speed,
        "package_download_speed": package_download_speed,
        "capacity_download_speed": capacity_speed,
        "success": success,
        "execution_time_ms": network_execution.get("execution_time_ms"),
    }

    # A probe that could not reach Cloudflare (no `speedtest` block, a null or zero reading) is a
    # failed measurement, never an exception: an exception here is caught upstream as "challenge
    # verification failed" and rejects the machine even while VERIFYX_NETWORK_VALIDATION is off.
    if not all(_is_positive_number(value) for value in (upload_speed, capacity_speed, package_download_speed)):
        if _is_cloudflare_probe_failure(network_execution) and _is_positive_number(package_download_speed):
            return _package_fallback_stats(
                network_execution,
                capacity_speed=capacity_speed,
                package_speed=package_download_speed,
                upload_speed=upload_speed,
                errors=errors,
                record_tally=record_tally,
            )
        errors.append("Network performance data unavailable")
        return {**stats, "success": False, **_cloudflare_upload_mark(network_execution)}, errors

    if download_speed < settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:
        errors.append(
            f"Cloudflare download speed inadequate: {download_speed:.2f} Mbps achieved, {settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:.0f} Mbps required"
        )
        success = False

    if package_download_speed < settings.verifyx.NETWORK_MIN_PACKAGE_DOWNLOAD_SPEED_MBPS:
        errors.append(
            f"Package download speed inadequate: {package_download_speed:.2f} Mbps achieved, {settings.verifyx.NETWORK_MIN_PACKAGE_DOWNLOAD_SPEED_MBPS:.0f} Mbps required"
        )
        success = False

    return {**stats, "success": success}, errors


def _verify_storage_test(challenge_data: dict, response_data: dict) -> Tuple[dict, List[str]]:
    storage_execution = response_data["storage_execution"]

    if storage_execution.get("error"):
        return _get_storage_stats(storage_execution, False), [storage_execution["error"]]

    errors = []
    success = True

    storage_challenge = challenge_data["storage_challenge"]
    expected_sparse_bytes = storage_challenge["minimum_free_storage_gb"] * GB_TO_BYTES
    if storage_execution["allocated_space_bytes"] < expected_sparse_bytes:
        allocated_gb = storage_execution["allocated_space_bytes"] / GB_TO_BYTES
        required_gb = expected_sparse_bytes / GB_TO_BYTES
        errors.append(f"Insufficient storage: {allocated_gb:.0f} GB allocated, {required_gb:.0f} GB required")
        success = False

    stats = _get_storage_stats(storage_execution, success)

    return stats, errors


def _verify_xet_test(challenge_data: dict, response_data: dict) -> Tuple[dict, List[str]]:
    xet_challenge = challenge_data.get("xet_challenge") or {}
    xet_execution = response_data.get("xet_execution") or {}
    expected_download = xet_challenge.get("download") or {}

    if not expected_download.get("url"):
        return {
            "status": "skipped",
            "success": True,
            "bytes_downloaded": 0,
            "speed_mbps": 0.0,
            "elapsed_ms": 0,
            "token_fetch_ms": 0,
            "hash": "",
        }, []

    status = xet_execution.get("status", "failed")
    success = bool(xet_execution.get("success"))
    speed_mbps = xet_execution.get("speed_mbps", 0.0)
    errors: List[str] = []

    if status == "failed":
        errors.append(f"Xet execution failed: {xet_execution.get('error', 'Unknown error')}")
        success = False
    elif speed_mbps < settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:
        errors.append(
            f"Xet download speed inadequate: {speed_mbps:.2f} Mbps achieved, "
            f"{settings.verifyx.NETWORK_MIN_DOWNLOAD_SPEED_MBPS:.0f} Mbps required"
        )
        success = False

    if xet_execution.get("pkg") != expected_download.get("pkg"):
        errors.append(f"Resource validation failed: {xet_execution.get('pkg', '')}")
        success = False

    if xet_execution.get("bytes_downloaded", 0) != expected_download.get("size", 0):
        errors.append(f"Size validation failed for {xet_execution.get('pkg', '')}")
        success = False

    if xet_execution.get("hash") != expected_download.get("hash"):
        errors.append(f"Integrity check failed for {xet_execution.get('pkg', '')}")
        success = False

    return {
        "status": status,
        "success": success,
        "bytes_downloaded": xet_execution.get("bytes_downloaded", 0),
        "speed_mbps": speed_mbps,
        "elapsed_ms": xet_execution.get("elapsed_ms", 0),
        "token_fetch_ms": xet_execution.get("token_fetch_ms", 0),
        "hash": xet_execution.get("hash", ""),
        "error": xet_execution.get("error"),
    }, errors


def _is_speed_reading(value: object) -> bool:
    """A usable Mbps reading: a finite positive number, or 0 (how a failed direction reads).

    A bool, a string, NaN, ±inf or a negative number is not one — both vendored libraries only
    serializes f64, so any such value is a malformed payload and must never reach EMA arithmetic.
    """
    if _is_positive_number(value):
        return math.isfinite(value)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def _format_mbps(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return "none"


def _verifyx_test_times_ms(response_data: dict) -> dict:
    # how long each VerifyX test ran on the executor; a time it did not report is None
    network_execution = response_data.get("network_execution") or {}
    download = network_execution.get("download") or {}
    size, speed_mbps = download.get("size"), download.get("speed_mbps")
    return {
        "memory_ms": (response_data.get("memory_execution") or {}).get("execution_time_ms"),
        "storage_ms": (response_data.get("storage_execution") or {}).get("execution_time_ms"),
        "network_ms": network_execution.get("execution_time_ms"),
        # the library always reports the download's `time_ms` as 0; its speed is size * 8 / 1e6 / seconds
        "package_ms": (
            round(size * 8 / (speed_mbps * 1000))
            if _is_positive_number(size) and _is_positive_number(speed_mbps)
            else None
        ),
    }


def _log_verifyx_network_speeds(network: dict, response_data: dict, default_extra: dict) -> None:
    package_download_mbps = network.get("package_download_speed")
    cloudflare_download_mbps = network.get("capacity_download_speed")
    cloudflare_upload_mbps = network.get("upload_speed")
    exec_id = default_extra.get("executor_uuid") or "none"
    test_times_ms = _verifyx_test_times_ms(response_data)
    message = (
        "VerifyX network speeds "
        f"package_download_mbps={_format_mbps(package_download_mbps)} "
        f"cloudflare_download_mbps={_format_mbps(cloudflare_download_mbps)} "
        f"cloudflare_upload_mbps={_format_mbps(cloudflare_upload_mbps)} "
        f"success={network.get('success')} "
        f"cloudflare_fallback={network.get('cloudflare_fallback', False)} "
        + "".join(f"{key}={value} " for key, value in test_times_ms.items())
        + f"exec={exec_id}"
    )
    logger.info(
        _m(
            message,
            extra=get_extra_info(
                {
                    **default_extra,
                    "package_download_mbps": package_download_mbps,
                    "cloudflare_download_mbps": cloudflare_download_mbps,
                    "cloudflare_upload_mbps": cloudflare_upload_mbps,
                    "network_success": network.get("success"),
                    **test_times_ms,
                }
            ),
        )
    )


def _perform_verification_checks(payload: dict, *, record_tally: bool = True) -> Dict[str, Any]:
    challenge_data = payload["challenge_data"]
    response_data = payload["response_data"]

    network_stats, network_errors = _verify_network_test(
        challenge_data, response_data, record_tally=record_tally
    )
    memory_stats, memory_errors = _verify_memory_test(challenge_data, response_data)
    storage_stats, storage_errors = _verify_storage_test(challenge_data, response_data)
    all_errors = network_errors + memory_errors + storage_errors

    required_checks = [
        memory_stats["success"],
    ]

    if settings.FEATURE_FLAGS.get(FeatureFlag.VERIFYX_NETWORK_VALIDATION, False):
        required_checks.append(network_stats["success"])

    if not settings.debug.SKIP_STORAGE_CHECK:
        required_checks.append(storage_stats["success"])

    result = {
        "success": all(required_checks),
        "network": network_stats,
        "hard_disk": storage_stats,
        "ram": memory_stats,
        "errors": all_errors,
    }

    if "xet_execution" in response_data:
        xet_stats, xet_errors = _verify_xet_test(challenge_data, response_data)
        # Evaluation-only (record_tally=False, the liumd shadow): no unmarked Xet log either.
        if record_tally:
            log_extra = {
                "xet_status": xet_stats.get("status"),
                "xet_success": xet_stats.get("success"),
                "xet_bytes_downloaded": xet_stats.get("bytes_downloaded"),
                "xet_speed_mbps": xet_stats.get("speed_mbps"),
                "xet_elapsed_ms": xet_stats.get("elapsed_ms"),
                "xet_token_fetch_ms": xet_stats.get("token_fetch_ms"),
                "xet_hash": xet_stats.get("hash"),
                "xet_error": xet_stats.get("error"),
                "xet_errors": xet_errors,
            }
            if xet_stats.get("success"):
                logger.info(_m("VerifyX Xet execution passed", extra=get_extra_info(log_extra)))
            else:
                logger.warning(_m("VerifyX Xet execution failed", extra=get_extra_info(log_extra)))
        result["xet"] = xet_stats

    return result
