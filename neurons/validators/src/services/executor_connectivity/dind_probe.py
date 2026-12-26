import asyncio
import logging
import secrets
import socket
import time
from typing import Any

import asyncssh
from asyncssh import SSHClientConnection, SSHKey

from core.docker_utils import DockerCommand
from core.utils import _m, get_extra_info
from services.const import DOCKER_DIND_IMAGE, DOCKER_DIND_IMAGE_AARCH64
from services.executor_connectivity.models import (
    DIND_INNER_DOCKERD_DOWN,
    DIND_INNER_DOCKERD_IPTABLES,
    DindLogCause,
    DindProbeResult,
    PortPair,
)
from services.ssh_service import SSHService
from services.node_host import node_ssh_connect

logger = logging.getLogger(__name__)

# DAH-2588: how long sshd inside the DinD container may take to accept a login. Measured in
# prod the container is ready in ~3s (p99 ~7s, max ~10s), so the fixed 5s wait this replaced
# sat right on the median and refused roughly one probe in 130 — and a refused probe reads as
# "no sysbox", which delists an unrented executor for the whole cycle. Polling is also cheaper
# than a longer sleep: a ready container is caught at ~3s instead of always waiting.
#
# The per-attempt timeout is deliberately not tightened to the poll interval: asyncssh counts TCP
# connect, key exchange AND authentication against it, none of which carry over to the next
# attempt, so a host slow enough to need 6s would fail every single try. An attempt is shortened
# only when less than 20s of the deadline is left, which is time it could not have used anyway.
# DAH-5419: `docker run` over SSH has no timeout of its own; a stuck daemon held it until the task was dropped.
# Long enough for a first pull of the DinD image. It is enforced on the node (`timeout -s KILL`): cancelling only
# our SSH wait leaves the remote CLI running, and it could create the container after the removal in `finally`.
DIND_RUN_TIMEOUT_SECONDS = 180
# the shortest create a cycle short on time still gets; the caller's deadline keeps time for the checks after this one
DIND_MIN_RUN_TIMEOUT_SECONDS = 30
# our own wait on top of it, for an SSH channel that hangs after the remote command is gone
DIND_RUN_SSH_GRACE_SECONDS = 30
# DAH-5844: measured 5 Nov 15:31-18:17Z over 5000 connects, sshd answered at p50 10s, p90 16s, p99 30s (cut off by
# the old 30s wait), a single attempt took up to 21s, and about one probe in ten never answered, its inner dockerd
# up 25-45s before the give-up. So up to 60s with 20s attempts, never past the cycle deadline and never below
# the old 30s.
DIND_SSH_READY_TIMEOUT_SECONDS = 60
DIND_MIN_SSH_READY_TIMEOUT_SECONDS = 30
DIND_SSH_CONNECT_TIMEOUT_SECONDS = 20
DIND_SSH_POLL_INTERVAL_SECONDS = 1.5
# cap on the one `docker logs` + `docker exec tail` read of a failed container (DAH-2856)
DIND_DIAGNOSTICS_TIMEOUT_SECONDS = 15

# (pattern in the log, the cause it names); the first matching pattern wins
DIND_LOG_CAUSES: tuple[tuple[str, DindLogCause], ...] = (
    (
        "can't initialize iptables table",
        DindLogCause(
            DIND_INNER_DOCKERD_IPTABLES,
            "the inner dockerd cannot use legacy iptables: the host runs iptables in nf_tables mode and "
            "the ip_tables/iptable_nat kernel modules are not loaded. Fix on the host: "
            "`sudo modprobe -a ip_tables iptable_nat iptable_filter` (nvidia_docker_sysbox_setup.sh "
            "--check shows it)",
        ),
    ),
    (
        "failed to start daemon",
        DindLogCause(DIND_INNER_DOCKERD_DOWN, "the inner dockerd did not start"),
    ),
)
# the validator log gets this much of the container log; the provider-facing error gets the one matching
# line, head first (dockerd's real iptables line measured 333 chars on EC2, run 20260917T180704Z-2185)
DIND_LOG_EXCERPT_MAX_CHARS = 1500
DIND_LOG_LINE_MAX_CHARS = 400
DIND_SSHD_NOT_READY_MESSAGE = (
    "sshd inside the DinD container did not answer in time and its log shows no dockerd error"
)
DIND_SSHD_NOT_READY = DindLogCause("DIND_SSHD_NOT_READY", DIND_SSHD_NOT_READY_MESSAGE)


def describe_ssh_error(error: Exception, port: PortPair) -> str:
    """The provider-facing ssh fact; a connect timeout has no text of its own."""
    if isinstance(error, TimeoutError):
        # a provider report: a router flood/DoS filter dropped this connect right after the port test
        return (
            f"ssh to port {port.external}: connect timed out; check the forwarding of that port, and that "
            "no router or firewall flood protection blocks our checks"
        )
    return f"ssh to port {port.external}: {(str(error) or type(error).__name__)[:120]}"


# DAH-3634: `docker run` itself refused by the NVIDIA container hook. Every hook line counts
# except `mount error`: that is sysbox's shiftfs fallback (nvidia_docker_sysbox_setup.sh --check)
# and keeps SYSBOX_REQUIRED_MISSING. `NVIDIA_RUNTIME_MISMATCH` is the executor updater's name
# for the same host condition (watchtower/src/watchtower.py RUNTIME_PROBE_NVIDIA_MISMATCH).
_HOOK_LINE_START = "nvidia-container-cli:"
_SYSBOX_HOOK_ERROR = "nvidia-container-cli: mount error:"
# The toolkit's CDI mode refuses `--gpus`; that line has no `nvidia-container-cli:` prefix.
_CDI_HOOK_ERROR = "invoking the NVIDIA Container Runtime Hook directly"
# nvidia-container-runtime-hook's own refusal before it calls nvidia-container-cli: it cannot read the
# container's config.json (a logrus `level=error msg=` line, so it has no `nvidia-container-cli:` prefix).
_OCI_SPEC_HOOK_ERROR = "failed to open OCI spec file"
_HOOK_LINE_MARKERS = (_HOOK_LINE_START, _CDI_HOOK_ERROR, _OCI_SPEC_HOOK_ERROR)

# /proc/self/uid_map inside the sysbox probe container (G21), logged as `uid_map` on "Sysbox check ok"
UID_MAP_USER_NAMESPACE = "user_namespace"
UID_MAP_IDENTITY = "identity"
UID_MAP_UNREADABLE = "unreadable"

DOCKER_RUN_CAUSES: tuple[tuple[str, DindLogCause], ...] = (
    (
        _CDI_HOOK_ERROR,
        DindLogCause(
            "NVIDIA_TOOLKIT_CDI_MODE",
            "the NVIDIA container toolkit is in CDI mode, which refuses GPU containers started with --gpus",
        ),
    ),
    (
        "nvml error: driver/library version mismatch",
        DindLogCause(
            "NVIDIA_RUNTIME_MISMATCH",
            "the NVIDIA container hook cannot start a GPU container: the kernel driver and the user-space "
            "NVIDIA library are different versions (a driver update without a reboot)",
        ),
    ),
    (
        # the GPUs work; the hook cannot read the container spec (runtime or toolkit setup or permissions,
        # for example after a Docker root change), so "make nvidia-smi work" would be the wrong advice
        _OCI_SPEC_HOOK_ERROR,
        DindLogCause(
            "NVIDIA_HOOK_SPEC_UNREADABLE",
            "the NVIDIA container hook cannot read the container's spec",
        ),
    ),
    (
        _HOOK_LINE_START,
        DindLogCause(
            "NVIDIA_CONTAINER_HOOK_FAILED",
            "the NVIDIA container hook cannot start a GPU container on the host",
        ),
    ),
)
DOCKER_RUN_ERROR_LINE_MAX_CHARS = 400
# `docker run` was killed while it still downloaded the probe's own image, so nothing about the node was measured
DIND_IMAGE_PULL_UNFINISHED = "DIND_IMAGE_PULL_UNFINISHED"


def _unfinished_image_pull(stderr: str) -> DindLogCause | None:
    # docker ends a finished pull with `Status:` and a failed run with `docker:`; a killed one has neither
    if any(line.startswith(("Status:", "docker:")) for line in stderr.splitlines()):
        return None
    for image in (DOCKER_DIND_IMAGE, DOCKER_DIND_IMAGE_AARCH64):
        if f"Unable to find image '{image}' locally" in stderr:
            return DindLogCause(
                DIND_IMAGE_PULL_UNFINISHED,
                f"the node was still downloading our test image when the time was up. Run `docker pull {image}` on the "
                "host once",
            )
    return None


def diagnose_docker_run_error(stderr: str | None) -> DindLogCause | None:
    """Name the cause when the NVIDIA container hook refused `docker run` of the DinD container, or the
    download of its image did not finish; None for anything else (a bound host port, a name conflict, a sysbox
    mount error).

    The message quotes the hook's own line (from `nvidia-container-cli:` on, capped), so the
    provider sees the hook's error in the event and not only the validator's reading of it.
    """
    hook_lines = [
        line[min(line.find(m) for m in _HOOK_LINE_MARKERS if m in line) :].strip()
        for line in (stderr or "").splitlines()
        if any(m in line for m in _HOOK_LINE_MARKERS) and _SYSBOX_HOOK_ERROR not in line
    ]
    for pattern, cause in DOCKER_RUN_CAUSES:
        line = next((ln for ln in hook_lines if pattern in ln), None)
        if line is not None:
            return DindLogCause(
                cause.code,
                f"{cause.message}. docker said: {line[:DOCKER_RUN_ERROR_LINE_MAX_CHARS]}",
            )
    return _unfinished_image_pull(stderr or "")


def diagnose_dind_log(log_text: str | None) -> DindLogCause:
    """Name the cause for a DinD container whose sshd never answered.

    The message carries the matching log line (capped), so the provider sees dockerd's own error
    in the event and not only the validator's reading of it.
    """
    text = log_text or ""
    for pattern, cause in DIND_LOG_CAUSES:
        if pattern in text:
            line = next((ln for ln in text.splitlines() if pattern in ln), "")
            line = line.strip()[:DIND_LOG_LINE_MAX_CHARS]
            if line:
                return DindLogCause(cause.code, f"{cause.message}. dockerd said: {line}", dockerd_line=line)
            return cause
    return DIND_SSHD_NOT_READY

# DAH-3593: failures that come from the node or the network between us — a connect/login timeout,
# a refused or dropped socket, an SSH error from the container's sshd. Logged at WARNING without a
# traceback; every other exception in the probe is ours and stays ERROR.
_NODE_SIDE_ERRORS: tuple[type[BaseException], ...] = (
    asyncio.TimeoutError,
    asyncssh.Error,
    ConnectionError,  # refused, reset, aborted
    socket.gaierror,
    socket.timeout,
)


def ssh_ready_timeout(deadline_monotonic: float | None) -> float:
    """The SSH-ready wait: the full wait, cut to the cycle deadline but never below the old 30s, so a cycle
    short on time ends no later than before (DAH-5844)."""
    if deadline_monotonic is None:
        return DIND_SSH_READY_TIMEOUT_SECONDS
    left = deadline_monotonic - time.monotonic()
    return max(DIND_MIN_SSH_READY_TIMEOUT_SECONDS, min(DIND_SSH_READY_TIMEOUT_SECONDS, left))


# How long the removal of a probe container may take. Enforced on the node, as DIND_RUN_TIMEOUT_SECONDS is;
# the grace covers an SSH link that died. 20 s in all: it runs inside the 60 s limit of a semi-batch chunk.
REMOVE_TIMEOUT_SECONDS = 15
REMOVE_SSH_GRACE_SECONDS = 5


async def remove_probe_container(ssh_client: SSHClientConnection, name: str) -> None:
    """Raises TimeoutError when the node's Docker did not answer in time."""
    async with asyncio.timeout(REMOVE_TIMEOUT_SECONDS + REMOVE_SSH_GRACE_SECONDS):
        result = await ssh_client.run(
            f"timeout -s KILL {REMOVE_TIMEOUT_SECONDS} {DockerCommand.remove_with_volumes(name)}"
        )
    # `timeout` sent SIGKILL: 137 from a shell, -1 from asyncssh, 124 from the Rust coreutils of newer Ubuntu
    if result.exit_status in (124, 137, -1):
        raise TimeoutError(f"docker rm did not end within {REMOVE_TIMEOUT_SECONDS} s")


class DindVerifier:
    """Verifies Docker-in-Docker capability."""

    def __init__(self, ssh_service: SSHService):
        self.ssh_service = ssh_service

    async def verify(
        self,
        port: PortPair,
        *,
        ssh_client: SSHClientConnection,
        host: str,
        container_name_prefix: str,
        sysbox: bool,
        log_ctx: dict | None = None,
        deadline_monotonic: float | None = None,
    ) -> DindProbeResult:
        """Verify DinD on port. `deadline_monotonic`: the cycle time budget the create must end within."""
        # unique per probe: every validator names its probe container_<miner hotkey>_<port>, and each probe removes its
        # name on the way out, so a second probe on the same host and port (another validator, or another lane of
        # ours) removed a live probe's container mid-check; the prefix stays, rentals clear probes by it
        name = f"{container_name_prefix}_{port.external}_{secrets.token_hex(4)}"
        log_ctx = {**(log_ctx or {}), "port": port.internal, "sysbox_requested": sysbox, "probe_container": name}
        run_timeout = DIND_RUN_TIMEOUT_SECONDS
        if deadline_monotonic is not None:
            left = int(deadline_monotonic - time.monotonic())
            run_timeout = max(DIND_MIN_RUN_TIMEOUT_SECONDS, min(run_timeout, left))
            if run_timeout < DIND_RUN_TIMEOUT_SECONDS:
                log_ctx["run_timeout"] = run_timeout
        created = False
        sshd_answered = False
        sysbox_timed_out = False

        try:
            logger.info(_m("DinD start", extra=get_extra_info(log_ctx)))

            private_key, public_key = self.ssh_service.generate_keypair()
            cmd = DockerCommand.run_dind(name, port.internal, public_key.strip(), sysbox)
            logger.debug("run: %s...", cmd[:100])

            cmd = f"timeout -s KILL {run_timeout} {cmd}"
            async with asyncio.timeout(run_timeout + DIND_RUN_SSH_GRACE_SECONDS):
                result = await ssh_client.run(cmd)
            if result.exit_status != 0:
                error_msg = result.stderr.strip() if result.stderr and isinstance(result.stderr, str) else "unknown error"
                # carried whether or not the probe asked for sysbox-runc: the executor's own sysbox
                # self-report (machine_scrape.check_sysbox_gpu_compatibility) runs the same hook on the
                # same host, so a refusal without sysbox-runc has the same cause
                cause = diagnose_docker_run_error(error_msg)
                cause_code = cause.code if cause else None
                # DAH-3593: the host's dockerd refused the run (a port already bound on the host,
                # most of the time) — the provider's state; the verdict line scores it.
                failure_extra = get_extra_info(
                    {**log_ctx, "reason": "dind_run_refused_by_host", "error": error_msg, "cause": cause_code}
                )
                logger.warning(_m("DinD creation failed", extra=failure_extra))
                return DindProbeResult(
                    success=False,
                    log_text=f"dind: check failed port={port.internal}",
                    sysbox_runtime=sysbox,
                    port=port,
                    error=cause,
                )

            logger.info(_m("DinD container created", extra=get_extra_info(log_ctx)))
            created = True

            # Test SSH
            pkey = asyncssh.import_private_key(private_key)
            async with await self._connect_retrying_until_sshd_answers(
                host, port, pkey, log_ctx, ssh_ready_timeout(deadline_monotonic)
            ) as ssh:
                sshd_answered = True
                if sysbox:
                    measured = await self._sysbox_works(ssh, log_ctx)
                    sysbox_timed_out = measured is None
                    sysbox = measured is True

            logger.info(_m("DinD check ok", extra=get_extra_info({**log_ctx, "sysbox_result": sysbox})))

            return DindProbeResult(
                success=True,
                log_text=f"dind: check ok port={port.internal}",
                sysbox_runtime=sysbox,
                port=port,
                sysbox_timed_out=sysbox_timed_out,
            )

        except Exception as e:
            if isinstance(e, _NODE_SIDE_ERRORS):
                # DAH-3593: sshd inside the DinD container never answered, or the node dropped the
                # connection — one WARNING per executor per cycle, no traceback. Anything else is
                # the validator's own failure and keeps ERROR with the traceback.
                logger.warning(
                    _m(
                        "DinD check failed",
                        extra=get_extra_info(
                            {**log_ctx, "reason": "dind_node_unreachable", "error": str(e) or type(e).__name__}
                        ),
                    )
                )
            else:
                logger.error(
                    _m("DinD check failed", extra=get_extra_info({**log_ctx, "error": str(e)})),
                    exc_info=True,
                )
            error: DindLogCause | None = None
            if created and not sshd_answered and sysbox:
                error = await self._diagnose_unanswered_container(ssh_client, name, e, port, log_ctx)
            return DindProbeResult(
                success=False,
                log_text=f"dind: check failed port={port.internal}",
                sysbox_runtime=sysbox,
                port=port,
                error=error,
                sshd_never_answered=created and not sshd_answered and isinstance(e, _NODE_SIDE_ERRORS),
            )
        finally:
            # One removal on every way out — ok, failed, raised, and cancelled (the validation
            # fast path cancels this check when the sibling lane stops), so no probe container
            # keeps its port bound until the next wave's stale-container cleanup. The diagnosis
            # above has already read the container's logs by the time this runs.
            await self._remove_container(ssh_client, name, log_ctx)

    async def _remove_container(self, ssh_client: SSHClientConnection, name: str, log_ctx: dict[str, Any]) -> None:
        try:
            await remove_probe_container(ssh_client, name)
        except Exception as e:  # noqa: BLE001 — the probe's own verdict is already decided
            logger.warning(
                _m("DinD container removal failed", extra=get_extra_info({**log_ctx, "error": str(e)}))
            )

    async def _sysbox_works(self, ssh: SSHClientConnection, log_ctx: dict[str, Any]) -> bool | None:
        """Run hello-world inside the DinD container; True when it exits 0 within 30s, None when it timed out.

        A timeout measured nothing: on a busy rented host (30 Oct, pod c0877f60) it is load, not a missing
        Sysbox, and reading it as False forgot the node's verified Sysbox, so the renter's next launches ran
        their Docker-in-Docker image without Sysbox and Docker could not start inside.

        daturaai/dind loads hello-world into the inner dockerd at start (DAH-1959), so no registry
        pull is needed; when that load failed, docker falls back to a Docker Hub pull.
        """
        try:
            result = await asyncio.wait_for(ssh.run("docker run --rm hello-world"), timeout=30)
        except asyncio.TimeoutError:
            timed_out = {**log_ctx, "error": "sysbox check timed out after 30s"}
            logger.warning(_m("Sysbox check failed", extra=get_extra_info(timed_out)))
            return None
        else:
            if result.exit_status == 0:
                uid_map = await self._read_uid_map(ssh)
                logger.info(_m("Sysbox check ok", extra=get_extra_info({**log_ctx, "uid_map": uid_map})))
                return self._user_namespace_allows_sysbox(uid_map, log_ctx)
            error_msg = result.stderr.strip() if result.stderr and isinstance(result.stderr, str) else "unknown error"
        logger.warning(_m("Sysbox check failed", extra=get_extra_info({**log_ctx, "error": error_msg})))
        return False

    @staticmethod
    async def _read_uid_map(ssh: SSHClientConnection) -> str:
        """`user_namespace`, `identity` or `unreadable` for /proc/self/uid_map inside the sysbox probe container.

        Sysbox always runs a container in a user namespace; runc, privileged or not, keeps the host's identity
        map (`0 0 4294967295`). The `docker` that started this container is the node's own binary, so
        hello-world passing does not show sysbox ran it.
        """
        try:
            result = await asyncio.wait_for(ssh.run("cat /proc/self/uid_map"), timeout=10)
        except (asyncio.TimeoutError, asyncssh.Error, OSError):
            return UID_MAP_UNREADABLE
        fields = (result.stdout or "").split() if isinstance(result.stdout, str) else []
        if result.exit_status != 0 or len(fields) < 3:
            return UID_MAP_UNREADABLE
        if fields[:3] == ["0", "0", "4294967295"]:
            return UID_MAP_IDENTITY
        return UID_MAP_USER_NAMESPACE

    @staticmethod
    def _user_namespace_allows_sysbox(uid_map: str, log_ctx: dict[str, Any]) -> bool:
        """False only for the identity map (logged as SYSBOX_IDENTITY_UID_MAP). True for a user namespace
        and for an unreadable map (logged as SYSBOX_UID_MAP_UNREADABLE: no answer decides nothing).
        """
        if uid_map == UID_MAP_USER_NAMESPACE:
            return True
        if uid_map == UID_MAP_UNREADABLE:
            logger.warning(_m("SYSBOX_UID_MAP_UNREADABLE", extra=get_extra_info(log_ctx)))
            return True
        logger.warning(_m("SYSBOX_IDENTITY_UID_MAP", extra=get_extra_info(log_ctx)))
        return False

    async def _diagnose_unanswered_container(
        self,
        ssh_client: SSHClientConnection,
        name: str,
        ssh_error: Exception,
        port: PortPair,
        log_ctx: dict[str, Any],
    ) -> DindLogCause:
        """Read the container's logs while it still exists and name the cause (DAH-2856).

        Best-effort: a failed read still yields the generic cause, never an exception — the
        caller is on its way to remove the container and report the miss.
        """
        try:
            result = await asyncio.wait_for(
                ssh_client.run(DockerCommand.dind_diagnostics(name)),
                timeout=DIND_DIAGNOSTICS_TIMEOUT_SECONDS,
            )
            stdout = result.stdout if isinstance(result.stdout, str) else ""
        except Exception as read_error:
            # diagnosis must not mask the probe result
            stdout = f"(could not read the container log: {read_error})"
        cause = diagnose_dind_log(stdout)
        if cause.code == DIND_SSHD_NOT_READY.code:
            # the log said nothing, so the ssh error is the only fact left for the provider
            cause = DindLogCause(cause.code, f"{cause.message} ({describe_ssh_error(ssh_error, port)})")
        logger.warning(
            _m(
                "DinD container started but sshd never answered",
                extra=get_extra_info(
                    {
                        **log_ctx,
                        "cause": cause.code,
                        "ssh_error": str(ssh_error),
                        "log_excerpt": stdout[-DIND_LOG_EXCERPT_MAX_CHARS:],
                    }
                ),
            )
        )
        return cause

    async def _connect_retrying_until_sshd_answers(
        self,
        host: str,
        port: PortPair,
        pkey: SSHKey,
        log_ctx: dict[str, Any],
        ready_timeout: float = DIND_SSH_READY_TIMEOUT_SECONDS,
    ) -> SSHClientConnection:
        """Connect to the freshly started DinD container, retrying until sshd answers.

        The deadline caps the whole wait, not just the moment an attempt starts: a hanging
        attempt gets whatever is left of the budget rather than a fresh 12s on top of it, so a
        blackholed port cannot stretch the probe past `ready_timeout` (DAH-2272
        exists because one such hang stalled the pipeline). No attempt starts once the deadline
        has passed either — a poll that resumes late would otherwise get a negative budget and
        report a timeout in place of the real connection error. The last failure is raised as is,
        so the caller still logs that error (a refused connection and an unreachable host are
        different diagnoses).
        """
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + ready_timeout
        attempts = 0
        last_error: Exception | None = None

        while loop.time() < deadline:
            attempts += 1
            attempt_timeout_seconds = min(
                DIND_SSH_CONNECT_TIMEOUT_SECONDS, deadline - loop.time()
            )
            try:
                connection = await node_ssh_connect(
                    host=host,
                    port=port.external,
                    username="root",
                    client_keys=[pkey],
                    known_hosts=None,
                    connect_timeout=attempt_timeout_seconds,
                    login_timeout=attempt_timeout_seconds,
                )
            except Exception as error:
                last_error = error
                if loop.time() + DIND_SSH_POLL_INTERVAL_SECONDS >= deadline:
                    break
                await asyncio.sleep(DIND_SSH_POLL_INTERVAL_SECONDS)
                continue

            logger.info(
                _m(
                    "DinD SSH connected",
                    extra=get_extra_info(
                        {
                            **log_ctx,
                            "ssh_ready_sec": round(loop.time() - started_at, 2),
                            "ssh_attempts": attempts,
                        }
                    ),
                )
            )
            return connection

        # DAH-3593: DEBUG — the caller logs the error this raises, so this was a second line for
        # the same outcome.
        logger.debug(
            _m(
                "DinD SSH not ready before deadline",
                extra=get_extra_info(
                    {
                        **log_ctx,
                        "ssh_waited_sec": round(loop.time() - started_at, 2),
                        "ssh_attempts": attempts,
                    }
                ),
            )
        )
        raise last_error


class DindProbe:
    """Runs DinD verification via published SSH port."""

    def __init__(self, verifier: DindVerifier):
        self.verifier = verifier

    async def verify(
        self,
        port: PortPair,
        *,
        ssh_client: SSHClientConnection,
        host: str,
        container_name_prefix: str,
        sysbox_runtime: bool,
        log_ctx: dict | None = None,
        deadline_monotonic: float | None = None,
    ) -> DindProbeResult:
        return await self.verifier.verify(
            port,
            ssh_client=ssh_client,
            host=host,
            container_name_prefix=container_name_prefix,
            sysbox=sysbox_runtime,
            log_ctx=log_ctx,
            deadline_monotonic=deadline_monotonic,
        )
