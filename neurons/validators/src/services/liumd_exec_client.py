"""Validator side of `liumd run` over an SSH exec channel.

The executor image ships `liumd` at `LIUMD_BINARY_PATH`. On the SSH session the pipeline already holds
(`Context.ssh`), this client opens one exec channel running `liumd run` (`liumd_command()`) — no
arguments, no environment, no pty — writes the signed intent (`build_intent` + `sign_intent`, the
same document `POST /verify` takes) to its stdin, closes stdin, and reads stdout to EOF, at most
`MAX_ANSWER_BYTES`, plus the exit status. stderr carries log lines only and is drained, not parsed.

The exit status says what stdout is:

- 0: the `VerifyResult` document, read by `parse_answer` exactly as the HTTP path reads it;
- 2, 4, 5, 6: one refusal document (`LiumdRefusal`): 2 = invalid_json | invalid_intent,
  4 = bad_signature | intent_refused, 5 = nonce_replayed | busy, 6 = agent_error;
- 126, 127, or a channel that does not open: no liumd on this host (`not_supported`), so the
  caller keeps the SSH path.

Anything else raises `LiumdUnavailable(reason)`. The host's miner hotkey is the host's own
setting (`/etc/liumd/miner_hotkey`); the validator never sends `LIUMD_MINER_HOTKEY` or any other
variable, so nothing on this side can change what the host checks the intent against.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import time
from dataclasses import dataclass
from typing import Any

import asyncssh
from services.executor_api_client import (
    COLLECT_DOMAIN_DOCKER,
    COLLECT_DOMAIN_GPU_HEALTH,
    COLLECT_DOMAIN_HOST,
    COLLECT_DOMAIN_NETWORK,
    COLLECT_DOMAIN_RENTALS,
    COLLECT_DOMAIN_SECURITY,
    COLLECT_SCHEMA,
    DETAIL_MAX_CHARS,
    MAX_ANSWER_BYTES,
    LiumdAnswer,
    LiumdUnavailable,
    parse_answer,
    sign_intent,
)

from core.config import settings

USER_LIUMD_PATH = '"$HOME/.local/bin/liumd"'


def liumd_paths_sh() -> str:
    """Shell prefix setting `$b` (the liumd to run) and `$t` (where a refresh installs it).

    Root runs and installs `LIUMD_BINARY_PATH`. A non-root SSH user cannot write that system path
    (prod 18 Nov: `install: cannot create regular file '/usr/local/bin/liumd': Permission denied`), so
    it installs `$HOME/.local/bin/liumd` and runs that copy once it exists, else the system one.
    """
    system = shlex.quote(settings.LIUMD_BINARY_PATH)
    return (
        f"b={system}; t={system}; "
        f'if [ "$(id -u)" != 0 ]; then t={USER_LIUMD_PATH}; [ -x "$t" ] && b="$t"; fi; '
    )


def liumd_command() -> str:
    return liumd_paths_sh() + 'exec "$b" run'


def collect_command(domain: str = "host") -> str:
    """The exec command for one collection domain. The wire spells the GPU health domain with an
    underscore and the CLI with a hyphen; the domain is a fixed constant, never peer text."""
    spelling = {"gpu_health": "gpu-health"}.get(domain, domain)
    return liumd_paths_sh() + f'exec "$b" collect {shlex.quote(spelling)}'


# The refusal codes each exit status may carry (lium.local_verify/1's ErrorCode). Anything else in
# a refusal document is reported as `unexpected_error`, so a log label never carries peer text.
REFUSAL_ERRORS_BY_EXIT: dict[int, frozenset[str]] = {
    2: frozenset({"invalid_json", "invalid_intent"}),
    4: frozenset({"bad_signature", "intent_refused"}),
    5: frozenset({"nonce_replayed", "busy"}),
    6: frozenset({"agent_error"}),
}
NOT_SUPPORTED_EXITS = frozenset({126, 127})
STDERR_TAIL_BYTES = 4 * 1024
MAX_STDERR_BYTES = 256 * 1024
READ_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class LiumdRefusal:
    """`liumd run` refused the intent: which exit status, which code, and its capped detail."""

    exit_status: int
    error: str
    detail: str
    # Whether the document echoed this intent's nonce and executor (liumd echoes them whenever
    # the intent carried both, even for a refusal).
    echoed: bool
    round_trip_ms: int


@dataclass(frozen=True)
class LiumdCollectSnapshot:
    """`liumd collect <domain>` answered one typed snapshot."""

    nonce: str
    executor_uuid: str
    collected_at: int
    elapsed_ms: int
    snapshot: dict[str, Any]
    build_sha: str
    round_trip_ms: int


# The domain names the answer is valid for; one dataclass, the caller knows which it asked for.
LiumdHostSnapshot = LiumdCollectSnapshot
LiumdDockerSnapshot = LiumdCollectSnapshot
LiumdNetworkSnapshot = LiumdCollectSnapshot
LiumdRentalsSnapshot = LiumdCollectSnapshot
LiumdSecuritySnapshot = LiumdCollectSnapshot


@dataclass(frozen=True)
class LiumdGpuHealthSnapshot:
    """`liumd collect gpu-health` answered one typed GPU health snapshot."""

    nonce: str
    executor_uuid: str
    collected_at: int
    elapsed_ms: int
    snapshot: dict[str, Any]
    build_sha: str
    round_trip_ms: int


@dataclass(frozen=True)
class _Finished:
    exit_status: int | None
    stdout: bytes
    oversized: bool
    stderr_tail: bytes
    stderr_flood: bool = False


async def _read_capped(reader, limit: int) -> tuple[bytes, bool]:
    """Up to `limit` bytes of `reader` and whether it had more. Stops reading past the cap."""
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await reader.read(READ_CHUNK_BYTES)
        if not chunk:
            return b"".join(chunks), False
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            return b"".join(chunks)[:limit], True


async def _drain_tail(reader, keep: int, limit: int, on_flood) -> tuple[bytes, bool]:
    """Read `reader`, keeping the last `keep` bytes and giving up past `limit` bytes in total
    (`on_flood` is called then): the channel's flow control stalls the remote side when a stream
    nobody reads fills its window, and the remote side is the provider's to write."""
    tail = b""
    total = 0
    while True:
        chunk = await reader.read(READ_CHUNK_BYTES)
        if not chunk:
            return tail, False
        total += len(chunk)
        if total > limit:
            on_flood()
            return tail, True
        tail = (tail + chunk)[-keep:]


def _text(data: bytes, limit: int = DETAIL_MAX_CHARS) -> str:
    return data.decode("utf-8", errors="replace")[:limit]


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class LiumdExecClient:
    """One `liumd run` per call on the pipeline's SSH connection."""

    def __init__(self, keypair, *, timeout_s: float):
        self.keypair = keypair
        self.timeout_s = timeout_s

    async def run(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdAnswer | LiumdRefusal:
        signed = sign_intent(intent, self.keypair)
        started = time.perf_counter()
        try:
            finished = await asyncio.wait_for(self._exchange(ssh, signed), self.timeout_s)
        except TimeoutError:
            raise LiumdUnavailable("timeout", f"no exit status within {self.timeout_s}s")
        round_trip_ms = int((time.perf_counter() - started) * 1000)
        return self._interpret(finished, intent, round_trip_ms)

    async def _exchange(
        self,
        ssh: asyncssh.SSHClientConnection,
        signed: dict[str, Any],
        command: str | None = None,
    ) -> _Finished:
        try:
            # env={} and send_env=[] override whatever the connection's options would send;
            # () would mean "the connection's defaults".
            process = await ssh.create_process(
                command or liumd_command(),
                env={},
                send_env=[],
                request_pty=False,
                encoding=None,
            )
        except asyncssh.ChannelOpenError as exc:
            raise LiumdUnavailable("not_supported", f"exec channel refused: {exc.reason}")
        except (asyncssh.Error, OSError) as exc:
            raise LiumdUnavailable("transport", f"{type(exc).__name__}: {exc}")
        try:
            try:
                process.stdin.write(json.dumps(signed).encode())
                process.stdin.write_eof()
            except BrokenPipeError:
                # The command exited before reading the intent (126/127: no liumd); its exit
                # status and stderr below say why.
                pass
            stderr_task = asyncio.ensure_future(
                _drain_tail(process.stderr, STDERR_TAIL_BYTES, MAX_STDERR_BYTES, process.close)
            )
            try:
                stdout, oversized = await _read_capped(process.stdout, MAX_ANSWER_BYTES)
                if oversized:
                    return _Finished(None, stdout, True, b"")
                await process.wait_closed()
                stderr_tail, flood = await stderr_task
            finally:
                stderr_task.cancel()
            return _Finished(process.exit_status, stdout, False, stderr_tail, flood)
        except (asyncssh.Error, OSError, BrokenPipeError) as exc:
            raise LiumdUnavailable("transport", f"{type(exc).__name__}: {exc}")
        finally:
            # Closing the channel on every way out: an oversized or timed-out answer must not keep
            # it (or the remote process's stdout) open.
            process.close()

    @staticmethod
    def _interpret(
        finished: _Finished, intent: dict[str, Any], round_trip_ms: int
    ) -> LiumdAnswer | LiumdRefusal:
        if finished.oversized:
            raise LiumdUnavailable("malformed", f"answer longer than {MAX_ANSWER_BYTES} bytes")
        if finished.stderr_flood:
            raise LiumdUnavailable("malformed", f"stderr longer than {MAX_STDERR_BYTES} bytes")
        status = finished.exit_status
        if status is None:
            raise LiumdUnavailable("transport", "channel closed without an exit status")
        if status in NOT_SUPPORTED_EXITS:
            raise LiumdUnavailable("not_supported", f"exit {status}: no liumd on this host")
        if status == 0:
            try:
                raw = json.loads(finished.stdout)
            except ValueError:
                raise LiumdUnavailable("malformed", "answer is not JSON")
            return parse_answer(raw, intent=intent, round_trip_ms=round_trip_ms)
        if status in REFUSAL_ERRORS_BY_EXIT:
            try:
                doc = json.loads(finished.stdout)
            except ValueError:
                raise LiumdUnavailable("malformed", f"exit {status}: refusal is not JSON")
            if not isinstance(doc, dict):
                raise LiumdUnavailable("malformed", f"exit {status}: refusal is not an object")
            error = doc.get("error")
            detail = doc.get("detail")
            return LiumdRefusal(
                exit_status=status,
                error=error if error in REFUSAL_ERRORS_BY_EXIT[status] else "unexpected_error",
                detail=detail[:DETAIL_MAX_CHARS] if isinstance(detail, str) else "",
                echoed=(
                    doc.get("nonce") == intent["nonce"]
                    and doc.get("executor_uuid") == intent["executor_uuid"]
                ),
                round_trip_ms=round_trip_ms,
            )
        raise LiumdUnavailable("unexpected_exit", f"exit {status}: {_text(finished.stderr_tail)}")


class LiumdCollectClient(LiumdExecClient):
    """One `liumd collect <domain>` per call on the pipeline's SSH connection.

    Same channel and reading bounds as `liumd run`; a host without liumd is `not_supported` and
    the caller keeps the SSH path. Only a document with this intent's nonce, executor and domain
    is accepted as an answer.
    """

    async def collect_host(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdCollectSnapshot | LiumdRefusal:
        return await self._collect(ssh, intent, COLLECT_DOMAIN_HOST)

    async def collect_gpu_health(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdGpuHealthSnapshot | LiumdRefusal:
        answer = await self._collect(ssh, intent, COLLECT_DOMAIN_GPU_HEALTH)
        if isinstance(answer, LiumdRefusal):
            return answer
        return LiumdGpuHealthSnapshot(**vars(answer))

    async def collect_docker(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdCollectSnapshot | LiumdRefusal:
        return await self._collect(ssh, intent, COLLECT_DOMAIN_DOCKER)

    async def collect_network(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdNetworkSnapshot | LiumdRefusal:
        return await self._collect(ssh, intent, COLLECT_DOMAIN_NETWORK)

    async def collect_rentals(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdRentalsSnapshot | LiumdRefusal:
        return await self._collect(ssh, intent, COLLECT_DOMAIN_RENTALS)

    async def collect_security(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any]
    ) -> LiumdSecuritySnapshot | LiumdRefusal:
        return await self._collect(ssh, intent, COLLECT_DOMAIN_SECURITY)

    async def _collect(
        self, ssh: asyncssh.SSHClientConnection, intent: dict[str, Any], domain: str
    ) -> LiumdCollectSnapshot | LiumdRefusal:
        signed = sign_intent(intent, self.keypair)
        started = time.perf_counter()
        try:
            finished = await asyncio.wait_for(
                self._exchange(ssh, signed, collect_command(domain)), self.timeout_s
            )
        except TimeoutError:
            raise LiumdUnavailable("timeout", f"no exit status within {self.timeout_s}s")
        round_trip_ms = int((time.perf_counter() - started) * 1000)
        return self._interpret_collect(finished, intent, round_trip_ms, domain)

    @staticmethod
    def _interpret_collect(
        finished: _Finished,
        intent: dict[str, Any],
        round_trip_ms: int,
        domain: str = COLLECT_DOMAIN_HOST,
    ) -> LiumdCollectSnapshot | LiumdRefusal:
        if finished.oversized:
            raise LiumdUnavailable("malformed", f"answer longer than {MAX_ANSWER_BYTES} bytes")
        if finished.stderr_flood:
            raise LiumdUnavailable("malformed", f"stderr longer than {MAX_STDERR_BYTES} bytes")
        status = finished.exit_status
        if status is None:
            raise LiumdUnavailable("transport", "channel closed without an exit status")
        if status in NOT_SUPPORTED_EXITS:
            raise LiumdUnavailable("not_supported", f"exit {status}: no liumd on this host")
        if status == 0:
            try:
                doc = json.loads(finished.stdout)
            except ValueError:
                raise LiumdUnavailable("malformed", "answer is not JSON")
            if not isinstance(doc, dict):
                raise LiumdUnavailable("malformed", "answer is not an object")
            if doc.get("schema") != COLLECT_SCHEMA:
                raise LiumdUnavailable("malformed", "answer is not a collect document")
            if doc.get("nonce") != intent.get("nonce") or doc.get("executor_uuid") != intent.get(
                "executor_uuid"
            ):
                raise LiumdUnavailable("malformed", "answer does not echo this intent")
            if doc.get("domain") != domain:
                raise LiumdUnavailable("malformed", "answer is for another collection domain")
            snapshot = doc.get("snapshot")
            if not isinstance(snapshot, dict):
                raise LiumdUnavailable("malformed", "answer carries no snapshot object")
            return LiumdCollectSnapshot(
                nonce=str(doc.get("nonce")),
                executor_uuid=str(doc.get("executor_uuid")),
                collected_at=_int(doc.get("collected_at")),
                elapsed_ms=_int(doc.get("elapsed_ms")),
                snapshot=snapshot,
                build_sha=doc.get("build_sha") if isinstance(doc.get("build_sha"), str) else "",
                round_trip_ms=round_trip_ms,
            )
        if status in REFUSAL_ERRORS_BY_EXIT:
            try:
                doc = json.loads(finished.stdout)
            except ValueError:
                raise LiumdUnavailable("malformed", f"exit {status}: refusal is not JSON")
            if not isinstance(doc, dict):
                raise LiumdUnavailable("malformed", f"exit {status}: refusal is not an object")
            error = doc.get("error")
            detail = doc.get("detail")
            return LiumdRefusal(
                exit_status=status,
                error=error if error in REFUSAL_ERRORS_BY_EXIT[status] else "unexpected_error",
                detail=detail[:DETAIL_MAX_CHARS] if isinstance(detail, str) else "",
                echoed=(
                    doc.get("nonce") == intent["nonce"]
                    and doc.get("executor_uuid") == intent["executor_uuid"]
                ),
                round_trip_ms=round_trip_ms,
            )
        raise LiumdUnavailable("unexpected_exit", f"exit {status}: {_text(finished.stderr_tail)}")
