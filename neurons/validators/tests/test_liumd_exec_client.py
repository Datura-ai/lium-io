"""`LiumdExecClient`'s exit-status mapping, bounds and exec request,
against a scripted asyncssh process."""

from __future__ import annotations

import asyncio
import json

import asyncssh
import bittensor
import pytest
from datura.requests.validator_requests import VerifyXStep
from services.executor_payload import PULL_NOT_ENDED
from services.liumd_exec_client import (
    MAX_STDERR_BYTES,
    REFUSAL_ERRORS_BY_EXIT,
    LiumdExecClient,
    LiumdRefusal,
    liumd_command,
)
from services.executor_api_client import (
    MAX_ANSWER_BYTES,
    SCHEMA,
    LiumdAnswer,
    LiumdUnavailable,
    build_intent,
)


class _Reader:
    def __init__(self, data: bytes, *, hang: bool = False):
        self.data = data
        self.hang = hang
        self.reads = 0

    async def read(self, n: int) -> bytes:
        self.reads += 1
        if not self.data:
            if self.hang:
                await asyncio.Event().wait()
            return b""
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk


class _Writer:
    def __init__(self):
        self.data = b""
        self.eof = False

    def write(self, data: bytes) -> None:
        self.data += data

    def write_eof(self) -> None:
        self.eof = True


class FakeProcess:
    def __init__(self, stdout: bytes, exit_status: int | None, *, stderr=b"", hang=False):
        self.stdin = _Writer()
        self.stdout = _Reader(stdout, hang=hang)
        self.stderr = _Reader(stderr)
        self.exit_status = exit_status
        self.closed = False

    async def wait_closed(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(self, process: FakeProcess | None = None, *, raises: Exception | None = None):
        self.process = process
        self.raises = raises
        self.calls: list[tuple[str, dict]] = []

    async def create_process(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.process


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//LiumdClientTest")


@pytest.fixture
def intent():
    return build_intent(
        executor_uuid="exec-1",
        miner_hotkey="5Miner",
        matmul=None,
        verifyx=VerifyXStep(seed=5, cipher_text="vx"),
        parallel_gpu=False,
        deadline_s=60,
    )


def _answer(intent) -> bytes:
    return json.dumps(
        {
            "schema": SCHEMA,
            "nonce": intent["nonce"],
            "executor_uuid": intent["executor_uuid"],
            "executor_version": "liumd/0.1.0",
            "elapsed_ms": 12,
            "deadline_hit": False,
            "steps": {"verifyx": {"status": "ok", "ms": 10, "stdout": "vx-ok", "exit_status": 0}},
        }
    ).encode()


def _refusal(intent, error: str, *, echo: bool = True) -> bytes:
    doc = {"schema": SCHEMA, "error": error, "detail": "why " * 200}
    if echo:
        doc.update(nonce=intent["nonce"], executor_uuid=intent["executor_uuid"])
    return json.dumps(doc).encode()


async def _run(keypair, intent, conn, timeout_s=5):
    return await LiumdExecClient(keypair, timeout_s=timeout_s).run(conn, intent)


@pytest.mark.asyncio
async def test_exit_0_is_the_verify_result_through_parse_answer(keypair, intent):
    process = FakeProcess(_answer(intent), 0, stderr=b"liumd run: admitted\n")
    conn = FakeConnection(process)

    answer = await _run(keypair, intent, conn)

    assert isinstance(answer, LiumdAnswer)
    assert answer.executor_version == "liumd/0.1.0"
    assert answer.step("verifyx").stdout == "vx-ok"
    sent = json.loads(process.stdin.data)
    assert sent["nonce"] == intent["nonce"] and sent["signature"].startswith("0x")
    assert process.stdin.eof and process.closed


@pytest.mark.asyncio
async def test_the_exec_request_is_the_command_alone(keypair, intent):
    conn = FakeConnection(FakeProcess(_answer(intent), 0))

    await _run(keypair, intent, conn)

    [(command, kwargs)] = conn.calls
    assert command == liumd_command() and command.endswith('exec "$b" run')
    # {} and [] replace the connection's defaults; () would inherit them.
    assert kwargs["env"] == {} and kwargs["send_env"] == []
    assert kwargs["request_pty"] is False
    assert "LIUMD_MINER_HOTKEY" not in json.dumps(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exit_status,error",
    [(s, e) for s, errors in sorted(REFUSAL_ERRORS_BY_EXIT.items()) for e in sorted(errors)],
)
async def test_exits_2_4_5_6_are_the_refusal_document(keypair, intent, exit_status, error):
    conn = FakeConnection(FakeProcess(_refusal(intent, error), exit_status))

    refusal = await _run(keypair, intent, conn)

    assert isinstance(refusal, LiumdRefusal)
    assert (refusal.exit_status, refusal.error, refusal.echoed) == (exit_status, error, True)
    assert len(refusal.detail) == 300


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "doc,exit_status,expected",
    [
        ({"error": "busy"}, 4, "unexpected_error"),
        ({"nonce": "other"}, 5, "busy"),
        ({"executor_uuid": "other"}, 5, "busy"),
    ],
    ids=["code-outside-its-exit", "other-nonce", "other-executor"],
)
async def test_a_refusal_not_for_this_intent_is_not_echoed(
    keypair, intent, doc, exit_status, expected
):
    echo = "error" in doc  # an unechoed document carries no nonce at all
    body = {**json.loads(_refusal(intent, "busy", echo=not echo)), **doc}
    conn = FakeConnection(FakeProcess(json.dumps(body).encode(), exit_status))

    refusal = await _run(keypair, intent, conn)

    assert (refusal.error, refusal.echoed) == (expected, False)


class _ClosedWriter(_Writer):
    def write(self, data: bytes) -> None:
        raise BrokenPipeError("Channel not open for sending")


@pytest.mark.asyncio
async def test_a_command_that_exits_before_reading_the_intent_keeps_its_exit_status(
    keypair, intent
):
    # Prod 11 Nov: the shell exited at once (no liumd), so writing the intent raised BrokenPipe
    # and the 127 was lost as "transport".
    process = FakeProcess(b"", 127, stderr=b"sh: /usr/local/bin/liumd: not found\n")
    process.stdin = _ClosedWriter()

    with pytest.raises(LiumdUnavailable) as err:
        await _run(keypair, intent, FakeConnection(process))

    assert err.value.reason == "not_supported" and process.closed


def _unavailable_cases(intent):
    return [
        ("malformed", FakeConnection(FakeProcess(b"{not json", 0))),
        ("malformed", FakeConnection(FakeProcess(b"{not json", 2))),
        ("malformed", FakeConnection(FakeProcess(b"[1, 2]", 5))),
        ("not_supported", FakeConnection(FakeProcess(b"", 126, stderr=b"sh: liumd: not found\n"))),
        ("not_supported", FakeConnection(FakeProcess(b"", 127, stderr=b"sh: liumd: not found\n"))),
        ("not_supported", FakeConnection(raises=asyncssh.ChannelOpenError(4, "Session refused"))),
        ("transport", FakeConnection(raises=asyncssh.ConnectionLost("gone"))),
        ("unexpected_exit", FakeConnection(FakeProcess(_answer(intent), 1, stderr=b"panicked\n"))),
        ("transport", FakeConnection(FakeProcess(_answer(intent), None, stderr=b"panicked\n"))),
        ("pull_not_ended", FakeConnection(FakeProcess(b"", PULL_NOT_ENDED))),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", range(10))
async def test_anything_but_an_answer_or_refusal_is_unavailable(keypair, intent, case):
    reason, conn = _unavailable_cases(intent)[case]

    with pytest.raises(LiumdUnavailable) as err:
        await _run(keypair, intent, conn)

    assert err.value.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("over", [0, 1], ids=["exactly-the-cap", "one-byte-over"])
async def test_an_answer_is_read_up_to_the_cap_and_no_further(keypair, intent, over):
    body = _answer(intent)
    padded = body[:-1] + b" " * (MAX_ANSWER_BYTES + over - len(body)) + b"}"
    # Past the cap there is 4 MiB more, behind a stream that then hangs.
    process = FakeProcess(padded + b" " * (1 << 22 if over else 0), 0, hang=bool(over))

    if not over:
        assert isinstance(await _run(keypair, intent, FakeConnection(process)), LiumdAnswer)
        return
    with pytest.raises(LiumdUnavailable) as err:
        await _run(keypair, intent, FakeConnection(process))
    assert err.value.reason == "malformed"
    assert process.closed
    # Read in 64 KiB chunks until one byte past the cap, never the 4 MiB behind it.
    assert process.stdout.reads == MAX_ANSWER_BYTES // (64 * 1024) + 1


@pytest.mark.asyncio
async def test_endless_stderr_is_cut_off_and_closes_the_channel(keypair, intent):
    process = FakeProcess(_answer(intent), 0, stderr=b"x" * (MAX_STDERR_BYTES + 1))

    with pytest.raises(LiumdUnavailable) as err:
        await _run(keypair, intent, FakeConnection(process))

    assert err.value.reason == "malformed"
    assert process.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("hang_at", ["answer", "channel-open"])
async def test_a_host_that_never_answers_times_out_and_closes_the_channel(keypair, intent, hang_at):
    process = FakeProcess(b"", None, hang=True)
    conn = FakeConnection(process)
    if hang_at == "channel-open":

        async def hang(command, **kwargs):
            await asyncio.Event().wait()

        conn.create_process = hang

    with pytest.raises(LiumdUnavailable) as err:
        await asyncio.wait_for(_run(keypair, intent, conn, timeout_s=0.05), 5)

    assert err.value.reason == "timeout"
    assert process.closed == (hang_at == "answer")


@pytest.mark.parametrize(
    ("uid", "user_copy", "run", "target"),
    [
        ("0", False, "SYS", "SYS"),
        ("0", True, "SYS", "SYS"),
        ("1000", False, "SYS", "USER"),
        ("1000", True, "USER", "USER"),
    ],
)
def test_root_uses_the_system_liumd_and_a_non_root_user_its_own_copy(
    tmp_path, monkeypatch, uid, user_copy, run, target
):
    """A non-root SSH user cannot write /usr/local/bin (prod 18 Nov, Permission denied)."""
    import os
    import subprocess

    from services import liumd_exec_client

    system = tmp_path / "sys" / "liumd"
    home = tmp_path / "home"
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "id").write_text(f"#!/bin/sh\necho {uid}\n")
    (stub / "id").chmod(0o755)
    if user_copy:
        (home / ".local" / "bin").mkdir(parents=True)
        (home / ".local" / "bin" / "liumd").write_text("#!/bin/sh\n")
        (home / ".local" / "bin" / "liumd").chmod(0o755)
    monkeypatch.setattr(liumd_exec_client.settings, "LIUMD_BINARY_PATH", str(system))
    out = subprocess.run(
        ["sh", "-c", liumd_exec_client.liumd_paths_sh() + 'echo "$b|$t"'],
        env={"HOME": str(home), "PATH": f"{stub}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    paths = {"SYS": str(system), "USER": str(home / ".local" / "bin" / "liumd")}
    assert out == f"{paths[run]}|{paths[target]}"
