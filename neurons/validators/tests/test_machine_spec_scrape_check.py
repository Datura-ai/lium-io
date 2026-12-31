import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from neurons.validators.src.services.task.checks.machine_spec_scrape import (
    _normalize_gpu_details,
    scrape_gpu_details,
)
from neurons.validators.src.services.task.runner import SSHCommandResult
from neurons.validators.src.services.task import liumd_facts
from services.executor_api_client import LiumdAnswer, LiumdUnavailable
from tests.helpers import build_state



def make_command_result(
    success: bool,
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
    command: str = "test command",
    duration_ms: int = 100,
    error_type: str | None = None,
) -> SSHCommandResult:
    """A mock SSH result; `error_type` names why no exit status came back."""
    return SSHCommandResult(
        command=command,
        command_id="cmd-123",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration_ms,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
        success=success,
        error_type=error_type,
    )


@dataclass(frozen=True)
class RunCall:
    command: str
    timeout: int
    retryable: bool
    stdin_text: str | None


class DummySSHCommandRunner:
    def __init__(
        self,
        *,
        result: SSHCommandResult | None = None,
        results: list[SSHCommandResult] | None = None,
    ):
        self.results = results or [result]
        self.calls: list[RunCall] = []

    @property
    def called_with(self) -> RunCall | None:
        return self.calls[-1] if self.calls else None

    async def run(
        self,
        command: str,
        timeout: int = 300,
        retryable: bool = False,
        stdin_text: str | None = None,
    ) -> SSHCommandResult:
        self.calls.append(RunCall(command, timeout, retryable, stdin_text))
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]


@pytest.mark.parametrize("nvml_name", ["NVIDIA A10", "NVIDIA A10G"])
def test_normalize_gpu_details_canonicalizes_a10_alias(nvml_name):
    assert _normalize_gpu_details(
        [{"name": nvml_name, "uuid": "GPU-abc123"}]
    ) == [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]


def _answer(gpu):
    return LiumdAnswer(
        nonce="nonce",
        executor_uuid="executor-123",
        executor_version="liumd/0.1.0",
        elapsed_ms=10,
        deadline_hit=False,
        steps={},
        round_trip_ms=20,
        specs={"gpu": gpu},
    )


async def _raises():
    raise RuntimeError("read bug")


async def _hangs():
    await asyncio.sleep(5)


async def _answers(outcome):
    return outcome


@pytest.mark.parametrize(
    "read,expected",
    [
        # DAH-6469: the cards' rows, normalised as the check stores them
        (
            lambda: _answers(_answer({"count": 1, "details": [{"name": "NVIDIA A10", "uuid": "GPU-abc123"}]})),
            [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}],
        ),
        (lambda: _answers(_answer(None)), []),
        (lambda: _answers(LiumdUnavailable("not_supported", "exit 127")), []),
        (_raises, []),
        (_hangs, []),
        (None, []),
    ],
    ids=["cards", "no-gpu-block", "unavailable", "error", "timeout", "not-started"],
)
@pytest.mark.asyncio
async def test_scrape_gpu_details_reads_liumd_and_leaves_the_state_alone(
    monkeypatch, context_factory, read, expected
):
    monkeypatch.setattr(liumd_facts, "start_liumd_facts", lambda ctx: read and asyncio.ensure_future(read()))
    ctx = context_factory(state=build_state(gpu_details=[{"uuid": "GPU-before"}]))

    assert await scrape_gpu_details(ctx, 0.2) == expected
    assert ctx.state.gpu_details == [{"uuid": "GPU-before"}]
