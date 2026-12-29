import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest

from neurons.validators.src.services.task.checks.machine_spec_scrape import (
    _normalize_gpu_details,
    scrape_gpu_details,
)
from neurons.validators.src.services.task.runner import SSHCommandResult
from services.executor_payload import EXECUTOR_PYTHON
from tests.helpers import (
    FERNET_TOKEN,
    build_context_config,
    build_services,
    build_state,
)

RAW_SPECS = {"gpu": {"count": 1, "details": [{"name": "NVIDIA A10", "uuid": "GPU-abc123"}]}}
UNREADABLE_TOKEN = "gAAAAABnot-ours"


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


class DummySSHService:
    def __init__(self, *, decrypted_data: dict[str, Any], valid_payload: str | None = None):
        self.decrypted_data = decrypted_data
        self.valid_payload = valid_payload
        self.decrypt_called_with: dict | None = None
        self.decrypt_call_count = 0

    def decrypt_payload(self, encrypt_key: str, payload: str) -> str:
        self.decrypt_call_count += 1
        self.decrypt_called_with = {
            "encrypt_key": encrypt_key,
            "payload": payload,
        }
        if self.valid_payload is not None and payload != self.valid_payload:
            raise ValueError("Invalid token")
        return json.dumps(self.decrypted_data)


@pytest.mark.parametrize("nvml_name", ["NVIDIA A10", "NVIDIA A10G"])
def test_normalize_gpu_details_canonicalizes_a10_alias(nvml_name):
    assert _normalize_gpu_details(
        [{"name": nvml_name, "uuid": "GPU-abc123"}]
    ) == [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout,expected",
    [
        # DAH-6469: the cards' rows, normalised as the check stores them
        (FERNET_TOKEN, [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]),
        # a reading only counts from a payload this validator can decrypt
        ("GPU-abc123 99 % 1980 MHz", []),
    ],
)
async def test_scrape_gpu_details_reads_the_encrypted_scrape_and_leaves_the_state_alone(
    context_factory, stdout, expected
):
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=stdout))
    ctx = context_factory(
        services=build_services(ssh=DummySSHService(decrypted_data=RAW_SPECS, valid_payload=FERNET_TOKEN)),
        config=build_context_config(machine_scrape_source="print('scrape')"),
        state=build_state(gpu_details=[{"uuid": "GPU-before"}]),
        runner=runner,
        encrypt_key="test-encrypt-key",
    )

    rows = await scrape_gpu_details(ctx, 120)

    assert rows == expected
    assert runner.called_with.command == f"{EXECUTOR_PYTHON} -I -"
    assert runner.called_with.timeout == 120
    assert ctx.state.gpu_details == [{"uuid": "GPU-before"}]


@pytest.mark.asyncio
async def test_scrape_gpu_details_tries_only_token_shaped_lines_on_a_spammed_stdout(context_factory):
    # The miner decides how many lines land in front of the payload, and every decrypt runs on the
    # event loop shared with the rest of the cycle, so only token-shaped lines are tried.
    ssh_service = DummySSHService(decrypted_data=RAW_SPECS, valid_payload=FERNET_TOKEN)
    noise = "\n".join(f"chatter {i}" for i in range(10_000))
    runner = DummySSHCommandRunner(
        result=make_command_result(success=True, stdout=f"{noise}\n{FERNET_TOKEN}")
    )
    ctx = context_factory(
        services=build_services(ssh=ssh_service),
        config=build_context_config(machine_scrape_source="print('scrape')"),
        state=build_state(),
        runner=runner,
        encrypt_key="test-encrypt-key",
    )

    rows = await scrape_gpu_details(ctx, 120)

    assert rows == [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]
    assert ssh_service.decrypt_call_count == 1


@pytest.mark.asyncio
async def test_scrape_gpu_details_reads_a_token_longer_than_the_search_window(context_factory):
    # A byte-wise cut of the tail lands inside a big payload and takes its `gAAAAA` prefix with
    # it, after which no reader recognises the line. Whole lines are searched instead.
    long_token = FERNET_TOKEN + "x" * (400 * 1024)
    ssh_service = DummySSHService(decrypted_data=RAW_SPECS, valid_payload=long_token)
    runner = DummySSHCommandRunner(
        result=make_command_result(success=True, stdout=f"chatter\n{long_token}")
    )
    ctx = context_factory(
        services=build_services(ssh=ssh_service),
        config=build_context_config(machine_scrape_source="print('scrape')"),
        state=build_state(),
        runner=runner,
        encrypt_key="test-encrypt-key",
    )

    rows = await scrape_gpu_details(ctx, 120)

    assert rows == [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]
    assert ssh_service.decrypt_call_count == 1


@pytest.mark.asyncio
async def test_scrape_gpu_details_reverses_the_provider_key_mapping(context_factory):
    from services.file_encrypt_service import FileEncryptService

    all_keys, _ = FileEncryptService(ssh_service=None).generate_key_mappings()
    payload = {
        "gpu": {
            all_keys["gpu_count"]: 1,
            all_keys["gpu_details"]: [
                {all_keys["gpu.name"]: "NVIDIA A10", all_keys["gpu.uuid"]: "GPU-abc123"}
            ],
        }
    }
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))
    ctx = context_factory(
        services=build_services(ssh=DummySSHService(decrypted_data=payload, valid_payload=FERNET_TOKEN)),
        config=build_context_config(machine_scrape_source="print('scrape')", obfuscation_keys=all_keys),
        state=build_state(),
        runner=runner,
        encrypt_key="test-encrypt-key",
    )

    rows = await scrape_gpu_details(ctx, 120)

    assert rows == [{"name": "NVIDIA A10 Tensor Core GPU", "uuid": "GPU-abc123"}]
