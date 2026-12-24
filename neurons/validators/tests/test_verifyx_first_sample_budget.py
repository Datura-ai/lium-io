"""DAH-5933: VerifyX's first sample gets only the task time the checks after it can spare (its 600 s cap once
starved the rental check, ad2382f9). Too little time, or a cut by that budget, is VERIFYX_NO_TASK_TIME: the
validator's budget, not the node, decided it. An express recheck's earlier deadline counts as the task's."""

import asyncio
import time

import pytest
from neurons.validators.src.services.task.checks import verifyx as verifyx_check
from neurons.validators.src.services.task.checks.verifyx import (
    COLD_RETRY_MARGIN_SECONDS,
    VerifyXCheck,
)
from neurons.validators.src.services.verifyx_validation_service import (
    VERIFYX_COMMAND_TIMEOUT_SECONDS,
)
from protocol.vc_protocol.compute_requests import NetworkEMA, RentedExecutorsResponse

from tests.helpers import build_context_config, build_services, build_state


# Mock VerifyX response matching the real VerifyXResponse
class MockVerifyXResponse:
    def __init__(
        self,
        data: dict | None = None,
        error: str | None = None,
        diagnostics: dict | None = None,
    ):
        self.data = data
        self.error = error
        self.diagnostics = diagnostics


EXECUTOR = "executor-123"  # tests.helpers.default_executor().uuid


def _probe(download: float | None, *, success: bool = True, upload: float | None = 40.0) -> MockVerifyXResponse:
    network = {} if download is None else {"download_speed": download, "upload_speed": upload}
    return MockVerifyXResponse(
        # a disk reading that clears the floor, as an adopted retry's is judged again (DiskSpaceCheck)
        data={
            "success": success,
            "ram": {"total": 64},
            "hard_disk": {"total": 1000, "utilization": 50.0, "free": 500 * 1024 * 1024},
            "network": network,
        },
    )


def _known(download: float) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={},
        banned_guids=[],
        network_ema={EXECUTOR: NetworkEMA(ema_verifyx_download_speed=download, ema_verifyx_upload_speed=50.0)},
    )


def _ctx(context_factory, service, rented_data):
    return context_factory(
        services=build_services(verifyx=service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 1}}, rented_data=rented_data),
    )


def _left(monkeypatch, seconds):
    monkeypatch.setattr(verifyx_check, "task_seconds_left", lambda ctx: seconds)


def _preflight_passes(
    monkeypatch,
    service,
    module,
    *,
    preflight_s: float = 0.0,
    exit_status: int = 0,
    stderr: str | None = None,
    run_s: float = 0.0,
):
    from types import SimpleNamespace

    # the remote run takes `run_s` on the service's clock
    ran = [0.0]
    real = time.monotonic
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: real() + ran[0]))

    async def arch(shell):
        await asyncio.sleep(preflight_s)
        return "x86_64"

    async def checksum(shell, lib_name):
        return "same"

    monkeypatch.setattr(module, "executor_arch", arch)
    monkeypatch.setattr(module, "sha256_from_executor", checksum)
    monkeypatch.setattr(service, "gated_lib_name", lambda: "lib")
    monkeypatch.setattr(service, "lib_sha256", lambda source: "same")
    monkeypatch.setattr(service, "prepare_verifyx_challenge", lambda *a, **k: SimpleNamespace(log_extra={}))
    monkeypatch.setattr(service, "evaluate_verifyx_capture", lambda challenge, capture, extra: capture)
    commands = []

    async def ssh(shell, command):
        commands.append(command)
        ran[0] += run_s
        return module.SSHCapture(stdout="captured", stderr=stderr, exit_status=exit_status)

    monkeypatch.setattr(service, "_run_ssh_command", ssh)
    monkeypatch.setattr(service, "_verifyx_command", lambda *a: f"timeout -k 10 {a[5]} run &")
    return commands


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "left,run_s",
    [(250, 10), (VERIFYX_COMMAND_TIMEOUT_SECONDS + 100, VERIFYX_COMMAND_TIMEOUT_SECONDS)],
    ids=["marker-before-the-deadline", "marker-at-the-cap"],
)
async def test_a_node_written_deadline_marker_never_turns_a_failing_check_into_a_carried_pass(
    context_factory, monkeypatch, left, run_s
):
    # the run's output is the node's: only the validator's own clock and budget may make a failing run a cut, which
    # the rollout would carry (NO_TASK_TIME_REASONS); a marker the validator's deadline did not cause is judged
    from neurons.validators.src.services import verifyx_validation_service as module
    from neurons.validators.src.services.task.messages import NO_TASK_TIME_REASONS

    service = module.VerifyXValidationService.__new__(module.VerifyXValidationService)
    _preflight_passes(
        monkeypatch, service, module, exit_status=1, stderr=f"{module.VERIFYX_DEADLINE_MARKER}\n", run_s=run_s
    )
    monkeypatch.setattr(
        service, "evaluate_verifyx_capture", lambda challenge, capture, extra: module.VerifyXResponse(error="rejected")
    )
    _left(monkeypatch, COLD_RETRY_MARGIN_SECONDS + left)

    result = await VerifyXCheck().run(_ctx(context_factory, service, _known(500.0)))

    assert result.passed is False
    assert result.event.reason_code not in NO_TASK_TIME_REASONS
