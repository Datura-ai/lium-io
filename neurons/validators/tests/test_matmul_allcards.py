"""DAH-2671 item 3 — full-matmul-all-cards work-proof.

RED→GREEN: before this change the work-proof ran ONE process with no device selection, so cards
1..N-1 were never touched and a 1-GPU host advertising 8 passed. Now every claimed card gets its
own challenge, pinned with CUDA_VISIBLE_DEVICES=<card UUID>, timed in aggregate on the validator:
  - a 1-real-card host under an 8-GPU claim fails device selection → fails under enforcement;
  - a claimed card CUDA cannot see exits 0 with `UUID:  None` → that card fails (no exit-status pass);
  - an honest 8-card host passes;
  - an aggregate wall-clock over threshold fails under enforcement, only emits under shadow;
  - a single-card (legacy) executor is never judged by the all-cards path (probe returns None);
  - a multi-card claim the probe cannot run (unsized model, no details, our cipher) fails closed.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import services.matrix_validation_service as mvs


@pytest.fixture(autouse=True)
def _enforced(monkeypatch):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)


@pytest.fixture
def svc(monkeypatch):
    """Real ValidationService with a fully mocked native wrapper (no .so on the test host)."""
    wrapper = MagicMock(name="DMCompVerifyWrapper")
    wrapper.DMCompVerify_new.return_value = "ptr"
    wrapper.getCipherText.return_value = "deadbeef"
    monkeypatch.setattr(mvs, "DMCompVerifyWrapper", lambda *a, **k: wrapper)
    service = mvs.ValidationService()
    real_evaluate = service.evaluate_matmul_output

    def evaluate(challenge, *, stdout, stderr=""):
        # a real card's right answer to its own challenge; anything else is judged for real
        if stdout == ANSWER:
            return mvs.ValidationResult(success=True, sealed=True)
        return real_evaluate(challenge, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(service, "evaluate_matmul_output", evaluate)
    return service


ANSWER = "RIGHT_ANSWER"


def _executor():
    return SimpleNamespace(root_dir="/root/app", python_path="/usr/bin/python")


def _spec(count, model="NVIDIA H100 80GB HBM3"):
    return {
        "gpu": {
            "count": count,
            "details": [
                {"name": model, "uuid": f"GPU-{i}", "capacity": 81920} for i in range(count)
            ],
        }
    }


def _card_index(cmd: str) -> int:
    # each card is pinned by its UUID (GPU-<i> in _spec), or by its index when it has none
    pin = cmd.split("CUDA_VISIBLE_DEVICES=")[1].split(" ")[0]
    return int(pin.removeprefix("GPU-"))


def _ssh(real_cards: int):
    # a host with `real_cards` genuine GPUs: indices past that fail device selection (invalid ordinal)
    async def run(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            if _card_index(cmd) < real_cards:
                return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")
            return SimpleNamespace(exit_status=1, stdout="", stderr="invalid device ordinal")
        # single-card fallback path (no device prefix) — benign output.
        return SimpleNamespace(exit_status=0, stdout="UUID: x", stderr="")

    return SimpleNamespace(run=run)


@pytest.mark.asyncio
async def test_spoof_one_card_under_eight_claim_fails_under_enforcement(svc, monkeypatch):
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh(real_cards=1),
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
