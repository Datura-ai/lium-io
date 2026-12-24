"""G18: a seal-aware verifier that gets no sealed blob fails a matching plaintext answer.

The plaintext is printed by the executor's own wrapper, so a matching answer is logged and failed.
A sealed answer, or a probe that never answered (out of memory), is judged as before.
"""

import json
import logging
from unittest.mock import MagicMock

from services import matrix_validation_service as mvs

SPECS = {"gpu": {"count": 1, "details": [{"uuid": "GPU-1", "name": "H100", "capacity": 81559}]}}


def matmul_service(monkeypatch, *, sealed: str | None = "challenge") -> mvs.ValidationService:
    """A ValidationService over a fake libdmcompverify: the challenge cipher is `deadbeef`."""
    wrapper = MagicMock(name="DMCompVerifyWrapper")
    wrapper.DMCompVerify_new.return_value = "ptr"
    wrapper.getCipherText.return_value = "deadbeef"
    wrapper._has_sealed = True
    last_uuid: list[str] = []
    wrapper.generateChallenge.side_effect = lambda ptr, seed, info, uuid: last_uuid.append(uuid)

    def unseal(ptr, blob):
        if sealed is None:
            return ""
        proven = last_uuid[-1] if sealed == "challenge" else sealed
        return json.dumps({"uuid": proven, "metrics": {"tflops": 42.0}})

    wrapper.unsealResult.side_effect = unseal
    monkeypatch.setattr(mvs, "DMCompVerifyWrapper", lambda *_a, **_kw: wrapper)
    return mvs.ValidationService()


def _unsealed_stdout(uuid: str) -> str:
    return (
        "UUID:  "
        + uuid
        + "\nRESULT_JSON: "
        + json.dumps({"uuid": uuid, "metrics": {"tflops": 9999.0}})
    )


def _unsealed_logs(caplog) -> list[logging.LogRecord]:
    return [record for record in caplog.records if "MATMUL_RESULT_UNSEALED" in record.getMessage()]


def test_unsealed_answer_is_logged_and_fails(monkeypatch, caplog):
    validation = matmul_service(monkeypatch)
    challenge = validation.prepare_matmul_challenge(SPECS, {}, vram_budget_mb=8192)

    with caplog.at_level(logging.WARNING, logger=mvs.logger.name):
        result = validation.evaluate_matmul_output(
            challenge, stdout=_unsealed_stdout(challenge.params.uuid)
        )
    challenge.close()

    assert result.success is False
    assert result.metrics is None
    assert len(_unsealed_logs(caplog)) == 1
