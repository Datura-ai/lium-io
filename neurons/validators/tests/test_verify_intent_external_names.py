import inspect
from pathlib import Path

import pytest
from services import executor_api_client

# An external CI step loads these names; moving or renaming them breaks it.
MODULE = Path(__file__).parents[1] / "src/services/executor_api_client.py"


def test_verify_intent_module_stays_at_its_path():
    assert MODULE.is_file()


@pytest.mark.parametrize(
    "name, args, kwargs",
    [
        (
            "build_intent",
            (),
            dict(
                executor_uuid="u",
                miner_hotkey="h",
                matmul=None,
                verifyx=None,
                parallel_gpu=False,
                deadline_s=1,
            ),
        ),
        ("sign_intent", ({}, object()), {}),
        ("parse_answer", ({},), dict(intent={}, round_trip_ms=0)),
        ("executor_deadline_s", (90,), {}),
    ],
)
def test_verify_intent_functions_take_the_external_call(name, args, kwargs):
    inspect.signature(getattr(executor_api_client, name)).bind(*args, **kwargs)


def test_verify_intent_answer_limits_keep_their_names():
    assert isinstance(executor_api_client.MAX_ANSWER_BYTES, int)
    assert set(executor_api_client.STEP_NAMES) >= {"matmul", "verifyx"}
