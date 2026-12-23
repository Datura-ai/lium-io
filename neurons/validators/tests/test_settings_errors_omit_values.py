"""A settings validation error at startup names the failing field and never repeats the input value."""


import pytest
from pydantic import ValidationError

from core.config import Settings

MARKER = "q7x-settings-marker-4f1c"


def _startup_error(monkeypatch: pytest.MonkeyPatch, **env: str) -> str:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)
    return str(exc.value)


def test_type_error_names_the_field_and_omits_the_value(monkeypatch: pytest.MonkeyPatch):
    text = _startup_error(monkeypatch, BITTENSOR_NETUID=f"not-a-number-{MARKER}")

    assert "BITTENSOR_NETUID" in text
    assert MARKER not in text
    assert "input_value" not in text


@pytest.mark.parametrize(
    "ref",
    [
        "daturaai/compute-subnet-executor",  # no tag: no digest to read, the check would skip every cycle
        "daturaai/compute-subnet-executor:",
        "daturaai/compute-subnet-executor@sha256:" + "0" * 64,
        "registry.example.com:5000/daturaai/compute-subnet-executor:latest",
    ],
)
def test_an_executor_image_ref_without_a_readable_tag_fails_startup(monkeypatch: pytest.MonkeyPatch, ref: str):
    assert "EXECUTOR_IMAGE_REF" in _startup_error(monkeypatch, EXECUTOR_IMAGE_REF=ref)


@pytest.mark.parametrize(
    "ref", ["daturaai/compute-subnet-executor:latest", "daturaai/compute-subnet-executor-dev:dev", "executor:v1.2"]
)
def test_a_tagged_docker_hub_executor_image_ref_is_accepted(monkeypatch: pytest.MonkeyPatch, ref: str):
    monkeypatch.setenv("EXECUTOR_IMAGE_REF", ref)

    assert Settings(_env_file=None).EXECUTOR_IMAGE_REF == ref


