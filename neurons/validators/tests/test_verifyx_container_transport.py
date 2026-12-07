"""The probe's container transport: the command, the library hash, and when it is used at all."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from services.task.checks import verifyx as module
from services.task.checks.verifyx import _in_container
from services.verifyx_validation_service import container_command, container_hash_command
from tests.helpers import build_state, make_context


def test_the_container_command_runs_the_executor_on_the_rentals_bridge():
    cmd = container_command("python:3.12-slim", "/root/app/abc", 42, "deadbeef")
    assert "net=lium-rentals" in cmd and "net=bridge" in cmd
    assert "--gpus all" in cmd
    assert "-v /usr/lib/libverifyx.so:/usr/lib/libverifyx.so:ro" in cmd
    assert "-v /root/app/abc:/src:ro" in cmd
    assert "--seed 42" in cmd and "--cipher_text deadbeef" in cmd
    assert "find /src -name verifyx_executor.py" in cmd


def test_the_library_is_hashed_from_inside_the_same_image():
    cmd = container_hash_command("python:3.12-slim")
    assert "--entrypoint sha256sum" in cmd
    assert "/usr/lib/libverifyx.so" in cmd
    assert "python:3.12-slim" in cmd


def _ctx(remote_dir="/root/app/abc"):
    return make_context(state=build_state(specs={}, remote_dir=remote_dir))


def test_the_container_path_is_off_by_default():
    assert _in_container(_ctx()) is False


def test_it_runs_in_a_container_only_with_a_run_dir_and_no_pod():
    fake = SimpleNamespace(VERIFYX_IN_CONTAINER=True)
    with patch.object(module, "settings", fake):
        assert _in_container(_ctx()) is True
        assert _in_container(_ctx(remote_dir=None)) is False
