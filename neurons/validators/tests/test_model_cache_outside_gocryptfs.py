"""DAH-7461: the model caches of an encrypted /root workspace live in a plain folder inside the volume."""

import os
import subprocess

from services.docker_service import (
    _MODEL_CACHE_DIR,
    _MODEL_CACHE_LINK_SCRIPT,
    _build_gocryptfs_setup_and_mount_script,
    _is_root_user,
)


def _script(path: str) -> str:
    return _build_gocryptfs_setup_and_mount_script(
        path, pad_hex="00", wrapped_hex="00", pad_var="_a", wrapped_var="_b", passfile_path="/dev/shm/x"
    )


def test_every_mount_of_a_root_workspace_makes_the_cache_folders():
    for allow_init in (True, False):
        script = _build_gocryptfs_setup_and_mount_script(
            "/root", pad_hex="00", wrapped_hex="00", pad_var="_a", wrapped_var="_b", passfile_path="/dev/shm/x",
            allow_init=allow_init,
        )
        assert f"mkdir -p {_MODEL_CACHE_DIR}/ollama-models {_MODEL_CACHE_DIR}/hf-hub {_MODEL_CACHE_DIR}/hf-xet" in script


def test_another_workspace_gets_no_cache_folders():
    assert _MODEL_CACHE_DIR not in _script("/workspace")


def _run_links(tmp_path) -> None:
    home, cache = tmp_path / "root", tmp_path / "cache"
    script = _MODEL_CACHE_LINK_SCRIPT.replace(_MODEL_CACHE_DIR, str(cache)).replace("/root/", f"{home}/")
    subprocess.run(["sh", "-c", script], check=True)


def test_the_links_point_into_the_plain_folder(tmp_path):
    (tmp_path / "root").mkdir()

    _run_links(tmp_path)

    assert os.readlink(tmp_path / "root/.ollama/models") == str(tmp_path / "cache/ollama-models")
    assert os.readlink(tmp_path / "root/.cache/huggingface/hub") == str(tmp_path / "cache/hf-hub")
    assert os.readlink(tmp_path / "root/.cache/huggingface/xet") == str(tmp_path / "cache/hf-xet")


def test_a_path_the_image_already_has_is_never_replaced(tmp_path):
    models = tmp_path / "root/.ollama/models"
    models.mkdir(parents=True)
    (models / "blob").write_text("baked into the image")
    (tmp_path / "root/.cache/huggingface").mkdir(parents=True)
    os.symlink("/elsewhere", tmp_path / "root/.cache/huggingface/hub")

    _run_links(tmp_path)

    assert (models / "blob").read_text() == "baked into the image" and not models.is_symlink()
    assert os.readlink(tmp_path / "root/.cache/huggingface/hub") == "/elsewhere"
    assert (tmp_path / "root/.cache/huggingface/xet").is_symlink()


def test_only_a_root_image_gets_links():
    assert all(_is_root_user(user) for user in ("", "0", "root\n", "0:0", "root:root"))
    assert not any(_is_root_user(user) for user in ("1000", "prism", "ubuntu:ubuntu"))
