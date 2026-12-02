"""DAH-6697: a Volume's s3fs plugin instance is made from the node's warmed copy, never from the registry."""

import json
import os
import subprocess
import sys

import pytest

from services.s3fs_plugin_copy import (
    S3FS_PLUGIN_COPY_DESCRIPTION,
    S3FS_PLUGIN_DIFF_ID,
    S3FS_PLUGIN_TEMPLATE_ALIAS,
    s3fs_instance_from_copy_command,
)

ALIAS = "s3fs-celium-volume-safe"
DOCKER_ROOT = "/var/lib/docker"
TEMPLATE_ID = "0123abcd" * 8

# a stand-in for the docker CLI: answers from state.json, logs every call, and for `plugin create` keeps what it was given
FAKE_DOCKER = r"""
import json, os, shutil, sys
here = os.path.dirname(os.path.abspath(__file__))
state = json.load(open(os.path.join(here, "state.json")))
args = sys.argv[1:]
with open(os.path.join(here, "calls.log"), "a") as log:
    log.write(" ".join(args) + "\n")
if args[:2] == ["plugin", "inspect"]:
    name = args[-1]
    if name == state["template_alias"] and state.get("template"):
        print(json.dumps(state["template"]))
        sys.exit(0)
    sys.exit(0 if name in state.get("instances", []) else 1)
if args[0] == "info":
    print(state["root"])
    sys.exit(0)
if args[:2] == ["plugin", "create"]:
    shutil.copytree(args[3], os.path.join(here, "created"), symlinks=True)
    sys.exit(state.get("create_exit", 0))
sys.exit(2)
"""


def _template(diff_id=S3FS_PLUGIN_DIFF_ID, enabled=False):
    return {
        "Id": TEMPLATE_ID,
        "Enabled": enabled,
        "Config": {
            "Description": "S3FS volume plugin",
            "Entrypoint": ["/usr/bin/tini", "--", "/s3fs-volume-plugin"],
            "Interface": {"Socket": "s3fs.sock", "Types": ["docker.volumedriver/1.0"]},
            "DockerVersion": "25.0.3",
            "rootfs": {"type": "layers", "diff_ids": [diff_id]},
        },
    }


def _node(tmp_path, template, instances=(), create_exit=0):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(f"#!{sys.executable}\n" + FAKE_DOCKER)
    docker.chmod(0o755)
    (bin_dir / "state.json").write_text(json.dumps({
        "template_alias": S3FS_PLUGIN_TEMPLATE_ALIAS, "template": template, "instances": list(instances),
        "root": DOCKER_ROOT, "create_exit": create_exit,
    }))
    host_root = tmp_path / "host"
    rootfs = host_root / DOCKER_ROOT.lstrip("/") / "plugins" / TEMPLATE_ID / "rootfs"
    rootfs.mkdir(parents=True)
    (rootfs / "s3fs-volume-plugin").write_text("driver")
    return bin_dir, str(host_root), rootfs


def _run(bin_dir, host_root):
    command = s3fs_instance_from_copy_command(ALIAS, host_root=host_root, docker=str(bin_dir / "docker"))
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    calls = (bin_dir / "calls.log").read_text().splitlines()
    return result, calls


def test_a_warmed_node_makes_the_instance_from_its_local_copy(tmp_path):
    bin_dir, host_root, rootfs = _node(tmp_path, _template())

    result, calls = _run(bin_dir, host_root)

    assert result.returncode == 0, result.stderr
    created = bin_dir / "created"
    assert (created / "rootfs" / "s3fs-volume-plugin").read_text() == "driver"
    assert (created / "rootfs" / ".lium-instance").read_text() == ALIAS + "\n"
    config = json.loads((created / "config.json").read_text())
    assert config["Description"] == S3FS_PLUGIN_COPY_DESCRIPTION
    assert "rootfs" not in config and "DockerVersion" not in config
    assert config["Entrypoint"] == ["/usr/bin/tini", "--", "/s3fs-volume-plugin"]
    assert [c for c in calls if c.startswith("plugin create")][0].startswith(f"plugin create {ALIAS} ")
    # the warmed plugin's own files are untouched (linked, not moved) and the work directory is gone
    assert not (rootfs / ".lium-instance").exists()
    assert not [p for p in os.listdir(os.path.join(host_root, DOCKER_ROOT.lstrip("/"))) if p.startswith("lium-s3fs-instance")]


@pytest.mark.parametrize(
    ("template", "reason"),
    [
        (None, "no warmed s3fs plugin"),
        (_template(diff_id="sha256:" + "0" * 64), "not the pinned build"),
        (_template(enabled=True), "is enabled"),
    ],
    ids=["not_warmed", "other_build", "enabled"],
)
def test_no_instance_is_made_without_a_pinned_disabled_copy(tmp_path, template, reason):
    bin_dir, host_root, _ = _node(tmp_path, template)

    result, calls = _run(bin_dir, host_root)

    assert result.returncode == 1 and reason in result.stderr
    assert not any(c.startswith("plugin create") for c in calls)


def test_a_failed_create_exits_non_zero_and_cleans_up(tmp_path):
    bin_dir, host_root, _ = _node(tmp_path, _template(), create_exit=1)

    result, _ = _run(bin_dir, host_root)

    assert result.returncode == 1 and "plugin create failed" in result.stderr
    assert not [p for p in os.listdir(os.path.join(host_root, DOCKER_ROOT.lstrip("/"))) if p.startswith("lium-s3fs-instance")]


def test_an_existing_instance_is_left_as_it_is(tmp_path):
    bin_dir, host_root, _ = _node(tmp_path, _template(), instances=[ALIAS])

    result, calls = _run(bin_dir, host_root)

    assert result.returncode == 0 and "already exists" in result.stdout
    assert calls == [f"plugin inspect {ALIAS}"]


def test_the_warmed_plugin_is_only_ever_inspected(tmp_path):
    # it serves every Volume's files: enabling, configuring or removing it is the executor's alone
    bin_dir, host_root, _ = _node(tmp_path, _template())

    _, calls = _run(bin_dir, host_root)

    assert [c for c in calls if S3FS_PLUGIN_TEMPLATE_ALIAS in c] == [f"plugin inspect -f {{{{json .}}}} {S3FS_PLUGIN_TEMPLATE_ALIAS}"]
