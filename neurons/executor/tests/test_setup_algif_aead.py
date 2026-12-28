"""setup_algif_aead.sh: the host's modprobe refuses algif_aead, and a loaded one is unloaded when nothing uses it."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "setup_algif_aead.sh"
RULE = "install algif_aead /bin/false\n"
LOADED = "algif_aead 12288 0 - Live 0x0000000000000000\n"
IN_FIRST, IN_LAST = "6f0c1d2e", "00aa11bb"


@pytest.mark.parametrize(
    "boot_id, modules, before, rmmod, after, code, calls",
    [
        (IN_FIRST, "", None, 0, RULE, 0, ""),
        (IN_FIRST, "", "", 0, RULE, 0, ""),  # a full disk left an empty file at an earlier start
        (IN_FIRST, "algif_aead_x 1 0 - Live 0x0\n", RULE, 0, RULE, 0, ""),
        (IN_FIRST, LOADED, None, 0, RULE, 0, "rmmod algif_aead\n"),
        (IN_FIRST, LOADED, "# " + RULE, 0, "# " + RULE, 0, ""),  # commented out by the provider
        (IN_FIRST, LOADED, None, 1, RULE, 1, "rmmod algif_aead\n"),  # in use: it stays loaded
        (IN_LAST, LOADED, None, 0, None, 0, ""),
    ],
)
def test_rule_and_unload(tmp_path, boot_id, modules, before, rmmod, after, code, calls):
    conf = tmp_path / "proc/1/root/etc/modprobe.d/lium-disable-algif-aead.conf"
    if before is not None:
        conf.parent.mkdir(parents=True)
        conf.write_text(before)
    (tmp_path / "proc/sys/kernel/random").mkdir(parents=True)
    (tmp_path / "proc/sys/kernel/random/boot_id").write_text(boot_id + "\n")
    (tmp_path / "proc/modules").write_text(modules)
    chroot = tmp_path / "bin/chroot"
    chroot.parent.mkdir()
    chroot.write_text(f'#!/bin/sh\nshift\necho "$@" >> {tmp_path}/calls\nexit {rmmod}\n')
    chroot.chmod(0o755)

    env = {**os.environ, "ALGIF_SYS_ROOT": str(tmp_path), "PATH": f"{chroot.parent}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(SCRIPT)], env=env)

    assert result.returncode == code
    assert (conf.read_text() if conf.exists() else None) == after
    assert ((tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else "") == calls


def test_the_setup_does_not_hold_back_the_executor_start():
    line = next(line for line in (SCRIPT.parent / "run.sh").read_text().splitlines() if SCRIPT.name in line)

    assert line.startswith("(timeout ") and line.endswith("&")
