"""The pinned static sshd. The committed build is checked against its SHA256SUMS, an image without sshd
gets it at create (no package mirror), and a CRITICAL pin is pushed into running pods already on an older one."""

import hashlib
import os
import subprocess

from services import static_sshd


def test_copy_script_stages_a_checked_file_and_refuses_a_bad_one(tmp_path):
    data = b"\x7fELF static"
    dest = tmp_path / "opt"

    def copy(digest):
        argv = ["sh", "-c", static_sshd.COPY_SCRIPT, "x", str(dest), "sshd", digest]
        return subprocess.run(argv, input=data, capture_output=True, timeout=30)

    assert copy("0" * 64).returncode != 0
    assert not (dest / "sshd").exists() and not (dest / "sshd.new").exists()
    assert copy(hashlib.sha256(data).hexdigest()).returncode == 0
    assert (dest / "sshd.new").read_bytes() == data and not (dest / "sshd").exists()  # staged, the live file untouched
    assert os.access(dest / "sshd.new", os.X_OK)
