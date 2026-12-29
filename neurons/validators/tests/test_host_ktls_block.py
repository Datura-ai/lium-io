import logging
import os
import shlex
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncssh
import pytest

from core.config import settings
from services.task.checks.host_ktls_block import HostKtlsBlockCheck
from services.task.pipeline import LoggerSink, StatusChangeTracker, _replays_after_session_drop
from tests.helpers import build_services

pytestmark = pytest.mark.asyncio
PIN = "sys/fs/bpf/lium_no_ktls"
LOADED = "tls 155648 1 - Live 0x0000000000000000\n"
STRINGS = b"\0int\0security_socket_setsockopt\0"
# INT "int" (4 extra bytes), FUNC_PROTO, FUNC "security_socket_setsockopt": the hook is type 3
TYPES = (
    struct.pack("<IIII", 1, 1 << 24, 4, 0)
    + struct.pack("<III", 0, 13 << 24, 1)
    + struct.pack("<III", 5, 12 << 24, 2)
)
BTF = (
    struct.pack("<HBBIIIII", 0xEB9F, 1, 0, 24, 0, len(TYPES), len(TYPES), len(STRINGS))
    + TYPES
    + STRINGS
)
KERNEL = """
class libc:
    @staticmethod
    def syscall(number, cmd, buf, size):
        hook = struct.unpack_from("<I", buf.raw, 108)[0] if cmd == 5 else 0
        open("calls", "a").write("%d %d %d\\n" % (number, cmd, hook))
        if os.path.exists("error"):
            ctypes.set_errno(1)
            return -1
        if cmd == 6:
            try:
                open(ctypes.string_at(struct.unpack_from("<Q", buf.raw)[0]), "w").close()
            except FileNotFoundError:
                ctypes.set_errno(2)
                return -1
        return 7

    @staticmethod
    def setns(fd, kind):
        open("calls", "a").write("setns %d\\n" % kind)
        return 0

    @staticmethod
    def mount(source, target, kind, flags, data):
        if os.path.exists("nomount"):
            ctypes.set_errno(1)
            return -1
        open("calls", "a").write("mount %s %s\\n" % (kind.decode(), target.decode()))
        os.makedirs(target.decode().lstrip("/"))
        return 0
"""


def hide_bpffs(root):
    (root / PIN).parent.rmdir()
    (root / "proc/1/ns").mkdir(parents=True)
    (root / "proc/1/ns/mnt").touch()
    (root / "proc/1/mountinfo").write_text("25 1 0:23 / / rw - ext4 /dev/sda1 rw\n")


def fake_modprobe(root, monkeypatch, body, builtin=""):
    if builtin is not None:
        lib = root / "lib/modules" / os.uname().release
        lib.mkdir(parents=True)
        (lib / "modules.builtin").write_text(builtin)
    chroot = root / "bin/chroot"
    chroot.parent.mkdir()
    chroot.write_text(f"#!/bin/sh\n[ \"$*\" = '. modprobe --show-depends algif_aead' ] || exit 1\n{body}\n")
    chroot.chmod(0o755)
    monkeypatch.setenv("PATH", f"{chroot.parent}:{os.environ['PATH']}")


def load_tls(root, *holders):
    (root / "proc/modules").write_text(LOADED)
    for name in ("", *holders):
        (root / "sys/module/tls/holders" / name).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def connect(mocker):
    return mocker.patch("services.docker_service._connect_own_ssh")


@pytest.fixture
def host(tmp_path, mock_ssh_client, context_factory, monkeypatch, connect):
    (tmp_path / PIN).parent.mkdir(parents=True)
    (tmp_path / "sys/kernel/btf").mkdir(parents=True)
    (tmp_path / "sys/kernel/btf/vmlinux").write_bytes(BTF)
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc/modules").write_text("tls_helper 4096 0 - Live 0x0000000000000000\n")
    machine = {"name": "x86_64"}

    def run(command):
        *timeout, command = shlex.split(command)
        assert timeout == ["timeout", "-k", "5", "5", "sh", "-c"]
        *python, script, mode = shlex.split(command)
        assert python == ["python3", "-c"]
        script = script.replace('"/proc/1/root"', '"."').replace('"/proc/', '"proc/')
        script = script.replace("libc = ctypes.CDLL(None, use_errno=True)", KERNEL)
        script = script.replace("platform.machine()", repr(machine["name"]))
        result = subprocess.run(
            [sys.executable, "-c", script, mode],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return SimpleNamespace(
            exit_status=result.returncode, stdout=result.stdout, stderr=result.stderr
        )

    connect.return_value.__aenter__.return_value = MagicMock(run=AsyncMock(side_effect=run))
    key = asyncssh.generate_private_key("ssh-ed25519").export_private_key().decode()
    ctx = context_factory(
        ssh=mock_ssh_client,
        services=build_services(shell=SimpleNamespace(private_key=key, known_hosts=None)),
        rented=True,
        default_extra={"executor_uuid": "executor-123"},
    )

    def cycle(mode, write=True, pid_mode="host", seconds=60, batch="a", arch="x86_64"):
        monkeypatch.setattr(settings, "HOST_KTLS_BLOCK", mode)
        machine["name"] = arch
        ctx.state.specs["executor_pid_mode"] = pid_mode
        ctx.default_extra["job_batch_id"] = batch
        timed = ctx.model_copy(update={"deadline_monotonic": time.monotonic() + seconds})
        return HostKtlsBlockCheck(write=write).run(timed)

    yield cycle
    mock_ssh_client.run.assert_not_called()


async def test_off_skips_ssh_and_state(host, connect):
    result = await host("off")

    connect.assert_not_called()
    assert result.passed and "state" not in result.event.what_we_saw


@pytest.mark.parametrize("mode,write", [("log", True), ("all", False), ("remove", False)])
async def test_read_only_modes_change_nothing_on_the_host(host, tmp_path, mode, write):
    result = await host(mode, write)

    assert result.event.what_we_saw["mode"] == "log"
    assert result.event.what_we_saw["state"] == "not_filtered"
    assert not (tmp_path / PIN).exists()
    assert (tmp_path / "calls").read_text() == "321 5 3\n"


async def test_log_reports_whether_tls_is_loaded_and_which_modules_hold_it(host, tmp_path):
    load_tls(tmp_path, "mlx5_core", "bonding")

    what = (await host("log")).event.what_we_saw

    assert (what["state"], what["tls_loaded"], what["held_by"]) == (
        "not_filtered",
        True,
        "bonding,mlx5_core",
    )


@pytest.mark.parametrize(
    "modules,builtin,answer,state",
    [
        ("", "", "install /bin/false", "blocked"),
        ("", "", "insmod /lib/modules/6.8.0/kernel/crypto/algif_aead.ko.zst", "not_blocked"),
        ("", "", "install /bin/false\ninsmod /lib/modules/6.8.0/kernel/crypto/algif_aead.ko", "not_blocked"),
        ("", "", "", "unknown"),
        ("algif_aead 12288 1 - Live 0x0\n", "", "install /bin/false", "loaded"),
        ("", "kernel/crypto/algif_aead.ko\n", "install /bin/false", "builtin"),
        ("", None, "install /bin/false", "unknown"),
    ],
)
async def test_algif_aead_is_read_also_where_the_filter_is_refused(
    host, tmp_path, monkeypatch, modules, builtin, answer, state
):
    (tmp_path / "proc/modules").write_text(modules)
    fake_modprobe(tmp_path, monkeypatch, f"[ -n '{answer}' ] && echo '{answer}'", builtin)

    taken = (await host("log")).event.what_we_saw
    refused = (await host("log", arch="riscv64")).event.what_we_saw

    assert (taken["algif_aead"], taken["state"]) == (state, "not_filtered")
    assert (refused["algif_aead"], refused["state"]) == (state, "unknown")


@pytest.mark.parametrize("modprobe", ["exec sleep 30", "kill -9 $PPID"])  # hangs; the time limit ends the command
async def test_a_slow_module_read_never_holds_up_the_filter(host, tmp_path, monkeypatch, modprobe):
    fake_modprobe(tmp_path, monkeypatch, modprobe)

    for mode, state in (("all", "filtered"), ("remove", "not_filtered")):
        what = (await host(mode)).event.what_we_saw
        assert (what["state"], what["algif_aead"]) == (state, "unknown")
        assert (tmp_path / PIN).exists() == (mode == "all")


async def test_filter_changes_with_unknown_module_state(host, tmp_path):
    (tmp_path / "proc/modules").unlink()

    for mode, pinned in (("all", True), ("remove", False)):
        what = (await host(mode)).event.what_we_saw
        assert what["algif_aead"] == "unknown"
        assert (tmp_path / PIN).exists() == pinned


async def test_module_unloaded_while_reading_is_reported_without_holders(host, tmp_path):
    (tmp_path / "proc/modules").write_text(LOADED)

    what = (await host("all")).event.what_we_saw

    assert (what["state"], what["tls_loaded"], what["held_by"]) == ("filtered", True, "")


@pytest.mark.parametrize("arch,number", [("x86_64", 321), ("aarch64", 280)])
async def test_all_attaches_the_filter_to_the_hook_once(host, tmp_path, arch, number):
    load_tls(tmp_path, "mlx5_core")

    first = await host("all", arch=arch)
    second = await host("all", arch=arch)

    assert first.event.what_we_saw["state"] == second.event.what_we_saw["state"] == "filtered"
    assert first.event.what_we_saw["held_by"] == "mlx5_core"
    assert (tmp_path / "calls").read_text() == f"{number} 5 3\n{number} 17 0\n{number} 6 0\n"


async def test_a_host_without_bpffs_gets_it_mounted_and_the_filter_pinned_there(host, tmp_path):
    hide_bpffs(tmp_path)

    states = [(await host(mode)).event.what_we_saw["state"] for mode in ("all", "all", "remove")]

    assert states == ["filtered", "filtered", "not_filtered"]
    assert (tmp_path / "calls").read_text() == (
        "321 5 3\n321 17 0\n321 6 0\nsetns 131072\nmount bpf /sys/fs/bpf\n321 6 0\n"
    )
    assert not (tmp_path / PIN).exists()


async def test_a_host_where_bpffs_cannot_be_mounted_is_unknown_and_unchanged(host, tmp_path):
    hide_bpffs(tmp_path)
    (tmp_path / "nomount").touch()

    what = (await host("all")).event.what_we_saw

    assert (what["state"], what["reason"]) == ("unknown", "bpffs: Operation not permitted")
    assert not (tmp_path / PIN).parent.exists()


async def test_remove_takes_the_filter_off(host, tmp_path):
    await host("all")

    result = await host("remove")

    assert result.event.what_we_saw["state"] == "not_filtered"
    assert not (tmp_path / PIN).exists()


@pytest.mark.parametrize(
    "mode,arch,refused,btf,reason",
    [
        ("all", "x86_64", True, BTF, "bpf 5: Operation not permitted"),
        ("log", "x86_64", True, BTF, "bpf 5: Operation not permitted"),
        ("all", "riscv64", False, BTF, "unsupported arch"),
        (
            "all",
            "x86_64",
            False,
            BTF.replace(b"security_socket_setsockopt", b"security_socket_setsockopx"),
            "no hook in BTF",
        ),
    ],
)
async def test_a_host_that_cannot_take_the_filter_is_unknown_and_unchanged(
    host, tmp_path, mode, arch, refused, btf, reason
):
    (tmp_path / "sys/kernel/btf/vmlinux").write_bytes(btf)
    if refused:
        (tmp_path / "error").touch()

    result = await host(mode, arch=arch)

    what = result.event.what_we_saw
    assert (result.passed, result.updates, what["state"], what["reason"]) == (
        True,
        {},
        "unknown",
        reason,
    )
    assert not (tmp_path / PIN).exists()


@pytest.mark.parametrize(
    "options,dial_error,answer",
    [
        ({"pid_mode": "private"}, None, None),
        ({"pid_mode": None}, None, None),
        ({"seconds": 9}, None, None),
        ({}, OSError("lost"), None),
        ({}, TimeoutError(), None),
        ({}, None, TimeoutError()),
        ({}, None, SimpleNamespace(exit_status=0, stdout="filtered\ngarbage")),
        ({}, None, SimpleNamespace(exit_status=0, stdout="not_filtered 1mlx5_core")),
        ({}, None, SimpleNamespace(exit_status=1, stdout="filtered", stderr="denied\n" * 50)),
    ],
)
async def test_host_failure_or_garbage_never_changes_the_verdict(
    host, connect, options, dial_error, answer
):
    connection = connect.return_value.__aenter__
    connection.side_effect = dial_error
    run = connection.return_value.run
    run.side_effect = [answer]

    result = await host("all", **options)

    what = result.event.what_we_saw
    if options:
        connect.assert_not_called()
    else:
        connect.assert_called_once()
    if answer is None:
        run.assert_not_called()
    else:
        run.assert_awaited_once()
    assert not _replays_after_session_drop(HostKtlsBlockCheck())
    assert not HostKtlsBlockCheck.fatal and result.passed and not result.updates
    assert what["state"] == "unknown" and what["reason"]
    assert what["algif_aead"] == "unknown"
    assert what["reason"].isprintable() and len(what["reason"]) <= 200


@pytest.mark.parametrize("second_batch,lines", [("b", 2), ("a", 1)])
async def test_each_cycle_logs_one_state_at_info(host, caplog, second_batch, lines):
    sink = LoggerSink(logging.getLogger(__name__), tracker=StatusChangeTracker())
    caplog.set_level(logging.INFO, logger=__name__)

    for batch in ("a", second_batch):
        result = await host("log", batch=batch)
        await sink.emit(result.event)

    expected = {
        "mode": "log",
        "state": "not_filtered",
        "algif_aead": "unknown",
        "tls_loaded": False,
        "held_by": "",
        "executor_uuid": "executor-123",
        "miner_hotkey": "miner-hotkey",
    }
    records = [r for r in caplog.records if r.name == __name__]
    assert [r.msg.extra["what_we_saw"] for r in records] == [expected] * lines
