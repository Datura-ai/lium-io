import base64
import re
import shlex
from functools import partial

import asyncssh

from core.config import settings

from ..messages import HostKtlsBlockMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .sysbox_runtime_wrapper import _printable
from .task_time import task_seconds_left

COMMAND_TIMEOUT_SECONDS = 5

# Runs in the executor container, which shares the host PID namespace. A BPF program on the kernel's setsockopt
# security hook refuses every TCP upper-layer protocol (tls, smc, espintcp); kernel modules and drivers are left alone.
# The link is pinned in the host's bpffs, so it outlives this command and is gone after a reboot: with `all` a systemd
# unit pins the same filter at boot, before Docker starts the renters' containers.
FILTER = r"""
import ctypes, os, platform, struct, sys

mode = sys.argv[1]
root = "/proc/1/root"
pin = root + "/sys/fs/bpf/lium_no_ktls"
libc = ctypes.CDLL(None, use_errno=True)
number = {"x86_64": 321, "aarch64": 280}.get(platform.machine()) or sys.exit("unsupported arch")


def bpf(cmd, attr, fail=True):
    buf = ctypes.create_string_buffer(attr, 160)
    res = libc.syscall(number, cmd, buf, 160)
    if res < 0 and fail:
        sys.exit("bpf %d: %s" % (cmd, os.strerror(ctypes.get_errno())))
    return res


def hook_id():
    btf = open(root + "/sys/kernel/btf/vmlinux", "rb").read()
    hdr_len, type_off, type_len, str_off = struct.unpack_from("<IIII", btf, 4)
    extra = {1: 4, 3: 12, 14: 4, 17: 4}
    per_member = {4: 12, 5: 12, 6: 8, 13: 8, 15: 12, 19: 12}
    pos, end, index = hdr_len + type_off, hdr_len + type_off + type_len, 1
    while pos < end:
        name, info = struct.unpack_from("<II", btf, pos)
        kind = info >> 24 & 31
        start = hdr_len + str_off + name
        if kind == 12 and btf[start : btf.index(b"\0", start)] == b"security_socket_setsockopt":
            return index
        pos += 12 + extra.get(kind, 0) + per_member.get(kind, 0) * (info & 0xFFFF)
        index += 1
    sys.exit("no hook in BTF")


def insn(code, dst, src, off, imm):
    return struct.pack("<BBhi", code, dst | src << 4, off, imm)


# log loads the program and drops it: a host that would refuse the filter reports why before all is switched on
if mode != "remove" and not os.path.exists(pin):
    # level == SOL_TCP and optname == TCP_ULP: return -EPERM, anything else: 0 (run the hook as usual)
    code = insn(0x79, 2, 1, 8, 0) + insn(0x56, 2, 0, 4, 6) + insn(0x79, 2, 1, 16, 0) + insn(0x56, 2, 0, 2, 31)
    code += insn(0xB7, 0, 0, 0, -1) + insn(0x95, 0, 0, 0, 0) + insn(0xB7, 0, 0, 0, 0) + insn(0x95, 0, 0, 0, 0)
    insns = ctypes.create_string_buffer(code, len(code))
    gpl = ctypes.create_string_buffer(b"GPL")
    load = struct.pack("<IIQQ24x16sII36xI", 26, 8, ctypes.addressof(insns), ctypes.addressof(gpl), b"lium_no_ktls", 0, 26, hook_id())
    prog = bpf(5, load)
    if mode == "all":
        link = bpf(17, struct.pack("<QI", 0, prog))
        path = ctypes.create_string_buffer(pin.encode())
        attr = struct.pack("<QI", ctypes.addressof(path), link)
        # some hosts have no bpffs on /sys/fs/bpf (pin fails with ENOENT): mount it in PID 1's namespace, as systemd does
        if bpf(6, attr, fail=False) < 0:
            # not os.path.ismount: its realpath turns /proc/1/root into this container's own /
            if ctypes.get_errno() != 2 or any(line.split()[4] == "/sys/fs/bpf" for line in open("/proc/1/mountinfo")):
                sys.exit("bpf 6: %s" % os.strerror(ctypes.get_errno()))
            if libc.setns(os.open("/proc/1/ns/mnt", os.O_RDONLY), 0x20000) or libc.mount(b"bpf", b"/sys/fs/bpf", b"bpf", 0, None):
                sys.exit("bpffs: %s" % os.strerror(ctypes.get_errno()))
            bpf(6, attr)
if mode == "remove" and os.path.exists(pin):
    os.unlink(pin)
"""
UNIT = """[Unit]
Description=Lium: refuse the TCP upper-layer protocol before containers start
Before=docker.service containerd.service
ConditionPathExists=/usr/bin/python3

[Service]
Type=oneshot
TimeoutStartSec=15s
ExecStart=/usr/bin/python3 -I /usr/local/lib/lium/no_ktls.py all

[Install]
WantedBy=multi-user.target
"""
REPORT = r"""
loader = root + "/usr/local/lib/lium/no_ktls.py"
unit = root + "/etc/systemd/system/lium-no-ktls.service"
wants = root + "/etc/systemd/system/multi-user.target.wants/lium-no-ktls.service"
files = {loader: FILTER, unit: UNIT}
if mode == "all":
    try:
        for path, text in files.items():
            if not os.path.isfile(path) or open(path).read() != text:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".new", "w") as f:
                    f.write(text)
                os.replace(path + ".new", path)
        if not os.path.islink(wants):
            os.makedirs(os.path.dirname(wants), exist_ok=True)
            os.symlink("/etc/systemd/system/lium-no-ktls.service", wants)
    except OSError:
        pass  # a read-only /etc: the filter stays on until a reboot, and the next cycle pins it again
if mode == "remove":
    for path in (wants, *files):
        try:
            os.unlink(path)
        except OSError:
            pass
boot = os.path.islink(wants) and os.path.isfile(unit) and os.path.isfile(loader)
loaded = any(line.startswith("tls ") for line in open("/proc/modules"))
try:
    holders = sorted(os.listdir(root + "/sys/module/tls/holders")) if loaded else []
except FileNotFoundError:
    holders = []
state = "filtered" if os.path.exists(pin) else "not_filtered"
print(state, int(loaded), int(boot), ",".join(holders))
"""
# base64 is imported before FILTER runs: once FILTER enters the host's mount namespace, imports read the host's disk
HOST = (
    "import base64\n"
    + FILTER
    + f"FILTER = base64.b64decode('{base64.b64encode(FILTER.encode()).decode()}').decode()\n"
    + f"UNIT = {UNIT!r}\n"
    + REPORT
)
ANSWER = re.compile(r"(filtered|not_filtered) ([01]) ([01])(?: ([\w,-]{1,150}))?")


class HostKtlsBlockCheck:
    check_id = "executor.validate.host_ktls_block"
    replays_after_session_drop = False
    fatal = False

    def __init__(self, write: bool = True):
        self.write = write

    async def run(self, ctx: Context) -> CheckResult:
        mode = settings.HOST_KTLS_BLOCK
        if mode == "off":
            return CheckResult(
                passed=True, event=render_message(Msg.OFF, ctx=ctx, check_id=self.check_id)
            )
        if not self.write:
            mode = "log"
        what = {
            "mode": mode,
            "executor_uuid": ctx.executor.uuid,
            "miner_hotkey": ctx.miner_hotkey,
            "state": "unknown",
        }
        from services.docker_service import (
            _OWN_SSH_CONNECTION_MARGIN_SEC,
            _connect_own_ssh,
            _run_on_own_ssh_connection,
        )

        if (ctx.state.specs or {}).get("executor_pid_mode") != "host":
            what["reason"] = "executor not in host PID namespace"
        elif task_seconds_left(ctx) <= COMMAND_TIMEOUT_SECONDS + _OWN_SSH_CONNECTION_MARGIN_SEC:
            what["reason"] = "insufficient task time"
        else:
            try:
                shell = ctx.services.shell
                pkey = asyncssh.import_private_key(shell.private_key)
                res = await _run_on_own_ssh_connection(
                    partial(_connect_own_ssh, ctx.executor, pkey, shell.known_hosts),
                    f"python3 -c {shlex.quote(HOST)} {mode}",
                    COMMAND_TIMEOUT_SECONDS,
                )
                answer = ANSWER.fullmatch((res.stdout or "").strip())
                if res.exit_status != 0:
                    reason = (res.stderr or "").strip() or "host command failed"
                    what["reason"] = _printable(reason, 200)
                elif answer:
                    what["state"] = answer[1]
                    what["tls_loaded"] = answer[2] == "1"
                    what["held_by"] = answer[4] or ""
                    what["at_boot"] = answer[3] == "1"
                else:
                    what["reason"] = "invalid host response"
            except Exception as exc:
                what["reason"] = _printable(repr(exc), 200)
        return CheckResult(
            passed=True, event=render_message(Msg.STATE, ctx=ctx, check_id=self.check_id, what=what)
        )
