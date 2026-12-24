"""nvidia_docker_sysbox_setup.sh: after an unclean stop, a boot oneshot shifts each sysbox pod's writable layer back."""

import json
import os
import re
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

POD_BASE = 165536
SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh"))


def _function(name: str) -> str:
    text = open(SCRIPT).read()
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.S | re.M)
    assert match, name
    return match.group(0)


def _layer_reset_version() -> int:
    return int(re.search(r"^LAYER_RESET_VERSION=(\d+)$", open(SCRIPT).read(), re.M).group(1))


def _install(root) -> None:
    script = (
        'host_path() { echo "${SYSBOX_SETUP_HOST_ROOT:-}$1"; }\nwarn() { echo "WARN $*"; }\n'
        + f"LAYER_RESET_VERSION={_layer_reset_version()}\n"
        + _function("docker_containerd_address")
        + _function("systemd_quote")
        + _function("systemd_env")
        + _function("layer_reset_step")
        + _function("layer_reset_program")
        + _function("shift_sysbox_layers_back_at_boot")
        + "shift_sysbox_layers_back_at_boot\n"
    )
    return subprocess.run(
        ["bash", "-c", script], check=True, capture_output=True, text=True,
        env={**os.environ, "SYSBOX_SETUP_HOST_ROOT": str(root)},
    ).stdout


def _container(root, cid: str, runtime: str, mount: str) -> str:
    _subids(root)
    docker = root / "var/lib/docker"
    (docker / "containers" / cid).mkdir(parents=True)
    (docker / "containers" / cid / "hostconfig.json").write_text(json.dumps({"Runtime": runtime}))
    (docker / "image/overlay2/layerdb/mounts" / cid).mkdir(parents=True)
    (docker / "image/overlay2/layerdb/mounts" / cid / "mount-id").write_text(mount)
    upper = docker / "overlay2" / mount / "diff"
    (upper / "etc").mkdir(parents=True)
    (upper / "etc/sudoers").write_text("root ALL=(ALL) ALL\n")
    os.symlink("etc/sudoers", upper / "sudoers-link")
    if os.getuid() == 0:  # as root, give the layer a pod's uid base the way sysbox does
        for top, dirs, files in os.walk(upper):
            for path in [top, *(os.path.join(top, name) for name in dirs + files)]:
                os.lchown(path, POD_BASE, POD_BASE)
    return str(upper)


def _base() -> int:
    return POD_BASE if os.getuid() == 0 else os.getuid()


def _subids(root, uid_base=None, gid_base=None) -> None:
    # sysbox's host range, the way its installer writes it
    (root / "etc").mkdir(parents=True, exist_ok=True)
    uid = uid_base if uid_base is not None else _base()
    gid = gid_base if gid_base is not None else (POD_BASE if os.getuid() == 0 else os.getgid())
    (root / "etc/subuid").write_text(f"ubuntu:100000:65536\nsysbox:{uid}:65536\n")
    (root / "etc/subgid").write_text(f"ubuntu:100000:65536\nsysbox:{gid}:65536\n")


def _fake_fs(tmp_path):
    """The installed reset over an in-memory layer: owners, modes and xattrs per path; chown clears set-id bits and
    file capabilities the way the kernel does."""
    _install(tmp_path)
    upper = Path(_container(tmp_path, "a" * 64, "sysbox-runc", "m1"))
    _subids(tmp_path, POD_BASE, POD_BASE)
    for name in ("renterfile", "sudo"):
        (upper / name).touch()
    fs = SimpleNamespace(upper=upper, modes={}, owners={}, xattrs={})
    for p in [upper, *upper.rglob("*")]:
        fs.modes[str(p)] = os.lstat(p).st_mode
        fs.owners[str(p)] = POD_BASE
        fs.xattrs[str(p)] = {}
    fs.owners[str(upper / "renterfile")] = POD_BASE + 1000
    fs.modes[str(upper / "sudo")] = stat.S_IFREG | 0o4755
    fs.xattrs[str(upper / "sudo")]["security.capability"] = b"cap-bytes"

    def key(p):
        if not p.startswith("/proc/self/fd/"):
            return p
        fd, _, rest = p[len("/proc/self/fd/"):].partition("/")
        return os.readlink(f"/proc/self/fd/{fd}") + "/" + rest

    def getxattr(p, name, **kw):
        p = key(p)
        if name not in fs.xattrs[p]:
            raise OSError(61, "No data available")
        return fs.xattrs[p][name]

    def lchown(p, u, g):
        p = key(p)
        fs.owners[p] = u
        fs.modes[p] &= ~(stat.S_ISUID | stat.S_ISGID)
        fs.xattrs[p].pop("security.capability", None)

    reset = {}
    program = (tmp_path / "usr/local/sbin/lium-sysbox-layer-reset").read_text().rsplit("\nmain()", 1)[0]
    exec(program, reset)
    reset.update(
        ROOT=str(tmp_path),
        DRY=False,
        JOURNAL=str(tmp_path / "var/lib/lium-sysbox-layer-reset/pending.jsonl"),
        STARTED=str(tmp_path / "run/lium-docker-started"),
    )
    reset["os"] = SimpleNamespace(
        path=os.path,
        scandir=os.scandir,
        stat=os.stat,
        kill=os.kill,
        environ={},
        makedirs=os.makedirs,
        fsync=os.fsync,
        open=os.open,
        close=os.close,
        O_RDONLY=os.O_RDONLY,
        O_PATH=os.O_PATH,
        O_DIRECTORY=os.O_DIRECTORY,
        fsencode=os.fsencode,
        sync=lambda: None,
        remove=os.remove,
        replace=os.replace,
        lstat=lambda p: SimpleNamespace(
            st_uid=fs.owners[key(p)], st_gid=fs.owners[key(p)], st_mode=fs.modes[key(p)]
        ),
        lchown=lchown,
        chmod=lambda p, m: fs.modes.__setitem__(key(p), stat.S_IFMT(fs.modes[key(p)]) | m),
        getxattr=getxattr,
        setxattr=lambda p, name, value, **kw: fs.xattrs[key(p)].__setitem__(name, value),
    )
    return reset, fs


@pytest.mark.parametrize("cut_after", [None, 0, 1])
def test_one_stopped_layer_gets_all_its_owners_back_also_under_a_clean_top(tmp_path, cut_after):
    # DAH-8672: Sysbox changes the top first, so a stop that was cut off leaves shifted files under a top owned by 0
    reset, fs = _fake_fs(tmp_path)
    layer = str(fs.upper)[len(str(tmp_path)):]
    boot_journal = reset["JOURNAL"]
    fs.owners[str(fs.upper)] = 0
    real, calls = reset["os"].lchown, []

    def interrupted(*a):
        if len(calls) == cut_after:
            raise InterruptedError()
        calls.append(a)
        return real(*a)

    reset["os"].lchown = interrupted
    if cut_after is None:
        assert reset["layer_mode"](layer) == reset["SHIFTED_BACK"]
    else:
        with pytest.raises(InterruptedError):
            reset["layer_mode"](layer)
        reset["os"].lchown, reset["JOURNAL"] = real, boot_journal  # the next run is a new process
        reset["layer_mode"](layer)
    assert fs.owners == {p: 1000 if p.endswith("renterfile") else 0 for p in fs.modes}
    assert stat.S_IMODE(fs.modes[str(fs.upper / "sudo")]) == 0o4755
    assert fs.xattrs[str(fs.upper / "sudo")] == {"security.capability": b"cap-bytes"}
    reset["JOURNAL"] = boot_journal
    assert reset["layer_mode"](layer) == reset["CLEAN"]


def test_one_layer_is_left_alone_when_its_owners_are_not_one_pods(tmp_path):
    reset, fs = _fake_fs(tmp_path)
    boot_journal = reset["JOURNAL"]
    (tmp_path / "etc/subuid").write_text(f"sysbox:{POD_BASE}:131072\n")
    fs.owners[str(fs.upper / "sudo")] += 65536
    before = dict(fs.owners)
    assert reset["layer_mode"](str(fs.upper)[len(str(tmp_path)):]) == 1 and fs.owners == before
    # nor while the repair of every layer at boot is unfinished
    reset["JOURNAL"] = boot_journal
    Path(boot_journal).parent.mkdir(parents=True, exist_ok=True)
    Path(boot_journal).write_text("")
    fs.owners[str(fs.upper / "sudo")] = 100000
    assert reset["layer_mode"](str(fs.upper)[len(str(tmp_path)):]) == 1


@pytest.mark.parametrize("mode", ["boot", "layer"])
def test_a_renter_path_past_path_max_is_shifted_too(tmp_path, mode):
    reset, fs = _fake_fs(tmp_path)
    deep, folder = str(fs.upper), os.open(fs.upper, os.O_PATH)
    for i in range(24):
        name = f"{i:02}" + "d" * 200
        os.mkdir(name, dir_fd=folder)
        inner = os.open(name, os.O_PATH, dir_fd=folder)
        os.close(folder)
        deep, folder = f"{deep}/{name}", inner
        fs.modes[deep], fs.owners[deep], fs.xattrs[deep] = stat.S_IFDIR | 0o755, POD_BASE, {}
    os.close(os.open("suid", os.O_CREAT | os.O_WRONLY, dir_fd=folder))
    os.close(folder)
    deep += "/suid"
    fs.modes[deep], fs.owners[deep], fs.xattrs[deep] = stat.S_IFREG | 0o4755, POD_BASE + 1000, {}
    with pytest.raises(OSError, match="too long"):
        os.lstat(deep)
    fds = len(os.listdir("/proc/self/fd"))
    if mode == "boot":
        reset["main"]()
    else:
        assert reset["layer_mode"](str(fs.upper)[len(str(tmp_path)):]) == reset["SHIFTED_BACK"]
    assert fs.owners == {p: 1000 if p == deep or p.endswith("renterfile") else 0 for p in fs.modes}
    assert stat.S_IMODE(fs.modes[deep]) == 0o4755
    assert len(os.listdir("/proc/self/fd")) == fds
