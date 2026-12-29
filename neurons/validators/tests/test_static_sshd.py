"""The pinned static sshd. The committed build is checked against its SHA256SUMS, an image without sshd
gets it at create (no package mirror), and a CRITICAL pin is pushed into running pods already on an older one."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from neurons.validators.src.services.task.checks import static_sshd_push as push_module
from neurons.validators.src.services.task.checks.static_sshd_push import StaticSshdPushCheck
from neurons.validators.src.services.task.messages import StaticSshdPushMessages as Msg
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.docker_service import DockerService

from services import static_sshd
from tests.helpers import build_state


def _assets(tmp_path, *, tamper=False, critical=False):
    arch_dir = tmp_path / "x86_64"
    arch_dir.mkdir(parents=True)
    sums = []
    for name in static_sshd.FILES:
        data = f"binary {name}".encode()
        (arch_dir / name).write_bytes(data + (b"!" if tamper and name == "sshd" else b""))
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (arch_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (tmp_path / "versions.env").write_text(f"OPENSSH_VERSION=10.6p2\nCRITICAL={1 if critical else 0}\n")
    return tmp_path


def test_the_committed_build_loads_only_when_every_file_matches_its_sum(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    assert build is not None and set(build.files) == set(static_sshd.FILES)
    assert static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "t", tamper=True)) is None
    assert static_sshd.load_build.__wrapped__("ppc64le", tmp_path) is None
    assert static_sshd.load_build.__wrapped__("aarch64", tmp_path) is None  # not built


def test_critical_is_read_from_versions_env(tmp_path):
    assert static_sshd.pin_is_critical(_assets(tmp_path / "a", critical=True)) is True
    assert static_sshd.pin_is_critical(_assets(tmp_path / "b")) is False
    assert static_sshd.pin_is_critical(tmp_path / "missing") is False


def test_probe_and_push_decision(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    probe = static_sshd.parse_probe("arch=aarch64\nimage_sshd=0\n")
    assert probe == static_sshd.PodProbe(arch="aarch64", image_sshd=False, stamp="")
    assert static_sshd.parse_probe("").image_sshd is True  # an unread pod is never given the build
    assert not static_sshd.needs_push(probe, build)  # no stamp: not on the pinned build
    assert static_sshd.needs_push(static_sshd.parse_probe("arch=x86_64\nimage_sshd=0\nold  sshd\n"), build)
    current = static_sshd.parse_probe(f"arch=x86_64\nimage_sshd=0\n{build.sums}")
    assert not static_sshd.needs_push(current, build)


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


def _old_build_in(dest):
    # a pod on an older pinned build: every file matches the live SHA256SUMS, as the bootstrap requires
    dest.mkdir()
    sums = []
    for name in static_sshd.FILES:
        (dest / name).write_bytes(f"old {name}".encode())
        sums.append(f"{hashlib.sha256(f'old {name}'.encode()).hexdigest()}  {name}")
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def _run_step(argv, data, dest):
    # one copy step as the pod runs it, its fixed in-pod dir moved under tmp_path
    argv = [str(dest) if a == static_sshd.IN_CONTAINER_DIR else a for a in argv]
    return subprocess.run(argv, input=data, capture_output=True, timeout=30)


def _live_build_is_whole(dest):
    return subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=dest, capture_output=True).returncode == 0


def test_a_copy_that_fails_part_way_leaves_the_pods_previous_build_whole(tmp_path):
    # stand 2564-07: the push failed at ssh-keygen after sftp-server was replaced, and the pod's restart refused the
    # mixed set (the bootstrap's sha256sum -c), so the renter lost SSH
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    dest = tmp_path / "opt"
    _old_build_in(dest)
    before = {name: (dest / name).read_bytes() for name in (*static_sshd.FILES, "SHA256SUMS")}

    for argv, data in build.copy_steps():
        if argv[5:6] == ("ssh-keygen",):
            data = b"cut short"
        if _run_step(argv, data, dest).returncode != 0:
            break

    assert {name: (dest / name).read_bytes() for name in before} == before
    assert _live_build_is_whole(dest)


def test_a_pushed_build_goes_in_whole_and_reads_as_pending_until_its_reload(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    dest = tmp_path / "opt"
    _old_build_in(dest)
    probe_script = static_sshd.PROBE_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(dest))

    def probe():
        out = subprocess.run(["sh", "-c", probe_script], capture_output=True, text=True, timeout=30).stdout
        return static_sshd.parse_probe(out)

    for argv, data in build.copy_steps(reload_pending=True):
        assert _run_step(argv, data, dest).returncode == 0

    assert (dest / "SHA256SUMS").read_text() == build.sums and _live_build_is_whole(dest)
    assert static_sshd.needs_push(probe(), build)  # not reloaded yet: a failed reload is pushed again
    clear = ["sh", "-c", static_sshd.CLEAR_PENDING_SCRIPT, "x", str(dest)]
    assert subprocess.run(clear, timeout=30).returncode == 0
    assert not static_sshd.needs_push(probe(), build)


@pytest.mark.parametrize("payload", [b"\x7fELF static", b"B" * 11])
def test_copy_script_refuses_any_file_on_an_image_without_sha256sum(tmp_path, payload):
    good = b"\x7fELF static"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("cat", "mkdir", "rm", "chmod", "mv", "wc"):
        os.symlink(shutil.which(tool), bin_dir / tool)
    dest = tmp_path / "opt"
    argv = [shutil.which("sh"), "-c", static_sshd.COPY_SCRIPT, "x", str(dest), "sshd", hashlib.sha256(good).hexdigest()]

    result = subprocess.run(argv, input=payload, capture_output=True, timeout=30, env={"PATH": str(bin_dir)})

    assert result.returncode != 0
    assert not (dest / "sshd").exists() and not (dest / "sshd.new").exists()


@pytest.mark.parametrize("static", [True, False])
def test_environment_reaches_the_static_sshd_without_pam(tmp_path, static):
    # the script's fixed in-pod paths, moved under tmp_path
    stamp_dir, etc, root_ssh = tmp_path / "opt", tmp_path / "etc", tmp_path / "root" / ".ssh"
    stamp_dir.mkdir()
    etc.mkdir()
    if static:
        (stamp_dir / "SHA256SUMS").write_text("sums\n")
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(stamp_dir))
              .replace("/etc/", f"{etc}/").replace("/root/.ssh", str(root_ssh)))
    path = "/opt/conda/bin:/usr/bin:/bin"  # the image's own, as docker exec hands it over

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": path})

    assert result.returncode == 0, result.stderr
    # a login shell runs the image's own profile.d files too, and what they put first stays first
    (etc / "profile.d" / "app.sh").write_text("export PATH=/opt/venv/bin:$PATH\n")
    login = subprocess.run(["sh", "-c", f'PATH=/bin; for f in {etc}/profile.d/*.sh; do . "$f"; done; echo "$PATH"'],
                           capture_output=True, text=True, timeout=30)
    assert login.stdout.strip() == f"/opt/venv/bin:{path}"
    assert (etc / "environment").read_text() == f"PATH={path}\nHF_TOKEN=x\n"
    assert (root_ssh / "environment").exists() is static
    if static:
        assert (root_ssh / "environment").read_text() == f"PATH={path}\nHF_TOKEN=x\n"


def test_the_image_path_keeps_what_a_session_already_finds(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(tmp_path / "opt"))
              .replace("/etc/", f"{etc}/"))
    path = "/opt/a\\cb:/opt/it's/bin:/usr/bin:/bin"
    image_line = 'PATH="/tmp/venv/bin:/usr/bin:/bin:/opt/tool/bin"\n'  # an image with its own sshd, read by pam_env
    (etc / "environment").write_text(image_line)
    merged = f"/tmp/venv/bin:{path}:/opt/tool/bin"

    for _ in range(2):  # a second run changes nothing
        result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                                env={"PATH": path})
        assert (result.returncode, result.stderr) == (0, b"")
    assert (etc / "environment").read_text() == image_line + f"PATH={merged}\nHF_TOKEN=x\n" * 2

    # a renter's own variables with the names the login file works with keep their values
    names = [f"lium_{name}" for name in ("path", "lead", "tail", "shared", "rest", "dir")]
    renter = {"PATH": path} | {name: f"r{i}" for i, name in enumerate(names, 1)}
    shown = " ".join(f"${name}" for name in names)
    for before, after in (("/tmp/venv/bin:/usr/bin:/bin:/opt/tool/bin", merged), ("/usr/bin:/bin", path), ("", path)):
        login_script = f'PATH="{before}"; . {etc}/profile.d/00-lium-path.sh; echo "{shown}"; printf "%s" "$PATH"'
        login = subprocess.run(["sh", "-c", login_script], capture_output=True, text=True, timeout=30, env=renter)
        assert (login.returncode, login.stdout, login.stderr) == (0, f"r1 r2 r3 r4 r5 r6\n{after}", "")


SYSTEM_FOLDERS = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


@pytest.mark.parametrize("lines, image, merged", [
    # pam_env takes the last line, indented or not, without its quotes and its comment
    ("PATH=/stale/bin:/bin\n \t PATH=/usr/bin:/bin:/opt/tool/bin\n", "/opt/conda/bin:/usr/bin:/bin",
     "/opt/conda/bin:/usr/bin:/bin:/opt/tool/bin"),
    ('  export PATH="/bin:/opt/tool/bin"  # tools\n', "/opt/conda/bin:/bin", "/opt/conda/bin:/bin:/opt/tool/bin"),
    # the working directory never comes ahead of the image's folders
    ("PATH=:/usr/bin:/bin\n", "/opt/conda/bin:/usr/bin:/bin", "/opt/conda/bin:/usr/bin:/bin:"),
    ("PATH=.:/mine/bin:/bin\n", "/opt/conda/bin:/bin", "/mine/bin:/opt/conda/bin:/bin:."),
    ("PATH=.:/mine/bin:.:/tmp/venv/bin:/bin\n", "/opt/conda/bin:/bin", "/mine/bin:/tmp/venv/bin:/opt/conda/bin:/bin:."),
    # a backslash goes on in the next line that is neither empty nor a comment; # ends the value anywhere
    ("PATH=/bin:\\\n\n# more\n/opt/tool/bin\n", "/opt/conda/bin:/bin", "/opt/conda/bin:/bin:/opt/tool/bin"),
    ("PATH=/bin:/opt/tool/bin#:/no\n", "/opt/conda/bin:/bin", "/opt/conda/bin:/bin:/opt/tool/bin"),
    # a newline in a folder or a line too long for pam_env: the login shell keeps it, a plain command gets a whole line
    ("PATH=/bin\n", "/bin:/opt/nl/bin\n", "/bin:/opt/nl/bin"),
    ("PATH=/bin:/opt/tool/bin\n", "/opt/nl\n:/bin", "/bin:/opt/tool/bin"),
    ("", "/opt/nl\n:/bin", SYSTEM_FOLDERS),
    ("", f"/opt/{'l' * 1000}:/bin", SYSTEM_FOLDERS),
    # the image's own line, or the two together, too long: the image's PATH, which fits
    (f"PATH=/opt/{'l' * 1000}:/bin\n", "/opt/conda/bin:/bin", "/opt/conda/bin:/bin"),
    (f"PATH=/opt/{'l' * 600}:/bin\n", f"/opt/{'m' * 600}:/bin", f"/opt/{'m' * 600}:/bin"),
    (f"PATH=/opt/{'l' * 1000}:/bin\n", f"/opt/{'m' * 1000}:/bin", SYSTEM_FOLDERS),
    # the "/" behind a backslash counts too: 1,000 characters with it fit, 1,001 do not
    ("", f"/bin:/opt/{'l' * 988}\\", f"/bin:/opt/{'l' * 988}\\/"),
    ("", f"/bin:/opt/{'l' * 989}\\", SYSTEM_FOLDERS),
])
def test_the_image_path_follows_pam_env_and_odd_entries(tmp_path, lines, image, merged):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "environment").write_text(lines)
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(tmp_path / "opt"))
              .replace("/etc/", f"{etc}/"))

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": image})

    assert (result.returncode, result.stderr) == (0, b"")
    assert (etc / "environment").read_text() == f"{lines}PATH={merged}\nHF_TOKEN=x\n"
    login = subprocess.run(["sh", "-c", f'PATH=":/bin"; . {etc}/profile.d/00-lium-path.sh; printf "%s" "$PATH"'],
                           capture_output=True, text=True, timeout=30)
    assert (login.stdout, login.stderr) == (f"{image}:", "")


@pytest.mark.parametrize("last, ended", [
    ("FOO=bar", "\n"),
    ("FOO=bar\\\n", "x\nFOO=bar\n"),  # pam_env joins the x to the open line; the whole one after it wins
    ("FOO=bar\\", "\nx\nFOO=bar\n"),
])
def test_an_open_last_line_does_not_swallow_the_path(tmp_path, last, ended):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "environment").write_text(f"PATH=/bin:/opt/tool/bin\n{last}")
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(tmp_path / "opt"))
              .replace("/etc/", f"{etc}/"))

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": "/opt/conda/bin:/bin"})

    assert (result.returncode, result.stderr) == (0, b"")
    assert (etc / "environment").read_text() == (
        f"PATH=/bin:/opt/tool/bin\n{last}{ended}PATH=/opt/conda/bin:/bin:/opt/tool/bin\nHF_TOKEN=x\n"
    )


@pytest.mark.parametrize("image, path", [("/opt/new/bin:/bin", "/opt/new/bin:/bin"), ("/opt/new\n:/bin", SYSTEM_FOLDERS)])
def test_the_volume_never_keeps_an_earlier_images_path(tmp_path, image, path):
    stamp_dir, etc, root_ssh = tmp_path / "opt", tmp_path / "etc", tmp_path / "root" / ".ssh"
    for folder in (stamp_dir, etc, root_ssh):
        folder.mkdir(parents=True)
    (stamp_dir / "SHA256SUMS").write_text("sums\n")
    earlier = "PATH=/opt/old/bin:/bin\nMINE=1"  # the renter's own line, without its newline
    (root_ssh / "environment").write_text(earlier)
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(stamp_dir))
              .replace("/etc/", f"{etc}/").replace("/root/.ssh", str(root_ssh)))

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": image})

    assert (result.returncode, result.stderr) == (0, b"")
    assert (root_ssh / "environment").read_text() == f"{earlier}\nPATH={path}\nHF_TOKEN=x\n"  # sshd takes the last


@pytest.mark.parametrize("image", ["/bin", "/bin:/opt/nl\n"])
@pytest.mark.parametrize("lines, last, path_line", [(998, "V=x\n", True), (998, "V=x", True),
                                                    (999, "V=x\n", False), (999, "V=x", False)])
def test_the_path_line_never_takes_the_volumes_file_over_sshds_1000_lines(tmp_path, lines, last, path_line, image):
    stamp_dir, etc, root_ssh = tmp_path / "opt", tmp_path / "etc", tmp_path / "root" / ".ssh"
    for folder in (stamp_dir, etc, root_ssh):
        folder.mkdir(parents=True)
    (stamp_dir / "SHA256SUMS").write_text("sums\n")
    earlier = "V=x\n" * (lines - 1)
    (root_ssh / "environment").write_text(f"{earlier}{last}")
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(stamp_dir))
              .replace("/etc/", f"{etc}/").replace("/root/.ssh", str(root_ssh)))

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": image})

    assert (result.returncode, result.stderr) == (0, b"")
    path = f"PATH={image.strip()}\n"
    assert (root_ssh / "environment").read_text() == f"{earlier}V=x\n{path if path_line else ''}HF_TOKEN=x\n"
    assert (etc / "environment").read_text() == f"{path}HF_TOKEN=x\n"


@pytest.mark.parametrize("broken", ["sed fails", "profile.d is a file", "the old login file stays"])
def test_the_image_path_arrives_without_sed_or_a_login_file(tmp_path, broken):
    etc = tmp_path / "etc"
    etc.mkdir()
    login_file = etc / "profile.d" / "00-lium-path.sh"
    tools = tmp_path / "image-tools"
    tools.mkdir()
    if broken == "sed fails":
        (tools / "sed").write_text("#!/bin/sh\nexit 1\n")
        (tools / "sed").chmod(0o755)
    elif broken == "profile.d is a file":
        (etc / "profile.d").write_text("")
    else:
        login_file.mkdir(parents=True)  # root cannot write or remove it either
    (etc / "environment").write_text("PATH=/usr/bin:/bin:/opt/tool/bin\n")
    script = (static_sshd.ENVIRONMENT_SCRIPT.replace(static_sshd.IN_CONTAINER_DIR, str(tmp_path / "opt"))
              .replace("/etc/", f"{etc}/"))
    path = f"{tools}:/usr/bin:/bin"

    result = subprocess.run(["sh", "-c", script], input=b"HF_TOKEN=x\n", capture_output=True, timeout=30,
                            env={"PATH": path})

    assert (result.returncode, result.stderr) == (0, b"")
    assert (etc / "environment").read_text().splitlines()[1:] == [f"PATH={path}:/opt/tool/bin", "HF_TOKEN=x"]
    if broken == "sed fails":
        login = subprocess.run(["sh", "-c", f'PATH=/bin; . {login_file}; printf "%s" "$PATH"'],
                               capture_output=True, text=True, timeout=30)
        assert login.stdout == path


# --- create: an image without sshd gets the build


async def _install(probe_stdout, build, copy_status=0, *, ssh_client=None, container_name="pod_1"):
    calls = []

    async def exec_op(*, docker_client, operation, exec_spec, log_extra):
        calls.append((operation, exec_spec))
        stdout = probe_stdout if operation == "exec_probe_static_sshd" else ""
        status = copy_status if operation == "exec_copy_static_sshd" else 0
        return SimpleNamespace(exit_status=status, stdout=stdout, stderr="")

    service = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock())
    service.stream_log = AsyncMock()
    service._record_sshd_verdict = AsyncMock()
    with (
        patch("services.docker_service.exec_logged_rental_docker_sdk_operation", exec_op),
        patch("services.docker_service.settings.STATIC_SSHD_ENABLED", True),
        patch("services.docker_service.static_sshd.load_build", lambda arch: build if arch == "x86_64" else None),
    ):
        ok = await service.install_open_ssh_server_and_start_ssh_service_with_rental_docker(
            Mock(), container_name=container_name, log_tag="t", log_extra={},
            **({"ssh_client": ssh_client} if ssh_client else {}),
        )
    return ok, calls


@pytest.mark.asyncio
async def test_an_image_without_sshd_gets_the_pinned_build_before_the_bootstrap(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))

    ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build)

    assert ok is True
    ops = [op for op, _ in calls]
    assert ops == ["exec_probe_static_sshd", *["exec_copy_static_sshd"] * 6,
                   "exec_create_ssh_bootstrap_script", "exec_run_ssh_bootstrap_script"]
    assert calls[-1][1].argv[-2:] == ("--static-dir", static_sshd.IN_CONTAINER_DIR)
    # the files and their SHA256SUMS go in together, last; a fresh pod has no sshd to reload, so nothing is pending
    assert calls[6][1].stdin == build.sums.encode() and calls[6][1].argv[-1] == static_sshd.IN_CONTAINER_DIR


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["arch=x86_64\nimage_sshd=1\n", "arch=ppc64le\nimage_sshd=0\n"])
async def test_an_image_with_sshd_or_an_unbuilt_arch_keeps_the_old_path(tmp_path, probe):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))

    ok, calls = await _install(probe, build)

    assert ok is True
    assert [op for op, _ in calls][1:] == ["exec_create_ssh_bootstrap_script", "exec_run_ssh_bootstrap_script"]
    assert "--static-dir" not in calls[-1][1].argv


@pytest.mark.asyncio
async def test_a_failed_copy_into_a_pod_on_an_older_build_fails_the_install_and_starts_nothing(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))

    # a restarted pod still holds an older build: its files would pass an executable check
    ok, calls = await _install("arch=x86_64\nimage_sshd=0\nolder-stamp\n", build, copy_status=1)

    assert ok is False
    assert [op for op, _ in calls] == ["exec_probe_static_sshd", "exec_copy_static_sshd"]


@pytest.mark.asyncio
async def test_a_restarted_pod_on_the_current_build_is_not_copied_again(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))

    _, calls = await _install(f"arch=x86_64\nimage_sshd=0\n{build.sums}", build)

    assert "exec_copy_static_sshd" not in [op for op, _ in calls]
    assert calls[-1][1].argv[-2:] == ("--static-dir", static_sshd.IN_CONTAINER_DIR)


class _Host:
    """The executor host behind its SSH link: runs each command with sh; a docker exec into pod_N runs in place, with
    the pod's fixed dir moved to <pods>/pod_N. Counts the bytes that cross the link."""

    def __init__(self, pods):
        self.pods = pods
        self.bytes_sent = 0

    async def run(self, command, *, input=None, encoding="utf-8", check=False, timeout=None):
        self.bytes_sent += len(input or b"")
        for line in command.splitlines():
            if "docker" in line:
                # every exec into the pod runs as root, as the streamed copy's do: an image USER cannot write /opt
                argv = shlex.split(line)
                argv = argv[argv.index("/usr/bin/docker"):]
                assert argv[:5] == ["/usr/bin/docker", "exec", "-u", "0", "-i"], line
                pod = argv[5]
                command = command.replace(f"/usr/bin/docker exec -u 0 -i {pod} ", "").replace(
                    static_sshd.IN_CONTAINER_DIR, str(self.pods / pod)
                )
        result = subprocess.run(["sh", "-c", command], input=input, capture_output=True, timeout=30)
        return SimpleNamespace(exit_status=result.returncode, stdout=result.stdout.decode(), stderr=result.stderr.decode())


@pytest.mark.asyncio
async def test_n_creates_on_one_host_send_the_build_over_the_link_at_most_once(tmp_path):
    # the connector OOM: every create streamed the ~26 MB build through the validator's link to the pod
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = _Host(tmp_path / "pods")
    build_size = sum(map(len, build.files.values())) + len(build.sums.encode())

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        for n in range(3):
            ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name=f"pod_{n}")
            assert ok is True
            assert "exec_copy_static_sshd" not in [op for op, _ in calls]
            assert calls[-1][1].argv[-2:] == ("--static-dir", static_sshd.IN_CONTAINER_DIR)

    assert host.bytes_sent == build_size
    for n in range(3):
        # each pod runs the whole build and carries its stamp, as with the streamed copy
        assert (tmp_path / "pods" / f"pod_{n}" / "SHA256SUMS").read_text() == build.sums
        assert _live_build_is_whole(tmp_path / "pods" / f"pod_{n}")


@pytest.mark.asyncio
async def test_a_host_copy_that_no_longer_matches_its_sums_is_replaced_not_used(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = _Host(tmp_path / "pods")

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_0"))[0]
        (tmp_path / "host" / os.path.basename(build.host_dir) / "sshd").write_bytes(b"tampered")
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_1"))[0]

    assert (tmp_path / "pods" / "pod_1" / "sshd").read_bytes() == build.files["sshd"]
    assert _live_build_is_whole(tmp_path / "pods" / "pod_1")


@pytest.mark.asyncio
@pytest.mark.parametrize("swap_binary", [False, True], ids=["manifest_only", "manifest_and_binary"])
async def test_a_host_copy_whose_sums_were_substituted_is_replaced_and_never_reaches_the_pod(tmp_path, swap_binary):
    # the host copy's SHA256SUMS is provider-writable: only the validator's pinned manifest may vouch for the copy
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = _Host(tmp_path / "pods")

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_0"))[0]
        copy = tmp_path / "host" / os.path.basename(build.host_dir)
        if swap_binary:
            (copy / "sshd").write_bytes(b"substituted")
        # a manifest that still verifies the copy it sits in: sshd's line rewritten, or dropped
        lines = [line for line in build.sums.splitlines() if not line.endswith("  sshd")]
        if swap_binary:
            lines.append(f"{hashlib.sha256(b'substituted').hexdigest()}  sshd")
        (copy / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_1"))[0]

    assert (tmp_path / "pods" / "pod_1" / "SHA256SUMS").read_text() == build.sums
    assert (tmp_path / "pods" / "pod_1" / "sshd").read_bytes() == build.files["sshd"]
    # a swapped binary got the copy replaced; with only the manifest swapped the files still match the pin, and that
    # stray manifest is no longer read by anything
    assert (copy / "sshd").read_bytes() == build.files["sshd"]


def test_the_pinned_sums_reach_the_host_byte_for_byte_and_a_backslash_is_refused(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    out = subprocess.run(["sh", "-c", build._pinned_sums], capture_output=True, text=True, timeout=30).stdout
    assert out == build.sums
    with pytest.raises(ValueError):
        static_sshd.StaticSshdBuild(arch="x86_64", files={}, sums="abc  sshd\\n")._pinned_sums


@pytest.mark.asyncio
async def test_an_executor_where_no_copy_can_be_kept_still_gets_the_build_streamed(tmp_path):
    # the copy dir cannot be made (under a file: refused even for root); the create used to work and must still
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = _Host(tmp_path / "pods")
    (tmp_path / "not_a_dir").write_text("")

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "not_a_dir" / "static_sshd")):
        ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host)

    assert ok is True
    assert [op for op, _ in calls].count("exec_copy_static_sshd") == 6
    assert calls[-1][1].argv[-2:] == ("--static-dir", static_sshd.IN_CONTAINER_DIR)


class _FailingUploadHost(_Host):
    """A host whose upload breaks part way: "disk_full" writes the file then fails the step (as cat does on ENOSPC);
    "corrupt" alters one file in transit, so the staged set fails its SHA256SUMS check; "timeout" raises from the
    SSH link mid-upload."""

    def __init__(self, pods, mode):
        super().__init__(pods)
        self.mode = mode

    async def run(self, command, *, input=None, encoding="utf-8", check=False, timeout=None):
        is_sshd_upload = command.startswith("cat > ") and command.endswith("/sshd")
        if is_sshd_upload and self.mode == "corrupt":
            input = b"x" + input[1:]
        if is_sshd_upload and self.mode == "timeout":
            raise TimeoutError
        result = await super().run(command, input=input, encoding=encoding, check=check, timeout=timeout)
        if is_sshd_upload and self.mode == "disk_full":
            return SimpleNamespace(exit_status=1, stdout="", stderr="cat: write error: No space left on device")
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["disk_full", "corrupt", "timeout"])
async def test_failed_uploads_leave_nothing_on_the_host(tmp_path, mode):
    # each failed upload left its staging dir behind: the host's disk grew by one build per create
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = _FailingUploadHost(tmp_path / "pods", mode)

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        for n in range(3):
            ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name=f"pod_{n}")
            # the pod still gets the build, streamed as before
            assert ok is True
            assert [op for op, _ in calls].count("exec_copy_static_sshd") == 6

    assert list((tmp_path / "host").iterdir()) == []


class _PublishedMeanwhileHost(_Host):
    """Another create publishes the build between this upload's check of the copy dir and what follows it."""

    def __init__(self, pods, publish):
        super().__init__(pods)
        self.publish = publish

    async def run(self, command, **kwargs):
        if "mv -T " in command:  # the upload's publishing step, not the in-pod install script
            command = command.replace("; fi; ", f"; fi; {self.publish}; ", 1)
        return await super().run(command, **kwargs)


@pytest.mark.asyncio
async def test_a_copy_published_during_an_upload_is_used_and_the_upload_leaves_nothing(tmp_path):
    # the losing rename failed on the published dir, left its staging copy and streamed the build again
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=_Host(tmp_path / "pods"),
                               container_name="pod_0"))[0]
        shutil.move(build.host_dir, tmp_path / "published")
        published_inode = tmp_path / "published_inode"
        host = _PublishedMeanwhileHost(
            tmp_path / "pods",
            f"cp -a {tmp_path / 'published'} {build.host_dir} && stat -c %i {build.host_dir} > {published_inode}",
        )
        ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_1")
        # the losing upload replaced the published dir another create may be installing from
        assert os.stat(build.host_dir).st_ino == int(published_inode.read_text())

    assert ok is True
    assert "exec_copy_static_sshd" not in [op for op, _ in calls]
    assert [p.name for p in (tmp_path / "host").iterdir()] == [os.path.basename(build.host_dir)]
    assert _live_build_is_whole(tmp_path / "pods" / "pod_1")


@pytest.mark.asyncio
async def test_a_failed_host_copy_fails_the_install_and_starts_nothing(tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))
    host = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(exit_status=1, stdout="", stderr="gone")))

    ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host)

    assert ok is False
    assert [op for op, _ in calls] == ["exec_probe_static_sshd"]


class _RefusingOnceHost(_Host):
    """The container runtime refuses the Nth docker exec once, before it runs (a transient OCI setns error), as
    Docker can even after the container passed its running checks; every other exec runs. Docker prints that
    refusal on stdout; ``stream`` 2 sends it to stderr instead."""

    def __init__(self, pods, refused_exec, stream=1):
        super().__init__(pods)
        count, self.refuse = pods.parent / "exec_count", pods.parent / "refuse_once.sh"
        self.refuse.write_text(
            f'n=$(($(cat {count} 2>/dev/null || echo 0) + 1)); echo $n > {count}; [ $n -ne {refused_exec} ] && '
            'exec "$@"; echo "OCI runtime exec failed: exec failed: unable to start container process: '
            f'error executing setns process caused: exit status 1: unknown" >&{stream}; exit 126\n'
        )
        self.refuse.chmod(0o755)

    async def run(self, command, **kwargs):
        command = re.sub(r"(-i pod_\d+) sh ", rf"\1 {self.refuse} sh ", command)
        return await super().run(command, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [1, 2])
@pytest.mark.parametrize("refused_exec", [1, 6])
async def test_a_copy_exec_the_runtime_refuses_once_is_retried_and_the_whole_build_goes_in(
    tmp_path, refused_exec, stream
):
    # the streamed copy's execs retry this refusal per step; the host copy stopped at it and failed the install
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path / "assets"))

    with patch.object(static_sshd, "HOST_CACHE_DIR", str(tmp_path / "host")):
        assert (await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=_Host(tmp_path / "pods"),
                               container_name="pod_0"))[0]
        host = _RefusingOnceHost(tmp_path / "pods", refused_exec, stream)
        ok, calls = await _install("arch=x86_64\nimage_sshd=0\n", build, ssh_client=host, container_name="pod_1")

    assert ok is True
    assert "exec_copy_static_sshd" not in [op for op, _ in calls]
    assert calls[-1][1].argv[-2:] == ("--static-dir", static_sshd.IN_CONTAINER_DIR)
    assert (tmp_path / "pods" / "pod_1" / "SHA256SUMS").read_text() == build.sums
    assert _live_build_is_whole(tmp_path / "pods" / "pod_1")


# --- the security condition: a CRITICAL pin goes into running pods


def _ctx(context_factory, ssh):
    rented = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[RentedPod(pod_id="1", container_name="pod_1", status="RUNNING")],
            )
        }
    )
    return context_factory(state=build_state(rented_data=rented), ssh=ssh)


def _ssh(stamp, copy_status=0, reload=(0, "reloaded\n"), lock_status=0):
    commands = []

    async def run(cmd, *args, **kwargs):
        commands.append(cmd)
        if static_sshd.PROBE_SCRIPT.split(";")[0] in cmd:
            return SimpleNamespace(exit_status=0, stdout=f"arch=x86_64\nimage_sshd=0\n{stamp}", stderr="")
        if "mkdir" in cmd and "lium-ssh-lock" in cmd:
            return SimpleNamespace(exit_status=lock_status, stdout="", stderr="")
        if "kill -HUP" in cmd:
            return SimpleNamespace(exit_status=reload[0], stdout=reload[1], stderr="")
        status = copy_status if "lium-static-sshd" in cmd else 0
        return SimpleNamespace(exit_status=status, stdout="", stderr="")

    return SimpleNamespace(run=run), commands


async def _push(ctx, build, *, critical=True, enabled=True, dry_run=False):
    with (
        patch.object(push_module.settings, "STATIC_SSHD_ENABLED", enabled),
        patch.object(push_module.settings, "DRY_RUN", dry_run),
        patch.object(push_module.static_sshd, "pin_is_critical", lambda: critical),
        patch.object(push_module.static_sshd, "load_build", lambda arch: build),
    ):
        return await StaticSshdPushCheck().run(ctx)


@pytest.mark.asyncio
async def test_a_critical_pin_is_pushed_into_a_pod_on_an_older_build_and_sshd_reloaded(context_factory, tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    ssh, commands = _ssh("old  sshd\n")

    result = await _push(_ctx(context_factory, ssh), build)

    assert result.passed is True
    assert result.event.reason_code == Msg.PUSHED.reason
    assert sum("lium-static-sshd" in c for c in commands) == 7  # 5 files staged, the install, the cleared mark
    # under the pod's ssh setup lock from the first copy to the reload; the build goes in whole, marked pending, and
    # the mark is cleared only after the reload
    assert "mkdir" in commands[1] and "lium-static-sshd" in commands[2]
    assert "SHA256SUMS.new" in commands[-4] and commands[-4].endswith(" pending")
    assert "kill -HUP" in commands[-3] and static_sshd.CLEAR_PENDING_SCRIPT in commands[-2]
    assert commands[-1].endswith(shlex.join(("sh", "-c", static_sshd.UNLOCK_SCRIPT, "lium-ssh-lock", static_sshd.LOCK_DIR)))
    assert all(c.startswith("/usr/bin/docker exec -i -u 0 pod_1 ") for c in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,ssh_kwargs",
    [
        ("the pod is starting sshd under the lock", {"lock_status": 1}),
        ("copy fails", {"copy_status": 1}),
        ("reload fails", {"reload": (4, "")}),
    ],
)
async def test_a_push_never_interleaves_with_the_pods_sshd_startup(context_factory, tmp_path, case, ssh_kwargs):
    # the bootstrap's fallback and watchdog start sshd under the same lock: a push that cannot take it copies
    # nothing, and one that took it always gives it back
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    ssh, commands = _ssh("old  sshd\n", **ssh_kwargs)

    result = await _push(_ctx(context_factory, ssh), build)

    assert result.event.reason_code == Msg.PUSH_FAILED.reason
    assert not any(static_sshd.CLEAR_PENDING_SCRIPT in c for c in commands)
    if "copy_status" in ssh_kwargs:
        assert not any("SHA256SUMS.new" in c for c in commands)  # nothing installed: the previous build stays whole
    if "lock_status" in ssh_kwargs:
        assert len(commands) == 2 and "mkdir" in commands[-1]  # the probe and the lock attempt, nothing copied
    else:
        assert commands[-1].endswith(shlex.join(("sh", "-c", static_sshd.UNLOCK_SCRIPT, "lium-ssh-lock", static_sshd.LOCK_DIR)))


def _run_lock(lock_dir, *, wait=0, stale=1800):
    return subprocess.run(
        ["sh", "-c", static_sshd.LOCK_SCRIPT, "lium-ssh-lock", str(lock_dir), str(wait), str(stale)],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("held", ["free", "held by the bootstrap", "left by a dead push"])
def test_the_push_lock_is_the_bootstraps_setup_lock(tmp_path, held):
    lock_dir = tmp_path / "lium-ssh-setup.lock"
    assert static_sshd.LOCK_DIR.endswith("/" + lock_dir.name)  # sshd_bootstrap.sh: $RUN_DIR/lium-ssh-setup.lock
    if held != "free":
        lock_dir.mkdir()
    if held == "left by a dead push":
        os.utime(lock_dir, (0, 0))

    res = _run_lock(lock_dir)

    assert (res.returncode == 0) is (held != "held by the bootstrap"), res
    assert lock_dir.is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", [(3, ""), (4, ""), (1, ""), (0, "")])
async def test_a_reload_that_did_not_happen_is_a_failed_push_and_leaves_the_old_stamp(
    context_factory, tmp_path, reload
):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    ssh, commands = _ssh("old  sshd\n", reload=reload)

    result = await _push(_ctx(context_factory, ssh), build)

    assert result.event.reason_code == Msg.PUSH_FAILED.reason
    # installed marked pending and never cleared: the probe still reads it as older, so the next check retries
    assert any("SHA256SUMS.new" in c and c.endswith(" pending") for c in commands)
    assert not any(static_sshd.CLEAR_PENDING_SCRIPT in c for c in commands)


LISTEN_22 = "  0: 00000000:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1 1\n"
LISTEN_22_V6 = (
    "  0: 00000000000000000000000000000000:0016 00000000000000000000000000000000:0000 0A "
    "00000000:00000000 00:00000000 00000000     0        0 1 1\n"
)
# a connection from port 22 and a listener on another port: neither is sshd listening
NO_LISTENER = (
    "  0: 0100007F:0016 0100007F:C350 01 00000000:00000000 00:00000000 00000000     0        0 1 1\n"
    "  1: 00000000:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1 1\n"
)


def _run_reload(tmp_path, *, pid, exe, kill_fails=False, tcp=LISTEN_22, tcp6=""):
    pidfile = tmp_path / "sshd.pid"
    if pid is not None:
        pidfile.write_text(str(pid))
    header = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
    (tmp_path / "tcp").write_text(header + tcp)
    (tmp_path / "tcp6").write_text(header + tcp6)
    script = (
        static_sshd.RELOAD_SCRIPT.replace("/run/sshd.pid", str(pidfile))
        .replace(f"{static_sshd.IN_CONTAINER_DIR}/sshd", exe)
        .replace("/proc/net/tcp6", f"{tmp_path}/tcp6")
        .replace("/proc/net/tcp ", f"{tmp_path}/tcp ")
    )
    if kill_fails:
        script = "kill() { return 1; }; " + script
    return subprocess.run(["sh", "-c", script], capture_output=True, text=True)


@pytest.mark.skipif(not os.path.exists("/proc/self/exe"), reason="needs /proc")
@pytest.mark.parametrize(
    "case,status",
    [
        ("ok", 0),
        ("missing pid", 3),
        ("wrong executable", 4),
        ("failed signal", 1),
        ("listener down", 0),
        ("listener down, stale pid", 0),
        ("listener on ipv6 only, missing pid", 3),
    ],
)
def test_the_reload_script_says_reloaded_only_when_the_signal_reached_our_sshd_or_nothing_listens(
    tmp_path, case, status
):
    proc = subprocess.Popen(["sleep", "30"])
    try:
        exe = os.readlink(f"/proc/{proc.pid}/exe")
        res = _run_reload(
            tmp_path,
            pid=None if "missing pid" in case or case == "listener down" else proc.pid,
            exe="/nonexistent/sshd" if case in ("wrong executable", "listener down, stale pid") else exe,
            kill_fails=case == "failed signal",
            tcp=NO_LISTENER if "listener" in case else LISTEN_22,
            tcp6=LISTEN_22_V6 if "ipv6" in case else "",
        )
    finally:
        proc.kill()
        proc.wait()

    assert res.returncode == status, res
    assert (res.stdout.strip() == "reloaded") is (status == 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stamp,kwargs,reason",
    [
        ("old  sshd\n", {"critical": False}, Msg.SKIPPED.reason),
        ("old  sshd\n", {"enabled": False}, Msg.SKIPPED.reason),
        ("old  sshd\n", {"dry_run": True}, Msg.SKIPPED.reason),
        ("", {}, Msg.UP_TO_DATE.reason),  # the image's own sshd: never touched
    ],
)
async def test_nothing_is_pushed_unless_critical_enabled_and_on_the_pinned_build(
    context_factory, tmp_path, stamp, kwargs, reason
):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    ssh, commands = _ssh(stamp)

    result = await _push(_ctx(context_factory, ssh), build, **kwargs)

    assert result.event.reason_code == reason
    assert not any("lium-static-sshd" in c for c in commands)


@pytest.mark.asyncio
async def test_a_failed_push_is_reported_never_scored(context_factory, tmp_path):
    build = static_sshd.load_build.__wrapped__("x86_64", _assets(tmp_path))
    ssh, commands = _ssh("old  sshd\n", copy_status=1)

    result = await _push(_ctx(context_factory, ssh), build)

    assert result.passed is True
    assert result.event.reason_code == Msg.PUSH_FAILED.reason
    assert not any("kill -HUP" in c for c in commands)
