"""DAH-7639 — RentedPodStorageCheck: a rented pod whose recorded --storage-opt size the host does not apply (the pod's
root is the host disk) fails non-fatally; an applied limit passes; an inability to measure never fails."""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import asyncssh
import pytest
from neurons.validators.src.services.task.checks.rented_pod_storage import (
    _READ_SCRIPT,
    RentedPodStorageCheck,
    judge_line,
)
from neurons.validators.src.services.task.messages import RentedPodStorageMessages as Msg
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from tests.helpers import build_state


def _ssh(stdout="", raise_exc=None, seen=None):
    async def run(cmd, *args, **kwargs):
        if seen is not None:
            seen.append(cmd)
        if raise_exc is not None:
            raise raise_exc
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")

    return SimpleNamespace(run=run)


def _ctx(context_factory, ssh, status="RUNNING"):
    rented = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[RentedPod(pod_id="1", container_name="pod_1", status=status)],
            )
        }
    )
    return context_factory(state=build_state(rented_data=rented), ssh=ssh)


@pytest.mark.asyncio
async def test_a_pod_whose_root_is_the_host_disk_fails_non_fatally(context_factory):
    # 42g recorded, the pod sees the 247 GiB host disk: the size was taken and not applied
    result = await RentedPodStorageCheck().run(
        _ctx(context_factory, _ssh("/pod_1|42g|64733180 4096\n"))
    )
    assert result.passed is False and RentedPodStorageCheck.fatal is False
    assert result.event.reason_code == Msg.NOT_APPLIED.reason
    assert result.event.what_we_saw["pods"] == [
        {
            "container": "pod_1",
            "storage_opt_size": "42g",
            "root_bytes": 64733180 * 4096,
            "limit_applied": False,
        }
    ]
    assert not result.updates


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["/pod_1|42g|11010048 4096", "/pod_1|21504m|5505024 4096"])
async def test_a_pod_that_sees_its_limit_passes(context_factory, line):
    result = await RentedPodStorageCheck().run(_ctx(context_factory, _ssh(line + "\n")))
    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason
    assert result.event.what_we_saw["pods"][0]["limit_applied"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ssh",
    [
        _ssh(raise_exc=asyncssh.Error(1, "boom")),
        _ssh(raise_exc=OSError("down")),
        _ssh(""),
        _ssh(
            "/pod_1||64733180 4096\n"
        ),  # no recorded size: not judged here (STORAGE_LIMIT_MISSING covers the node)
        _ssh("/pod_1|42g|\n"),  # no root size read
    ],
)
async def test_inability_to_measure_passes(context_factory, ssh):
    result = await RentedPodStorageCheck().run(_ctx(context_factory, ssh))
    assert result.passed is True
    assert result.event.reason_code == Msg.UNKNOWN.reason


@pytest.mark.asyncio
async def test_unknown_shows_what_the_read_printed(context_factory):
    result = await RentedPodStorageCheck().run(_ctx(context_factory, _ssh("/pod_1|42g|\n")))
    assert result.event.what_we_saw["read_lines"] == ["/pod_1|42g|"]
    assert result.event.what_we_saw["exit_status"] == 0


@pytest.mark.asyncio
async def test_the_read_measures_each_pod_root_inside_the_pod(context_factory, tmp_path):
    # The real read script, run by a shell, for two pods: docker is a stand-in that answers `inspect` with each
    # pod's 1g limit and runs an `exec`'s command here, as the pod would; the exec must not eat the loop's input.
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = inspect ]; then printf "/pod_1|1g\\n/pod_2|1g\\n"; exit 0; fi\n'
        'shift 2; cat >/dev/null; exec "$@"\n'
    )
    docker.chmod(0o755)
    script = _READ_SCRIPT.format(names="pod_1 pod_2").replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False)
    pods = [judge_line(line) for line in out.stdout.splitlines()]
    st = os.statvfs("/")
    assert [p["container"] for p in pods] == ["pod_1", "pod_2"]
    assert all(p["root_bytes"] == st.f_blocks * st.f_frsize for p in pods)


@pytest.mark.asyncio
async def test_a_failed_read_says_why_in_the_unknown_verdict(context_factory, tmp_path):
    # review 4854979808: the real read script with a docker stand-in whose exec fails; the error stays on the
    # pod's line, so the UNKNOWN verdict shows it
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = inspect ]; then echo "/pod_1|1g"; exit 0; fi\n'
        'printf "OCI runtime exec failed\\nstat: not found\\n" >&2; exit 126\n'
    )
    docker.chmod(0o755)
    script = _READ_SCRIPT.format(names="pod_1").replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False)

    result = await RentedPodStorageCheck().run(_ctx(context_factory, _ssh(out.stdout)))

    assert result.event.reason_code == Msg.UNKNOWN.reason
    assert result.event.what_we_saw["read_lines"] == ["/pod_1|1g|OCI runtime exec failed stat: not found "]


@pytest.mark.parametrize(
    "pod_exec",
    ['exec yes "1 2"', "exec sleep 60"],
    ids=["prints-without-end", "never-answers"],
)
def test_a_pod_that_hangs_or_floods_cannot_stall_or_fill_the_read(tmp_path, pod_exec):
    # review 4855284893: each exec is bounded in time and size, so the read ends with one short line per pod
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = inspect ]; then printf "/pod_1|1g\\n/pod_2|1g\\n"; exit 0; fi\n'
        f"{pod_exec}\n"
    )
    docker.chmod(0o755)
    script = _READ_SCRIPT.format(names="pod_1 pod_2").replace("/usr/bin/docker", str(docker))
    if pod_exec == "exec sleep 60":
        # Check both production deadlines before shortening the wait for each sleeping pod.
        timed_exec = f'timeout -k 5 5 {docker} exec "${{n#/}}"'
        assert script.count(timed_exec) == 1
        script = script.replace(timed_exec, timed_exec.replace("-k 5 5", "-k 5 0.25"))
    out = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False, timeout=30)
    lines = out.stdout.splitlines()
    assert [line.split("|")[0] for line in lines] == ["/pod_1", "/pod_2"]
    assert all(len(line) <= 220 and judge_line(line) is None for line in lines)


@pytest.mark.asyncio
async def test_no_running_rental_reads_nothing(context_factory):
    seen = []
    result = await RentedPodStorageCheck().run(
        _ctx(context_factory, _ssh(seen=seen), status="REBOOT_PENDING")
    )
    assert result.passed is True and result.event.reason_code == Msg.NOT_RENTED.reason
    assert seen == []
