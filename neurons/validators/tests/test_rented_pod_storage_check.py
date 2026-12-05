"""DAH-7639 — RentedPodStorageCheck: a rented pod whose recorded --storage-opt size the host does not apply (the pod's
root is the host disk) fails non-fatally; an applied limit passes; an inability to measure never fails. The storage
limit remediation gives the df check, not a docker run that any Docker accepting the flag passes."""

from __future__ import annotations

from types import SimpleNamespace

import asyncssh
import pytest
from neurons.validators.src.services.task.checks.rented_pod_storage import RentedPodStorageCheck
from neurons.validators.src.services.task.messages import RentedPodStorageMessages as Msg
from neurons.validators.src.services.task.messages import StorageLimitMessages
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
        _ctx(context_factory, _ssh("/pod_1|42g|258932720\n"))
    )
    assert result.passed is False and RentedPodStorageCheck.fatal is False
    assert result.event.reason_code == Msg.NOT_APPLIED.reason
    assert result.event.what_we_saw["pods"] == [
        {
            "container": "pod_1",
            "storage_opt_size": "42g",
            "root_bytes": 258932720 * 1024,
            "limit_applied": False,
        }
    ]
    assert not result.updates


@pytest.mark.asyncio
async def test_the_root_size_is_read_from_the_executor_container(context_factory):
    seen = []
    await RentedPodStorageCheck().run(
        _ctx(context_factory, _ssh("/pod_1|42g|44040192\n", seen=seen))
    )
    assert (
        'df -kP "/proc/$p/root/"' in seen[0]
        and "docker exec" not in seen[0]
        and " pod_1 2>" in seen[0]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["/pod_1|42g|44040192", "/pod_1|21504m|22020096"])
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
            "/pod_1||258932720\n"
        ),  # no recorded size: not judged here (STORAGE_LIMIT_MISSING covers the node)
        _ssh("/pod_1|42g|\n"),  # no root size read
    ],
)
async def test_inability_to_measure_passes(context_factory, ssh):
    result = await RentedPodStorageCheck().run(_ctx(context_factory, ssh))
    assert result.passed is True
    assert result.event.reason_code == Msg.UNKNOWN.reason


@pytest.mark.asyncio
async def test_no_running_rental_reads_nothing(context_factory):
    seen = []
    result = await RentedPodStorageCheck().run(
        _ctx(context_factory, _ssh(seen=seen), status="REBOOT_PENDING")
    )
    assert result.passed is True and result.event.reason_code == Msg.NOT_RENTED.reason
    assert seen == []


@pytest.mark.parametrize(
    "template", [StorageLimitMessages.MISSING, StorageLimitMessages.REQUIRED, Msg.NOT_APPLIED]
)
def test_the_storage_limit_remediation_checks_the_root_size_the_container_sees(template):
    assert (
        "--storage-opt size=1g daturaai/compute-subnet-executor:latest df -kP /"
        in template.remediation
    )
    assert "nvidia-smi" not in template.remediation
