"""A rented pod whose own container holds fewer GPU device nodes than it rents is a GPU drop, while the host's scrape
lists every card (dogfood 2 Dec 2026: nvidia-smi in the pod listed 0 GPUs through 8 rented cycles that passed)."""

from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks import RentedGpuDropCheck, rented_gpu_drop
from neurons.validators.src.services.task.checks.rented_gpu_drop import FAULT_BELOW_RENTED
from neurons.validators.src.services.task.messages import RentedGpuDropMessages as Msg

from tests.test_gpu_fault_probe_check import FakeRunner
from tests.test_gpu_memory_health_check import _report
from tests.test_rented_gpu_drop_check import UUIDS, _ctx, _services, _states


@pytest.fixture(autouse=True)
def _clear_local_marks():
    rented_gpu_drop._LOCAL_MARKS.clear()
    yield
    rented_gpu_drop._LOCAL_MARKS.clear()


class FakeSSH:
    """Answers the pod device read with a canned stdout, or raises."""

    def __init__(self, stdout: str = "", error: Exception | None = None):
        self.stdout, self.error, self.commands = stdout, error, []

    async def run(self, cmd, timeout=None):
        self.commands.append(cmd)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(stdout=self.stdout, stderr="", exit_status=0)


async def _cycle(context_factory, services, ssh: FakeSSH):
    ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
        update={"ssh": ssh, "runner": FakeRunner(_report("ok", flags=[]))}
    )
    return await RentedGpuDropCheck().run(ctx)


@pytest.mark.asyncio
async def test_a_pod_whose_container_holds_no_gpu_is_reported_from_its_second_cycle(context_factory):
    services = _services()
    ssh = FakeSSH("container_pod1|0\n")

    first = await _cycle(context_factory, services, ssh)
    second = await _cycle(context_factory, services, ssh)

    assert first.event.reason_code == second.event.reason_code == Msg.DROP.reason
    assert _states(services) == ["fault"]
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["faults"] == [FAULT_BELOW_RENTED]
    assert (call.kwargs["visible_gpu_count"], call.kwargs["expected_gpu_count"]) == (0, 8)
    # read from the host through the pod's init PID, never by running anything inside the pod
    assert "/proc/$p/root/dev/nvidia" in ssh.commands[0] and "docker exec" not in ssh.commands[0]


@pytest.mark.asyncio
async def test_a_failed_device_read_does_not_recover_the_incident_and_a_full_read_does(context_factory):
    services = _services()
    for _ in range(2):
        await _cycle(context_factory, services, FakeSSH("container_pod1|0\n"))

    unread = await _cycle(context_factory, services, FakeSSH(error=OSError("ssh gone")))
    assert unread.event.reason_code == Msg.OK.reason
    assert _states(services) == ["fault"]

    healed = await _cycle(context_factory, services, FakeSSH("container_pod1|8\n"))
    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]


@pytest.mark.asyncio
async def test_a_pod_holding_every_rented_gpu_reports_nothing(context_factory):
    services = _services()

    result = await _cycle(context_factory, services, FakeSSH("container_pod1|8\n"))

    assert result.event.reason_code == Msg.OK.reason
    services.backend.report_rented_gpu_drop.assert_not_awaited()


def test_a_pod_short_of_part_of_its_share_counts_only_its_missing_cards():
    pod = rented_gpu_drop.RentedPod(pod_id="p", container_name="c", gpu_count=2, status="RUNNING")

    drop = rented_gpu_drop.pod_devices_short(pod, 1, rented_total=2, nvml_count=8)

    assert (drop.expected, drop.visible, drop.pod_devices) == (8, 7, 1)
    assert rented_gpu_drop.pod_devices_short(pod, None, rented_total=2, nvml_count=8) is None
    assert rented_gpu_drop.pod_devices_short(pod, 2, rented_total=2, nvml_count=8) is None
