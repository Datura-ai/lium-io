"""A rented pod whose own container holds fewer GPU device nodes than it rents is a GPU drop, while the host's scrape
lists every card (dogfood 2 Dec 2026: nvidia-smi in the pod listed 0 GPUs through 8 rented cycles that passed)."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks import RentedGpuDropCheck, rented_gpu_drop
from neurons.validators.src.services.task.checks.rented_gpu_drop import (
    FAULT_BELOW_RENTED,
    FAULT_ECC_UNCORRECTED,
)
from neurons.validators.src.services.task.messages import RentedGpuDropMessages as Msg

from tests.test_gpu_fault_probe_check import FakeRunner
from tests.test_gpu_memory_health_check import _report
from tests.test_rented_gpu_drop_check import ECC_FLAGS, NOTIFIED, POD_ID, UUIDS, _ctx, _services, _states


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
    # one host-side read per cycle, of the pod's device nodes through its init PID's root
    assert len(ssh.commands) == 2
    assert "/proc/$p/root/dev/nvidia" in ssh.commands[0]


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


GIVEN = f'[{{"DeviceIDs":["{UUIDS[0]}","{UUIDS[1]}"]}}]'
SHORT = f"container_pod1|1|{UUIDS[1]}|{GIVEN}\ncontainer_pod2|6\n"
FULL = f"container_pod1|2|{UUIDS[0]} {UUIDS[1]}|{GIVEN}\ncontainer_pod2|6\n"
NONE_LEFT = f"container_pod1|0||{GIVEN}\ncontainer_pod2|6\n"
OTHER_SHORT = f"container_pod1|1|{UUIDS[0]}|{GIVEN}\ncontainer_pod2|6\n"
ECC = _report("flagged", flags=ECC_FLAGS)  # the other pod's card, still listed
MEMORY_UNREAD = _report("error", flags=[])


async def _split_cycle(context_factory, services, ssh: FakeSSH, memory, status="RUNNING", listed=UUIDS) -> list[dict]:
    """One cycle of a node split between two renters; what it posted for the first one."""
    pods = [
        rented_gpu_drop.RentedPod(pod_id=POD_ID, container_name="container_pod1", gpu_count=2, status=status),
        rented_gpu_drop.RentedPod(pod_id="other", container_name="container_pod2", gpu_count=6, status="RUNNING"),
    ]
    services.backend.report_rented_gpu_drop.reset_mock()
    ctx = _ctx(context_factory, services, listed=listed, count=len(listed), pods=pods)
    await RentedGpuDropCheck().run(ctx.model_copy(update={"ssh": ssh, "runner": FakeRunner(memory)}))
    return [c.kwargs for c in services.backend.report_rented_gpu_drop.await_args_list if c.args[0] == POD_ID]


@pytest.mark.asyncio
@pytest.mark.parametrize("second_memory_read", [ECC, MEMORY_UNREAD])
async def test_a_pod_short_of_its_own_gpus_is_reported_before_a_listed_card_fault(context_factory, second_memory_read):
    services = _services()
    posts, times = [], []
    for ssh, memory in (
        (FakeSSH(SHORT), ECC),
        (FakeSSH(SHORT), second_memory_read),
        (FakeSSH(error=OSError("ssh gone")), ECC),  # unread devices: sent as older than the loss, which stands
        (FakeSSH(FULL), second_memory_read),  # the card's fault is reported again, also while its memory is unread
    ):
        calls = await _split_cycle(context_factory, services, ssh, memory)
        posts.append([(c["faults"], c["missing_uuids"]) for c in calls])
        times.append(calls[0]["observed_at"])

    listed_fault = [([FAULT_ECC_UNCORRECTED], [UUIDS[3]])]
    assert posts == [listed_fault, [([FAULT_BELOW_RENTED], [UUIDS[0]])], listed_fault, listed_fault]
    assert times[2] < times[1] < times[3]


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_answer", [NOTIFIED, None])
async def test_a_container_loss_counts_from_its_first_short_read_not_from_the_listed_fault(
    context_factory, memory_answer
):
    services = _services(memory_answer)
    await _split_cycle(context_factory, services, FakeSSH(FULL), ECC)
    before = datetime.now(UTC).isoformat()
    await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    after = datetime.now(UTC).isoformat()

    times = []
    for answer in (None, NOTIFIED):  # a report without an answer is sent again with the same start
        services.backend.report_rented_gpu_drop.return_value = answer
        [post] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
        assert post["faults"] == [FAULT_BELOW_RENTED]
        times += [post["first_seen_at"], post["observed_at"]]
        [unread] = await _split_cycle(context_factory, services, FakeSSH(), ECC)
        assert unread["faults"] == [FAULT_ECC_UNCORRECTED] and unread["observed_at"] < post["observed_at"]
    assert len(set(times)) == 1 and before <= times[0] <= after

    # a second card lost later counts from its own scrape
    [post] = await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT), ECC)
    assert post["first_seen_at"] == times[0] and post["observed_at"] > after


@pytest.mark.asyncio
@pytest.mark.parametrize("first_answer", [None, NOTIFIED])
@pytest.mark.parametrize("later_read, gone", [(NONE_LEFT, UUIDS[:2]), (OTHER_SHORT, UUIDS[1:2])])
async def test_a_card_lost_later_counts_from_the_read_that_showed_it_while_reports_get_no_answer(
    context_factory, first_answer, later_read, gone
):
    services = _services(first_answer)
    await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    [first] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    assert first["missing_uuids"] == UUIDS[:1] and first["observed_at"] == first["first_seen_at"]

    before = datetime.now(UTC).isoformat()
    services.backend.report_rented_gpu_drop.return_value = None
    [lost] = await _split_cycle(context_factory, services, FakeSSH(later_read), ECC)
    after = datetime.now(UTC).isoformat()
    [unread] = await _split_cycle(context_factory, services, FakeSSH(), ECC)
    services.backend.report_rented_gpu_drop.return_value = NOTIFIED
    [retry] = await _split_cycle(context_factory, services, FakeSSH(later_read), ECC)

    assert unread["observed_at"] < first["observed_at"]
    for post in (lost, retry):
        assert post["missing_uuids"] == gone and post["first_seen_at"] == first["first_seen_at"]
        assert before <= post["observed_at"] == lost["observed_at"] <= after
    assert await _split_cycle(context_factory, services, FakeSSH(later_read), ECC) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_together", [False, True])
async def test_a_card_back_after_an_unanswered_report_ends_its_loss_at_the_read_that_shows_it(
    context_factory, lost_together
):
    services = _services(None if lost_together else NOTIFIED)
    for _ in range(2):
        await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT if lost_together else SHORT), ECC)
    services.backend.report_rented_gpu_drop.return_value = None
    [both] = await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT), ECC)
    assert both["missing_uuids"] == UUIDS[:2]

    before = datetime.now(UTC).isoformat()
    [back] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    after = datetime.now(UTC).isoformat()
    [retry] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)

    # the backend may have booked `both`: a lower count dated like it would take the second card's credit away
    for post in (back, retry):
        assert post["missing_uuids"] == UUIDS[:1] and post["first_seen_at"] == both["first_seen_at"]
        assert both["observed_at"] < before <= post["observed_at"] == back["observed_at"] <= after


@pytest.mark.asyncio
@pytest.mark.parametrize("next_read, left", [(SHORT, UUIDS[:1]), (FULL, [])])
async def test_a_card_back_after_a_shutdown_cut_the_report_off_ends_its_loss_at_the_read_that_shows_it(
    context_factory, next_read, left
):
    services, healthy = _services(), _report("ok", flags=[])
    report = services.backend.report_rented_gpu_drop
    assert await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT), healthy) == []
    report.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT), healthy)
    lost = report.await_args.kwargs
    assert lost["missing_uuids"] == UUIDS[:2]
    report.side_effect = None
    rented_gpu_drop._LOCAL_MARKS.clear()  # the next process knows only what Redis holds

    before = datetime.now(UTC).isoformat()
    [back] = await _split_cycle(context_factory, services, FakeSSH(next_read), healthy)
    after = datetime.now(UTC).isoformat()

    # the backend may have booked `lost`
    assert (back["state"], back["missing_uuids"]) == ("fault" if left else "recovered", left)
    assert back["first_seen_at"] == lost["first_seen_at"] == lost["observed_at"]
    assert lost["observed_at"] < before <= back["observed_at"] <= after


@pytest.mark.asyncio
async def test_seven_of_eight_cards_back_in_one_read_end_their_loss_there_and_the_eighth_goes_on(context_factory):
    given = f"[{{\"DeviceIDs\":{json.dumps(UUIDS)}}}]"
    none_left = FakeSSH(f"container_pod1|0||{given}\n")
    seven_back = FakeSSH(f"container_pod1|7|{' '.join(UUIDS[1:])}|{given}\n")
    services = _services(None)
    report = services.backend.report_rented_gpu_drop
    for _ in range(2):
        await _cycle(context_factory, services, none_left)
    lost = report.await_args.kwargs
    assert (lost["visible_gpu_count"], lost["missing_uuids"]) == (0, sorted(UUIDS))

    before = datetime.now(UTC).isoformat()
    await _cycle(context_factory, services, seven_back)
    back = report.await_args.kwargs
    after = datetime.now(UTC).isoformat()
    await _cycle(context_factory, services, seven_back)
    retry = report.await_args.kwargs

    # the backend counts eight cards from `first_seen_at` and one from the read that shows seven back
    assert report.await_count == 3
    for post in (back, retry):
        assert (post["visible_gpu_count"], post["missing_uuids"]) == (7, UUIDS[:1])
        assert post["first_seen_at"] == lost["first_seen_at"] == lost["observed_at"]
        assert before <= post["observed_at"] == back["observed_at"] <= after


@pytest.mark.asyncio
async def test_a_card_back_before_any_report_of_the_loss_does_not_move_the_start_of_the_other(context_factory):
    services = _services()
    await _split_cycle(context_factory, services, FakeSSH(FULL), ECC)
    before = datetime.now(UTC).isoformat()
    assert await _split_cycle(context_factory, services, FakeSSH(NONE_LEFT), ECC) == []
    after = datetime.now(UTC).isoformat()
    [loss] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    assert loss["missing_uuids"] == UUIDS[:1] and before <= loss["observed_at"] == loss["first_seen_at"] <= after


@pytest.mark.asyncio
@pytest.mark.parametrize("status, prior_fault", [("RUNNING", False), ("REBOOT_PENDING", True), ("REBOOT_FAILED", True)])
async def test_one_short_read_does_not_hide_a_new_fault_while_devices_are_unread(context_factory, status, prior_fault):
    services = _services()
    if prior_fault:
        other = _report("flagged", flags=[f"gpu 2 ({UUIDS[2]}): row remap failed"])
        await _split_cycle(context_factory, services, FakeSSH(FULL), other)
    before = datetime.now(UTC).isoformat()
    assert await _split_cycle(context_factory, services, FakeSSH(SHORT), MEMORY_UNREAD) == []
    after = datetime.now(UTC).isoformat()

    # A stopped container has no reading and a rebooting pod is skipped altogether.
    ssh = FakeSSH() if status == "RUNNING" else FakeSSH(FULL)
    [fault] = await _split_cycle(context_factory, services, ssh, ECC, status)
    assert fault["faults"] == [FAULT_ECC_UNCORRECTED] and UUIDS[3] in fault["missing_uuids"]

    # the loss still counts from the first short read: the fault sent in between carries no later time
    [loss] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    assert loss["faults"] == [FAULT_BELOW_RENTED] and before <= loss["first_seen_at"] <= after
    assert fault["observed_at"] < loss["observed_at"] == loss["first_seen_at"]


@pytest.mark.asyncio
async def test_a_card_fault_after_a_host_loss_is_sent_and_ends_its_credit_only_when_the_devices_are_back(context_factory):
    services = _services()
    [host] = await _split_cycle(context_factory, services, FakeSSH(SHORT), MEMORY_UNREAD, listed=UUIDS[:-1])
    [unread] = await _split_cycle(context_factory, services, FakeSSH(), ECC)
    assert unread["faults"] == [FAULT_ECC_UNCORRECTED] and unread["observed_at"] < host["observed_at"]
    assert await _split_cycle(context_factory, services, FakeSSH(), ECC) == []
    [back] = await _split_cycle(context_factory, services, FakeSSH(FULL), ECC)
    assert back["faults"] == [FAULT_ECC_UNCORRECTED] and back["observed_at"] > host["observed_at"]
    assert await _split_cycle(context_factory, services, FakeSSH(FULL), ECC) == []


@pytest.mark.asyncio
async def test_an_unread_cycle_between_two_short_reads_does_not_move_the_start_of_the_container_loss(context_factory):
    services = _services(None)
    [first] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)
    services.backend.report_rented_gpu_drop.return_value = NOTIFIED
    [retry] = await _split_cycle(context_factory, services, FakeSSH(error=OSError("ssh gone")), ECC)
    assert retry["faults"] == first["faults"] and retry["observed_at"] < first["observed_at"]
    unread = await _split_cycle(context_factory, services, FakeSSH(error=OSError("ssh gone")), ECC)
    [loss] = await _split_cycle(context_factory, services, FakeSSH(SHORT), ECC)

    # the backend ignores the count of a scrape older than the newest it has: nothing newer goes out in between
    assert unread == [] and first["faults"] == [FAULT_ECC_UNCORRECTED] and loss["faults"] == [FAULT_BELOW_RENTED]
    assert loss["first_seen_at"] == loss["observed_at"] == first["observed_at"]


@pytest.mark.asyncio
async def test_a_pod_holding_every_rented_gpu_reports_nothing(context_factory):
    services = _services()

    result = await _cycle(context_factory, services, FakeSSH("container_pod1|8\n"))

    assert result.event.reason_code == Msg.OK.reason
    services.backend.report_rented_gpu_drop.assert_not_awaited()


def test_a_pod_short_of_part_of_its_share_names_and_counts_only_its_missing_cards():
    pod = rented_gpu_drop.RentedPod(pod_id="p", container_name="c", gpu_count=2, status="RUNNING")
    given = '[{"Driver":"","Count":0,"DeviceIDs":["GPU-a","GPU-b"],"Capabilities":[["gpu"]]}]'
    devices = rented_gpu_drop._pod_devices(["1", " GPU-a", given])

    drop = rented_gpu_drop.pod_devices_short(pod, devices, rented_total=2, nvml_count=8)

    # on a split node the backend ties a named card to this renter's share
    assert (drop.expected, drop.visible, drop.pod_devices, drop.missing_uuids) == (8, 7, 1, ["GPU-b"])
    assert rented_gpu_drop.pod_devices_short(pod, None, rented_total=2, nvml_count=8) is None
    full = rented_gpu_drop._pod_devices(["2", "GPU-a GPU-b", given])
    assert rented_gpu_drop.pod_devices_short(pod, full, rented_total=2, nvml_count=8) is None


def test_a_card_is_named_only_when_every_device_node_was_named():
    given = '[{"DeviceIDs":["GPU-a","GPU-b"]}]'

    # one device node the driver table did not name: which given card is absent is unknown
    assert rented_gpu_drop._pod_devices(["1", "", given]).missing_uuids == []
    # `--gpus all` names no card
    assert rented_gpu_drop._pod_devices(["0", "", '[{"Count":-1,"DeviceIDs":null}]']).missing_uuids == []
    assert rented_gpu_drop._pod_devices(["0", "", "null"]).missing_uuids == []
    assert rented_gpu_drop._pod_devices(["x"]) is None


def test_the_host_read_is_valid_shell():
    import subprocess

    cmd = rented_gpu_drop._POD_DEVICES_READ.format(names="a b")
    assert subprocess.run(["bash", "-n", "-c", cmd]).returncode == 0
    assert subprocess.run(["sh", "-n", "-c", cmd]).returncode == 0
