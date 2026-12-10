"""DAH-4547 - HardwareIdentityCheck: DMI overlay, an NVML GPU the kernel does not list, DMI drift."""
from __future__ import annotations

import json
from dataclasses import replace
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.nvidia_devices import KernelGpuView
from neurons.validators.src.services.task.checks import hardware_identity
from neurons.validators.src.services.task.checks.gpu_identity import CARDS_MAX
from neurons.validators.src.services.task.checks.hardware_identity import (
    BOOT_ID_PATH,
    DMI_ID_PATH,
    HW_ID_BOOT_FS_SEPARATOR,
    HW_ID_BOOT_SEPARATOR,
    HW_ID_BOOT_VALUE_SEPARATOR,
    HW_ID_FS_SEPARATOR,
    HW_ID_KEY_PREFIX,
    HW_ID_VALUES_SEPARATOR,
    HardwareIdentityCheck,
    dmi_overlay_findings,
    dmi_overlay_findings_from_snapshot,
    gpu_sources_disagree,
    trusted_boot_id,
)
from neurons.validators.src.services.task.messages import HardwareIdentityMessages as Msg, render_message
from neurons.validators.src.services.task.pipeline import CheckResult, Pipeline
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from tests.helpers import build_services, build_state, default_executor

SYSFS_ROW = f"{DMI_ID_PATH}/product_uuid sysfs\n{DMI_ID_PATH}/product_uuid|regular file\n"
SYS_MOUNT = "25 20 0:22 / /sys ro,nosuid - sysfs sysfs ro\n"
PROC_MOUNT = "30 20 0:5 / /proc rw,nosuid - proc proc rw\n"
# Docker's read-only bind of the same procfs subtree
PROC_SYS_RO = "31 30 0:5 /sys /proc/sys ro,nosuid - proc proc rw\n"
PROC_FILE = "proc\nregular empty file\n"
B1, B2, B3 = (f"{n}1234567-89ab-cdef-0123-456789abcdef" for n in "123")


def test_clean_sysfs_has_no_overlay():
    assert dmi_overlay_findings(SYS_MOUNT, SYSFS_ROW) == []


def test_bind_mounted_file_over_dmi_is_an_overlay():
    mount = f"40 25 259:2 /tmp/.uuid {DMI_ID_PATH}/product_uuid ro - ext4 /dev/nvme0n1p2 rw\n"
    assert dmi_overlay_findings(SYS_MOUNT + mount, SYSFS_ROW) == [f"{DMI_ID_PATH}/product_uuid ext4"]


def test_file_on_tmpfs_or_symlink_is_an_overlay():
    rows = f"{DMI_ID_PATH}/product_uuid tmpfs\n{DMI_ID_PATH}/board_serial|symbolic link\n"
    assert dmi_overlay_findings("", rows) == [
        f"{DMI_ID_PATH}/product_uuid tmpfs",
        f"{DMI_ID_PATH}/board_serial symbolic link",
    ]


def test_snapshot_file_rows_are_the_ones_the_old_read_stats():
    # the old read stats four DMI files; a snapshot row for another one adds no finding it never named
    overlay = {
        "mountinfo": [],
        "files": [{"path": f"{DMI_ID_PATH}/board_vendor", "kind": "file", "fstype": "tmpfs"}],
    }
    assert dmi_overlay_findings_from_snapshot(overlay) == []


def test_a_snapshot_symlink_is_named_as_the_old_stat_read_names_it():
    overlay = {
        "mountinfo": [],
        "files": [{"path": f"{DMI_ID_PATH}/product_uuid", "kind": "symlink", "fstype": "sysfs"}],
    }
    assert dmi_overlay_findings_from_snapshot(overlay) == [
        f"{DMI_ID_PATH}/product_uuid symbolic link"
    ]


def test_gpu_sources_disagree():
    assert gpu_sources_disagree(["GPU-a"], ["GPU-b"]) is True
    assert gpu_sources_disagree(["GPU-a", "GPU-b"], ["GPU-a"]) is True
    assert gpu_sources_disagree(["GPU-a"], ["GPU-a"]) is False
    assert gpu_sources_disagree(["GPU-a"], None) is False  # unreadable kernel list decides nothing


def test_kernel_gpu_the_node_does_not_report_is_not_a_disagreement():
    assert gpu_sources_disagree(["GPU-a"], ["GPU-a", "GPU-b"]) is False


def _ctx(
    context_factory,
    *,
    stdout,
    ssh=None,
    kernel=("GPU-a",),
    reported="GPU-a",
    redis=None,
    rented_data=None,
    executor=None,
    gpu_identity=None,
    kernel_minors=None,
    kernel_pcis=None,
    security_snapshot=None,
    kernel_read_failed=False,
):
    async def run(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")

    state = build_state(
        gpu_uuids=reported,
        kernel_gpu_uuids=list(kernel) if kernel is not None else None,
        kernel_gpu_uuids_read_attempted=True,
        kernel_gpu_read_failed=kernel_read_failed,
        kernel_gpu_minors=kernel_minors,
        kernel_gpu_pcis=kernel_pcis,
        gpu_identity=gpu_identity,
        rented_data=rented_data,
        security_snapshot=security_snapshot,
    )
    services = build_services(redis=redis) if redis is not None else build_services()
    return context_factory(
        state=state, ssh=ssh or SimpleNamespace(run=run), services=services, executor=executor or default_executor()
    )


def _boot(boot, boot_mounts=PROC_MOUNT, boot_file=PROC_FILE):
    return f"\n{boot_mounts}{HW_ID_BOOT_FS_SEPARATOR}\n{boot_file}{HW_ID_BOOT_VALUE_SEPARATOR}\n{boot}\n"


def _stdout(mounts=SYS_MOUNT, rows=SYSFS_ROW, values="uuid-1|serial-1|", boot=None, **boot_layout):
    out = f"{mounts}{HW_ID_FS_SEPARATOR}\n{rows}{HW_ID_VALUES_SEPARATOR}\n{values}"
    return out if boot is None else f"{out}\n{HW_ID_BOOT_SEPARATOR}{_boot(boot, **boot_layout)}"


async def _run(ctx):
    return await HardwareIdentityCheck().run(ctx)


@pytest.mark.asyncio
async def test_clean_host_passes_and_logs_fingerprint(context_factory):
    result = await _run(_ctx(context_factory, stdout=_stdout()))
    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason
    assert result.event.what_we_saw["gpu_fingerprint"]
    assert result.event.what_we_saw["kernel_view_source"] == "container"


@pytest.mark.asyncio
async def test_dmi_overlay_fails(context_factory):
    stdout = _stdout(rows=f"{DMI_ID_PATH}/product_uuid tmpfs\n")
    result = await _run(_ctx(context_factory, stdout=stdout))
    assert result.passed is False
    assert result.event.reason_code == Msg.SPOOFED.reason
    assert result.event.what_we_saw["findings"] == ["dmi_overlaid"]


@pytest.mark.asyncio
async def test_nvml_gpu_missing_from_kernel_fails(context_factory):
    result = await _run(_ctx(context_factory, stdout=_stdout(), kernel=("GPU-b",)))
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["gpu_sources_disagree"]


def _container_with_one_of_two_cards(context_factory, monkeypatch, *, host_uuids):
    async def read_host_view(ssh, *, host_view=False):
        assert host_view is True
        return KernelGpuView(uuids=host_uuids, foreign_mounts=[])

    monkeypatch.setattr(hardware_identity, "read_kernel_gpu_view", read_host_view)
    return _ctx(context_factory, stdout=_stdout(), kernel=("GPU-a",), reported="GPU-a,GPU-b")


@pytest.mark.asyncio
async def test_container_given_some_of_the_host_cards_passes_on_the_host_list(context_factory, monkeypatch):
    ctx = _container_with_one_of_two_cards(context_factory, monkeypatch, host_uuids=["GPU-a", "GPU-b"])
    result = await _run(ctx)
    assert result.passed is True
    assert result.event.what_we_saw["host_kernel_gpu_uuids"] == ["GPU-a", "GPU-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("host_uuids", [["GPU-a"], None])
async def test_nvml_gpu_missing_from_the_host_list_too_fails(context_factory, monkeypatch, host_uuids):
    ctx = _container_with_one_of_two_cards(context_factory, monkeypatch, host_uuids=host_uuids)
    result = await _run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["gpu_sources_disagree"]


@pytest.mark.asyncio
async def test_dmi_change_under_same_gpus_is_flagged(context_factory):
    ctx = _ctx(context_factory, stdout=_stdout(values="uuid-1|serial-1|"))
    redis = ctx.services.redis
    assert (await _run(ctx)).passed is True

    result = await _run(_ctx(context_factory, stdout=_stdout(values="uuid-2|serial-1|"), redis=redis))
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["dmi_changed_under_same_gpus"]


async def _seen(context_factory, redis, dmi, boot, **boot_layout):
    """One check of the node with this DMI identity and boot id; True when it passed."""
    ctx = _ctx(context_factory, stdout=_stdout(values=dmi, boot=boot, **boot_layout), redis=redis)
    return (await _run(ctx)).passed


@pytest.fixture
def redis():
    return build_services().redis


A, B = "uuid-1|serial-1|", "uuid-2|serial-1|"


@pytest.mark.asyncio
@pytest.mark.parametrize(("boot_after", "passes"), [(B1, False), (B2, True)])
async def test_a_dmi_change_with_a_fresh_trusted_boot_id_is_a_restart(context_factory, redis, boot_after, passes):
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, boot_after) is passes


@pytest.mark.asyncio
async def test_a_return_to_an_earlier_identity_and_boot_id_is_flagged(context_factory, redis):
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, B2)
    assert await _seen(context_factory, redis, A, B1) is False


@pytest.mark.asyncio
async def test_every_fresh_boot_id_is_a_restart(context_factory, redis):
    for n in range(10):
        assert await _seen(context_factory, redis, (A, B)[n % 2], f"{n:08x}-89ab-cdef-0123-456789abcdef")


@pytest.mark.asyncio
async def test_a_boot_id_seen_without_a_dmi_change_is_remembered(context_factory, redis):
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, A, B2)
    assert await _seen(context_factory, redis, B, B1) is False


@pytest.mark.asyncio
async def test_an_existing_records_boot_id_seeds_the_history(context_factory, redis):
    key = f"{HW_ID_KEY_PREFIX}:{default_executor().uuid}"
    await redis.set(key, json.dumps({"gpus": ["GPU-a"], "dmi": A, "boot": B1}))
    assert await _seen(context_factory, redis, B, B1) is False
    assert json.loads(await redis.get(key))["boots"] == [B1]


@pytest.mark.asyncio
async def test_a_record_without_boot_history_keeps_flagging_a_dmi_change(context_factory, redis):
    key = f"{HW_ID_KEY_PREFIX}:{default_executor().uuid}"
    await redis.set(key, json.dumps({"gpus": ["GPU-a"], "dmi": A}))
    assert await _seen(context_factory, redis, B, B2) is False
    assert json.loads(await redis.get(key))["boots"] == [B2]


@pytest.mark.asyncio
@pytest.mark.parametrize("boot", ["", "not-a-boot-id", B2.upper()])
async def test_a_missing_or_invalid_boot_id_excuses_nothing(context_factory, redis, boot):
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, boot) is False


@pytest.mark.parametrize(
    ("boot_mounts", "boot_file"),
    [
        # a file bound over the boot id
        (PROC_MOUNT + f"40 30 259:2 /tmp/boot {BOOT_ID_PATH} ro - ext4 /dev/nvme0n1p2 rw\n", "ext4\nregular file\n"),
        # a procfs file that changes on every read, bound over the boot id
        (PROC_MOUNT + f"40 30 0:5 /sys/kernel/random/uuid {BOOT_ID_PATH} ro - proc proc rw\n", PROC_FILE),
        # a parent replaced by another filesystem
        (PROC_MOUNT + "40 30 0:60 / /proc/sys/kernel tmpfs rw - tmpfs tmpfs rw\n", "tmpfs\nregular file\n"),
        # a parent replaced by another procfs subtree
        (PROC_MOUNT + "40 30 0:5 /sys/vm /proc/sys/kernel ro - proc proc rw\n", PROC_FILE),
        # no mount listing
        ("", PROC_FILE),
    ],
)
def test_a_boot_id_not_served_by_procfs_is_not_trusted(boot_mounts, boot_file):
    assert trusted_boot_id(_boot(B1, boot_mounts, boot_file)) == ""


@pytest.mark.parametrize("boot_mounts", [PROC_MOUNT, PROC_MOUNT + PROC_SYS_RO])
def test_a_normal_procfs_layout_is_trusted(boot_mounts):
    assert trusted_boot_id(_boot(B1, boot_mounts)) == B1


@pytest.mark.asyncio
async def test_an_overlaid_boot_id_excuses_nothing_and_is_not_remembered(context_factory, redis):
    overlay = PROC_MOUNT + "40 30 0:60 / /proc/sys/kernel tmpfs rw - tmpfs tmpfs rw\n"
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, A, B2, boot_mounts=overlay)  # unchanged DMI: no new failure
    assert await _seen(context_factory, redis, B, B2, boot_mounts=overlay) is False
    assert await _seen(context_factory, redis, B, B2)  # B2 was never remembered, so the trusted read is fresh


@pytest.mark.asyncio
async def test_unreadable_host_passes(context_factory):
    async def run(cmd, *args, **kwargs):
        raise OSError("ssh closed")

    ctx = context_factory(
        state=build_state(gpu_uuids="GPU-a", kernel_gpu_uuids_read_attempted=True), ssh=SimpleNamespace(run=run)
    )
    result = await _run(ctx)
    assert result.passed is True


class _Next:
    check_id = "test.next"
    fatal = True

    def __init__(self):
        self.ran = False

    async def run(self, ctx):
        self.ran = True
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id))


def _rented(executor):
    return RentedExecutorsResponse(
        executors={
            executor.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=executor.address,
                executor_ip_port=str(executor.port),
                pods=[RentedPod(pod_id="pod-1", container_name="pod_p1")],
            )
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [True, False])
async def test_finding_is_fatal_only_without_a_live_rental(context_factory, rented):
    executor = default_executor()
    ctx = _ctx(
        context_factory,
        stdout=_stdout(rows=f"{DMI_ID_PATH}/product_uuid tmpfs\n"),
        rented_data=_rented(executor) if rented else None,
        executor=executor,
    )
    result = await _run(ctx)
    assert result.passed is False
    assert result.fatal is (not rented)
    assert result.updates == {"hardware_identity_passed": False}

    nxt = _Next()
    await Pipeline(checks=[HardwareIdentityCheck(), nxt], sink=AsyncMock()).run(ctx)
    assert nxt.ran is rented  # with a live pod the pipeline goes on to TenantEnforcementCheck


@pytest.mark.asyncio
async def test_a_dmi_change_stays_a_finding_when_the_session_drops_while_the_new_identity_is_stored(context_factory):
    """Review 4491939660 on #2080: the check stores the new identity before it returns, so a replay on a fresh
    session would compare against it and pass."""
    first = _ctx(context_factory, stdout=_stdout(values="uuid-1|serial-1|"))
    redis = first.services.redis
    assert (await _run(first)).passed is True

    ctx = _ctx(context_factory, stdout=_stdout(values="uuid-2|serial-1|"), redis=redis)  # same GPU UUIDs
    closed = []
    ctx.ssh.is_closed = lambda: bool(closed)
    set_ = redis.set

    async def set_then_drop(*args, **kwargs):
        await set_(*args, **kwargs)
        closed.append(1)

    redis.set = set_then_drop
    reconnect = AsyncMock()

    _, events, after = await Pipeline(checks=[HardwareIdentityCheck()], sink=AsyncMock(), reconnect=reconnect).run(
        ctx
    )

    assert not reconnect.called
    assert Msg.SPOOFED.reason in [e.reason_code for e in events]
    assert after.hardware_identity_passed is False


@pytest.mark.asyncio
async def test_a_return_to_an_earlier_identity_holds_the_node_through_the_checks_after_it(context_factory, redis):
    """A second machine answered for one check, then the first came back (26-27 Nov 2026); every
    check after the return passed again and re-listed it. A return to an identity already seen holds the node."""
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, B1) is False
    assert await _seen(context_factory, redis, A, B1) is False

    ctx = _ctx(context_factory, stdout=_stdout(values=A, boot=B1), redis=redis)
    result = await _run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["machines_alternate_behind_node"]
    assert result.event.what_we_saw["alternation_hold"]["since"] > 0


@pytest.mark.asyncio
async def test_one_change_to_a_new_identity_is_flagged_once_and_holds_nothing(context_factory, redis):
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, B1) is False
    assert await _seen(context_factory, redis, B, B1)


@pytest.mark.asyncio
async def test_a_record_without_identity_history_is_seeded_with_its_identity(context_factory, redis):
    await redis.set(f"{HW_ID_KEY_PREFIX}:{default_executor().uuid}", json.dumps({"gpus": ["GPU-a"], "dmi": A}))
    assert await _seen(context_factory, redis, B, B1) is False
    assert await _seen(context_factory, redis, A, B1) is False
    assert await _seen(context_factory, redis, A, B1) is False


@pytest.mark.asyncio
async def test_a_short_host_list_stands_and_the_host_is_not_read_again(context_factory, monkeypatch):
    # DAH-7076 review: the cycle's list is already the host's; a later fuller read must not override it
    ctx = _container_with_one_of_two_cards(context_factory, monkeypatch, host_uuids=["GPU-a", "GPU-b"])
    ctx = ctx.model_copy(update={"state": replace(ctx.state, kernel_gpu_view_source="host_pid1_root")})

    async def no_second_read(ssh, *, host_view=False):
        raise AssertionError("the host list is read once per cycle")

    monkeypatch.setattr(hardware_identity, "read_kernel_gpu_view", no_second_read)
    result = await _run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["gpu_sources_disagree"]
    assert result.event.what_we_saw["kernel_view_source"] == "host_pid1_root"


@pytest.mark.asyncio
async def test_the_whole_host_list_of_the_same_read_is_the_host_evidence(
    context_factory, monkeypatch
):
    # review 6053925574: the cycle's list is this executor's cards; the same read's whole host list is the evidence
    ctx = _container_with_one_of_two_cards(
        context_factory, monkeypatch, host_uuids=["GPU-a", "GPU-b"]
    )
    state = replace(
        ctx.state,
        kernel_gpu_view_source="host_pid1_root",
        host_all_kernel_gpu_uuids=["GPU-b", "GPU-a"],
    )
    ctx = ctx.model_copy(update={"state": state})

    async def no_second_read(ssh, *, host_view=False):
        raise AssertionError("the host list is read once per cycle")

    monkeypatch.setattr(hardware_identity, "read_kernel_gpu_view", no_second_read)
    result = await _run(ctx)
    assert result.event.what_we_saw["host_kernel_gpu_uuids"] == ["GPU-a", "GPU-b"]
    assert "gpu_sources_disagree" not in result.event.what_we_saw["findings"]
def _identity_card(**overrides):
    card = {
        "uuid": "GPU-a",
        "pci": "0000:00:1b.0",
        "minor": 0,
        "dev_node_present": True,
        "sources": {"nvml": {"status": "agree", "uuid": "GPU-a", "pci": "0000:00:1b.0"}},
    }
    card.update(overrides)
    return card


def _identity(*cards):
    return {"cards": list(cards), "nvidia_module_present": True, "proc_driver_present": True}


@pytest.mark.asyncio
async def test_identity_block_matches_the_container_kernel(context_factory):
    ctx = _ctx(
        context_factory,
        stdout=_stdout(),
        gpu_identity=_identity(_identity_card()),
        kernel_minors={"GPU-a": 0},
        kernel_pcis={"GPU-a": "0000:00:1b.0"},
    )

    result = await _run(ctx)

    assert result.passed is True
    assert result.event.what_we_saw["identity_findings"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "reason", "detail"),
    [
        ("minor", 7, "identity_minor_mismatch", "block minor 7, kernel minor 0"),
        (
            "pci",
            "0000:00:2f.0",
            "identity_pci_mismatch",
            "block pci 0000:00:2f.0, kernel pci 0000:00:1b.0",
        ),
        ("dev_node_present", False, "identity_dev_node_missing", "/dev/nvidia0 missing"),
    ],
)
async def test_identity_mismatch_follows_shadow_and_enforce(
    context_factory, monkeypatch, caplog, field, value, reason, detail
):
    kwargs = dict(
        stdout=_stdout(),
        gpu_identity=_identity(_identity_card(**{field: value})),
        kernel_minors={"GPU-a": 0},
        kernel_pcis={"GPU-a": "0000:00:1b.0"},
    )

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    with caplog.at_level(logging.WARNING, logger=hardware_identity.__name__):
        shadow = await _run(_ctx(context_factory, **kwargs))
    assert shadow.passed is True
    assert shadow.event.what_we_saw["identity_findings"] == [reason]
    assert any(reason in record.getMessage() for record in caplog.records)
    assert any(detail in record.getMessage() for record in caplog.records)
    assert detail not in str(shadow.event.what_we_saw)

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    enforced = await _run(_ctx(context_factory, **kwargs))
    assert enforced.passed is False
    assert reason in enforced.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_a_card_with_no_minor_has_no_dev_node_finding(context_factory):
    result = await _run(
        _ctx(
            context_factory,
            stdout=_stdout(),
            gpu_identity=_identity(_identity_card(dev_node_present=False, minor=None)),
        )
    )

    assert result.passed is True
    assert result.event.what_we_saw["identity_findings"] == []


@pytest.mark.asyncio
async def test_a_card_nvml_does_not_name_has_no_dev_node_finding(context_factory):
    card = _identity_card(dev_node_present=False, sources={"nvml": None})

    result = await _run(
        _ctx(
            context_factory,
            stdout=_stdout(),
            gpu_identity=_identity(card),
            kernel_minors={"GPU-a": 0},
            kernel_pcis={"GPU-a": "0000:00:1b.0"},
        )
    )

    assert result.passed is True
    assert result.event.what_we_saw["identity_findings"] == []


@pytest.mark.asyncio
async def test_identity_cards_beyond_the_limit_are_not_walked(context_factory):
    cards = [_identity_card() for _ in range(CARDS_MAX)]
    cards.append(_identity_card(uuid="GPU-late"))

    result = await _run(
        _ctx(
            context_factory,
            stdout=_stdout(),
            gpu_identity=_identity(*cards),
            kernel_minors={"GPU-a": 0},
            kernel_pcis={"GPU-a": "0000:00:1b.0"},
        )
    )

    assert result.passed is True
    assert result.event.what_we_saw["identity_findings"] == []


@pytest.mark.asyncio
async def test_identity_uuid_not_in_the_container_kernel_follows_the_mode(context_factory, monkeypatch):
    kwargs = dict(
        stdout=_stdout(),
        gpu_identity=_identity(_identity_card(uuid="GPU-z")),
        kernel_minors={"GPU-a": 0},
        kernel_pcis={"GPU-a": "0000:00:1b.0"},
    )

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    shadow = await _run(_ctx(context_factory, **kwargs))
    assert shadow.passed is True
    assert shadow.event.what_we_saw["identity_findings"] == [
        "identity_uuid_not_in_container_kernel"
    ]

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    enforced = await _run(_ctx(context_factory, **kwargs))
    assert enforced.passed is False
    assert "identity_uuid_not_in_container_kernel" in enforced.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_an_unknown_block_minor_is_not_a_mismatch(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    ctx = _ctx(
        context_factory,
        stdout=_stdout(),
        gpu_identity=_identity(_identity_card(minor=None)),
        kernel_minors={"GPU-a": 0},
        kernel_pcis={"GPU-a": "0000:00:1b.0"},
    )

    result = await _run(ctx)

    assert result.passed is True
    assert result.event.what_we_saw["identity_findings"] == []


class _DispatchSSH:
    """The snapshot path's one read (the uncarried host facts) and the old path's whole read."""

    def __init__(self, full: str = "", mounts: str = "", boot: str = ""):
        self.full, self.mounts, self.boot, self.commands = full, mounts, boot, []

    async def run(self, cmd, *args, **kwargs):
        self.commands.append(cmd)
        stdout = self.full
        if cmd == hardware_identity.HW_ID_UNCARRIED_CMD:
            stdout = f"{self.mounts}{HW_ID_BOOT_SEPARATOR}{self.boot}"
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")


def _security_snapshot(*, dmi=None, overlay=None) -> dict:
    snapshot = {
        "dmi": {
            "product_uuid": "uuid-1",
            "board_serial": "serial-1",
            "sys_vendor": "Supermicro",
            "product_name": "SYS-420GP-TNR",
            "bios_version": "2.1",
        }
        if dmi is None
        else dmi,
        "dmi_overlay": {"mountinfo": [], "files": []} if overlay is None else overlay,
    }
    return {"snapshot": snapshot, "nonce": "n", "build_sha": "abc1234", "round_trip_ms": 1}


def _healthy_overlay() -> dict:
    return {
        "mountinfo": [],
        "files": [
            {"path": f"{DMI_ID_PATH}/{name}", "kind": "file", "fstype": "sysfs"}
            for name in ("product_uuid", "board_serial")
        ],
    }


@pytest.mark.asyncio
async def test_the_snapshot_path_matches_the_ssh_path_on_a_healthy_host(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", False)
    old = await _run(_ctx(context_factory, stdout=_stdout()))

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    ssh = _DispatchSSH()
    new = await _run(
        _ctx(
            context_factory,
            stdout="",
            ssh=ssh,
            security_snapshot=_security_snapshot(overlay=_healthy_overlay()),
        )
    )

    assert new.passed is old.passed
    assert new.event.model_dump(exclude={"trace_id", "when"}) == old.event.model_dump(exclude={"trace_id", "when"})
    assert ssh.commands == [hardware_identity.HW_ID_UNCARRIED_CMD]


@pytest.mark.asyncio
async def test_the_snapshot_path_matches_the_ssh_path_on_an_overlaid_host(context_factory, monkeypatch):
    rows = f"{DMI_ID_PATH}/product_uuid tmpfs\n"
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", False)
    old = await _run(_ctx(context_factory, stdout=_stdout(rows=rows)))

    overlay = {
        "mountinfo": [],
        "files": [{"path": f"{DMI_ID_PATH}/product_uuid", "kind": "file", "fstype": "tmpfs"}],
    }
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    new = await _run(
        _ctx(
            context_factory,
            stdout="",
            ssh=_DispatchSSH(),
            security_snapshot=_security_snapshot(overlay=overlay),
        )
    )

    assert new.passed is old.passed is False
    assert new.event.model_dump(exclude={"trace_id", "when"}) == old.event.model_dump(exclude={"trace_id", "when"})
    assert new.event.reason_code == Msg.SPOOFED.reason
    assert new.event.what_we_saw["findings"] == ["dmi_overlaid"]
    assert new.event.what_we_saw["dmi_overlays"] == [f"{DMI_ID_PATH}/product_uuid tmpfs"]


@pytest.mark.asyncio
async def test_a_mount_over_the_dmi_directory_is_the_same_overlay_on_both_paths(context_factory, monkeypatch):
    mount = f"40 25 259:2 /tmp/.uuid {DMI_ID_PATH}/product_uuid ro - ext4 /dev/nvme0n1p2 rw\n"
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", False)
    old = await _run(_ctx(context_factory, stdout=_stdout(mounts=SYS_MOUNT + mount)))

    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    new = await _run(
        _ctx(
            context_factory,
            stdout="",
            ssh=_DispatchSSH(),
            security_snapshot=_security_snapshot(overlay={"mountinfo": [mount.strip()], "files": []}),
        )
    )

    assert new.passed is old.passed is False
    assert new.event.model_dump(exclude={"trace_id", "when"}) == old.event.model_dump(exclude={"trace_id", "when"})
    assert new.event.what_we_saw["dmi_overlays"] == [f"{DMI_ID_PATH}/product_uuid ext4"]


@pytest.mark.asyncio
async def test_the_snapshot_path_keeps_the_real_path_mount_evidence(context_factory, monkeypatch):
    bind = f"40 25 259:2 /tmp/.uuid /sys/devices/virtual/dmi/id/product_uuid ro - ext4 /dev/nvme0n1p2 rw\n"
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", False)
    old = await _run(_ctx(context_factory, stdout=_stdout(mounts=SYS_MOUNT + bind)))

    # the snapshot names only the class directory, so this mount is not in its own mount lines
    overlay = {
        "mountinfo": [],
        "files": [{"path": f"{DMI_ID_PATH}/product_uuid", "kind": "file", "fstype": "sysfs"}],
    }
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    new = await _run(
        _ctx(
            context_factory,
            stdout="",
            ssh=_DispatchSSH(mounts=bind),
            security_snapshot=_security_snapshot(overlay=overlay),
        )
    )

    assert new.passed is old.passed is False
    assert new.event.model_dump(exclude={"trace_id", "when"}) == old.event.model_dump(exclude={"trace_id", "when"})
    assert new.event.what_we_saw["dmi_overlays"] == ["/sys/devices/virtual/dmi/id/product_uuid ext4"]


@pytest.mark.asyncio
async def test_the_snapshot_path_keeps_the_boot_id_proof(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    ctx = _ctx(
        context_factory,
        stdout="",
        ssh=_DispatchSSH(boot=_boot(B1)),
        security_snapshot=_security_snapshot(overlay=_healthy_overlay()),
    )

    result = await _run(ctx)

    assert result.passed is True
    record = json.loads(await ctx.services.redis.get(f"{HW_ID_KEY_PREFIX}:{default_executor().uuid}"))
    assert record["boots"] == [B1]


@pytest.mark.asyncio
async def test_the_flag_off_path_reads_the_host_not_the_stored_snapshot(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", False)
    ssh = _DispatchSSH(full=_stdout(rows=f"{DMI_ID_PATH}/product_uuid tmpfs\n"))
    result = await _run(
        _ctx(
            context_factory,
            stdout="",
            ssh=ssh,
            security_snapshot=_security_snapshot(overlay=_healthy_overlay()),
        )
    )

    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["dmi_overlaid"]
    assert ssh.commands == [hardware_identity.HW_ID_CMD]


@pytest.mark.asyncio
async def test_the_snapshot_path_falls_back_to_the_ssh_read_without_a_snapshot(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_LIUMD_SECURITY", True)
    ssh = _DispatchSSH(full=_stdout())
    result = await _run(_ctx(context_factory, stdout="", ssh=ssh))

    assert result.passed is True
    assert ssh.commands == [hardware_identity.HW_ID_CMD]


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "passes"), [("shadow", True), ("enforce", False)])
async def test_a_node_with_no_kernel_gpu_list_fails_only_when_enforced(context_factory, monkeypatch, mode, passes):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_KERNEL_GPU_UUID_MODE", mode)
    result = await _run(_ctx(context_factory, stdout=_stdout(), kernel=None))
    assert result.passed is passes
    if not passes:
        assert result.event.reason_code == Msg.KERNEL_GPU_UUIDS_MISSING.reason
        assert result.updates == {"hardware_identity_passed": False, "kernel_gpu_uuids_missing": True}


@pytest.mark.asyncio
async def test_an_honest_node_passes_with_the_kernel_gpu_list_enforced(context_factory, monkeypatch):
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_KERNEL_GPU_UUID_MODE", "enforce")
    result = await _run(_ctx(context_factory, stdout=_stdout()))
    assert result.passed is True


@pytest.mark.asyncio
async def test_the_validators_own_failed_kernel_read_does_not_fail_the_node(context_factory, monkeypatch):
    """Stand 2687-03: one SSH timeout on our kernel read is no evidence about the node."""
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_KERNEL_GPU_UUID_MODE", "enforce")
    result = await _run(_ctx(context_factory, stdout=_stdout(), kernel=None, kernel_read_failed=True))
    assert result.passed is True


@pytest.mark.asyncio
async def test_an_unreadable_kernel_list_still_records_the_identity_and_holds_an_alternating_node(
    context_factory, monkeypatch, redis
):
    """Stand 2687-03: the enforce return skipped the identity write, so a node switching machines during an
    unreadable cycle passed when it switched back; merge-base held it for 30 days."""
    monkeypatch.setattr(hardware_identity.settings, "VALIDATOR_KERNEL_GPU_UUID_MODE", "enforce")

    async def seen(dmi):
        return await _run(_ctx(context_factory, stdout=_stdout(values=dmi, boot=B1), kernel=None, redis=redis))

    assert (await seen(A)).event.reason_code == Msg.KERNEL_GPU_UUIDS_MISSING.reason
    await seen(B)
    result = await seen(A)
    assert result.passed is False
    assert result.event.reason_code == Msg.SPOOFED.reason
    assert result.event.what_we_saw["alternation_hold"]["since"] > 0
