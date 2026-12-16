"""Policies for the measurements that participate in scheduling."""

from datetime import timedelta

from core.config import settings
from services.const import MIN_PORT_COUNT

from ..check_schedule import CheckSchedule, Status
from ..messages import VerifyXMessages
from ..pipeline import CheckResult, Context
from .port_count import PortCountCheck, split_port_shortfall

# A timeout during the scrape leaves Sysbox support for the live port probe to settle.
SYSBOX_TEST_TIMED_OUT = "Test command timed out."


def port_setup_fingerprint(ctx: Context) -> str:
    return f"{ctx.executor.address}|{ctx.executor.port_range}|{ctx.executor.port_mappings}|{ctx.executor.ssh_port}"


class PortSchedule(CheckSchedule):
    def __init__(self):
        super().__init__(
            interval=timedelta(hours=2),
            state_fields=(
                "verified_port_count",
                "verified_port_pairs",
                "probed_port_count",
                "declared_port_count",
                "sysbox_runtime",
            ),
            spec_keys=("verified_ports", "sysbox_runtime"),
        )

    @staticmethod
    def configuration(ctx: Context) -> tuple:
        state = ctx.state
        return (
            port_setup_fingerprint(ctx),
            state.gpu_count,
            state.supports_gpu_splitting,
            state.gpu_splitting_min_count,
            state.sysbox_runtime,
            state.specs.get("sysbox_runtime_scrape_error") == SYSBOX_TEST_TIMED_OUT,
        )

    @staticmethod
    def status(ctx: Context, result: CheckResult) -> Status:
        # Judge the probe by the port count PortCountCheck would publish from it.
        if "state" not in result.updates:
            return Status.UNKNOWN
        probed = ctx.model_copy(update=result.updates)
        state = probed.state
        if state.port_probe_connection_lost or state.port_check_deferred:
            return Status.UNKNOWN
        count, rented, counted = PortCountCheck._count(probed, state.rented_data)
        if rented:
            return Status.UNKNOWN
        if not result.passed or count < MIN_PORT_COUNT or split_port_shortfall(counted):
            return Status.FAIL
        if state.host_runtime_fault or state.dind_probe_error or state.specs.get("port_verify_first_miss"):
            return Status.UNKNOWN
        return Status.PASS


class VerifyXSchedule(CheckSchedule):
    def __init__(self):
        super().__init__(
            interval=timedelta(hours=2),
            network_keys=(
                "verifyx_download_speed",
                "verifyx_upload_speed",
                "ema_verifyx_download_speed",
                "ema_verifyx_upload_speed",
            ),
        )

    @staticmethod
    def configuration(ctx: Context) -> tuple:
        return ctx.executor.address, ctx.state.gpu_model, ctx.state.gpu_count, ctx.state.gpu_uuids

    @staticmethod
    def status(ctx: Context, result: CheckResult) -> Status:
        if result.event.reason_code == VerifyXMessages.NO_TASK_TIME.reason:
            return Status.UNKNOWN
        if not result.passed:
            return Status.FAIL
        if result.event.reason_code != VerifyXMessages.VERIFY_SUCCESS.reason:
            return Status.UNKNOWN
        if (
            result.event.what_we_saw.get("unavailable_speed_readings")
            or result.updates["state"].verifyx_cold_retry is not None
        ):
            return Status.UNKNOWN
        return Status.PASS


class AllCardsSchedule(CheckSchedule):
    def __init__(self):
        super().__init__(measurement_id="matmul.all_cards")

    @staticmethod
    def configuration(ctx: Context) -> tuple | None:
        gpu = ctx.state.specs.get("gpu") or {}
        count = gpu.get("count") or 0
        if not settings.MATMUL_ALLCARDS_CHECK_ENABLED or count <= 1:
            return None
        cards = [(card.get("name"), card.get("uuid")) for card in gpu.get("details") or []]
        if len(cards) != count or not all(model and uuid for model, uuid in cards):
            return None
        return ctx.executor.address, count, cards

    @staticmethod
    def status(ctx: Context, result: CheckResult) -> Status:
        proof = result.all_cards
        if proof is None or not proof.per_card:
            return Status.UNKNOWN
        if not proof.passed:
            return Status.FAIL
        # A failed primary leaves the proof without a verdict, so the next cycle proves again.
        return Status.PASS if result.passed else Status.UNKNOWN
