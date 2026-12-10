from __future__ import annotations

from dataclasses import dataclass

from services.const import BATCH_PORT_VERIFICATION_SIZE, MIN_PORT_COUNT

from ..messages import FinalizeMessages as Msg, render_message
from ..pipeline import CheckResult, Context
from .port_count import hidden_from_renters_text, port_count_below_listing_floor, port_floor_what


@dataclass(frozen=True)
class FinalizeInputs:
    score: float
    job_score: float
    score_warning: str | None
    gpu_model: str | None
    gpu_count: int | None
    contract_version: str | None
    sysbox_runtime: bool
    port_floor: dict | None


def finalized_message_fields(facts: FinalizeInputs) -> dict:
    # The terminal message for a completed idle run uses its own scored values and port measurements.
    success = facts.score > 0
    severity = "info" if success else "warning"

    if facts.score_warning:
        remediation = ("No action needed." + facts.score_warning) if success else ("Address issues:" + facts.score_warning)
    else:
        remediation = "No action needed." if success else "Address issues."

    impact = f"Job score={facts.job_score}, actual score={facts.score}"
    what = {
        "gpu_model": facts.gpu_model,
        "gpu_count": facts.gpu_count if facts.gpu_count is not None else 0,
        "contract_version": facts.contract_version,
        "unrented_multiplier": 1,  # kept on the wire; the constant it echoed is gone
        "sysbox_runtime": facts.sysbox_runtime,
    }
    # Only a run exempted from PortCountCheck by a pod that then proved stale gets here below the floor.
    if facts.port_floor is not None:
        port_count_below_floor = facts.port_floor["available_port_count"]
        impact = f"{hidden_from_renters_text(port_count_below_floor)}. {impact}"
        what["port_floor"] = facts.port_floor
        port_floor_fix = (
            f"Only ports that answer among the lowest {BATCH_PORT_VERIFICATION_SIZE} free ports of the "
            f"declared range count: allow at least {MIN_PORT_COUNT} of them through the host firewall and "
            "any port forwarding, or declare only open ports; the next cycle probes them again."
        )
        remediation = f"{remediation} {port_floor_fix}" if facts.score_warning else port_floor_fix

    return {"severity": severity, "impact": impact, "remediation": remediation, "what": what}


class FinalizeCheck:
    """Aggregate pipeline results into the structured log + success flag.

    This check produces the user-facing log message and translates score warnings into
    remediation guidance. Housing it in a dedicated check makes the terminal behaviour
    explicit and easy to review.
    """

    check_id = "pipeline.finalize"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        below_floor = port_count_below_listing_floor(ctx.state)
        facts = FinalizeInputs(
            ctx.score, ctx.job_score, ctx.score_warning, ctx.state.gpu_model, ctx.state.gpu_count,
            ctx.contract_version, ctx.state.sysbox_runtime, port_floor_what(ctx.state, below_floor) if below_floor is not None else None,
        )
        message = finalized_message_fields(facts)
        event = render_message(
            Msg.COMPLETED,
            ctx=ctx,
            check_id=self.check_id,
            **message,
        )

        return CheckResult(
            passed=True,
            event=event,
            updates={
                "success": ctx.score > 0,
                "log_status": message["severity"],
                "log_text": event.event,
            },
        )
