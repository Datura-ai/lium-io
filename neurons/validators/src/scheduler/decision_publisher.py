import logging
from datetime import UTC, datetime

from clients.backend_client import BackendClient
from pydantic import TypeAdapter

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.due_checks import DueCheck
from scheduler.targets import Node

logger = logging.getLogger(__name__)

# telemetry is not a check, but the backend stores it under the names it had as one
TELEMETRY_CHECK_NAME = "node_telemetry"
TELEMETRY_FAMILY = "telemetry"
TELEMETRY_TARGET_KIND = TargetKind.NODE
TELEMETRY_VERDICT = Verdict.OK


class BackendDecisionPublisher:
    def __init__(self, backend_client: BackendClient) -> None:
        self.backend_client = backend_client

    async def publish_decision(self, due_check: DueCheck, decision: Decision, decided_at: float) -> bool:
        # False when the backend did not record it; the scheduler then publishes the same change on the next run
        executor_id = due_check.target.executor_id
        evidence = None
        if decision.evidence is not None:
            evidence = TypeAdapter(type(decision.evidence)).dump_python(decision.evidence, mode="json")
        try:
            response = await self.backend_client.report_check_decision(
                executor_id,
                target_id=due_check.target.target_id,
                target_kind=due_check.check.target_kind,
                check_name=due_check.check.name,
                family=due_check.check.family,
                verdict=decision.verdict,
                reason=decision.reason,
                evidence=evidence,
                decided_at=datetime.fromtimestamp(decided_at, UTC).isoformat(),
            )
        except Exception:
            logger.exception("check decision not sent: executor=%s check=%s", executor_id, due_check.check.name)
            return False
        if response is None or not response.recorded:
            logger.warning(
                "check decision not recorded by the backend: executor=%s check=%s", executor_id, due_check.check.name
            )
            return False
        return True

    async def publish_telemetry(self, node: Node, telemetry: NodeTelemetryReading, read_at: float) -> None:
        # a reading the backend did not take is lost: the next pass sends a newer one
        # the container list is too big to send every minute
        evidence = TypeAdapter(NodeTelemetryReading).dump_python(telemetry, mode="json", exclude={"containers"})
        try:
            response = await self.backend_client.report_check_decision(
                node.executor_id,
                target_id=node.target_id,
                target_kind=TELEMETRY_TARGET_KIND,
                check_name=TELEMETRY_CHECK_NAME,
                family=TELEMETRY_FAMILY,
                verdict=TELEMETRY_VERDICT,
                reason=None,
                evidence=evidence,
                decided_at=datetime.fromtimestamp(read_at, UTC).isoformat(),
            )
        except Exception:
            logger.exception("telemetry not sent: executor=%s", node.executor_id)
            return
        if response is None or not response.recorded:
            logger.warning("telemetry not recorded by the backend: executor=%s", node.executor_id)
