"""DAH-8886: one record per request to check a node outside the cycle, from the request to its answer."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from core.log_message import StructuredLogger
from pydantic import BaseModel, Field
from services.redis_service import RedisService
from services.task.models import JobResult

from core.config import settings

log = StructuredLogger(logging.getLogger(__name__))

# "<executor uuid>|<requested_at>" -> OpenCheckRequest; the connector adds records, only the validator process ends them
OPEN_CHECK_REQUESTS_HASH = "express_lane:open_check_requests"
OPEN_CHECK_REQUESTS_TTL_SECONDS = 24 * 3600
UNANSWERED_AFTER = timedelta(minutes=60)
# lium-stats reads this line into validator_check_request
CHECK_REQUEST_CLOSED = "Check request closed"


class CheckRequestReason(StrEnum):
    NEW_NODE = "new_node"
    PROVIDER_RECHECK = "provider_recheck"
    NOTICE_FINISHED = "notice_finished"
    ADDRESS_CHANGED = "address_changed"
    MAINTENANCE_ENDED = "maintenance_ended"
    POD_GPUS_REPLACED = "pod_gpus_replaced"
    UNSPECIFIED = "unspecified"

    @classmethod
    def _missing_(cls, value: object) -> "CheckRequestReason":
        # a backend that sends no reason, or one this validator does not know yet
        return cls.UNSPECIFIED


class ExpressRunOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNREACHABLE = "unreachable"
    NO_VERDICT = "no_verdict"
    ERROR = "error"


class ExpressRun(BaseModel):
    started_at: datetime
    finished_at: datetime
    outcome: ExpressRunOutcome
    failure_reason: str | None = None


class OpenCheckRequest(BaseModel):
    executor_uuid: str
    reason: CheckRequestReason
    requested_at: datetime
    express_runs: list[ExpressRun] = Field(default_factory=list)

    @property
    def redis_field(self) -> str:
        return f"{self.executor_uuid}|{self.requested_at.isoformat()}"


class CheckRequestRecorder:
    """Keeps the open records and logs each one once it is answered. An error here never reaches the check."""

    def __init__(self, redis_service: RedisService):
        self.redis_service = redis_service
        # the records of the last refresh: a cycle publishes thousands of results, few of them for an open request
        self._open_requests: dict[str, OpenCheckRequest] = {}
        self._lock = asyncio.Lock()

    async def open(self, executor_id: str, reason: CheckRequestReason, requested_at: datetime) -> None:
        if settings.DRY_RUN:
            return  # it shares Redis with the live validator
        request = OpenCheckRequest(executor_uuid=executor_id.lower(), reason=reason, requested_at=requested_at)
        try:
            async with self._lock:
                await self.redis_service.hsetnx(
                    OPEN_CHECK_REQUESTS_HASH, request.redis_field, request.model_dump_json()
                )
                await self.redis_service.expire(OPEN_CHECK_REQUESTS_HASH, OPEN_CHECK_REQUESTS_TTL_SECONDS)
                self._open_requests.setdefault(request.redis_field, request)
        except Exception as exc:
            self._log_not_recorded("open", executor_id, exc)

    async def refresh(self) -> None:
        # reads what the connector added and ends the requests nobody answered in time
        if settings.DRY_RUN:
            return
        try:
            async with self._lock:
                stored = await self.redis_service.hgetall(OPEN_CHECK_REQUESTS_HASH)
                requests = [OpenCheckRequest.model_validate_json(raw) for raw in stored.values()]
                self._open_requests = {request.redis_field: request for request in requests}
                for request in requests:
                    if datetime.now(UTC) - request.requested_at > UNANSWERED_AFTER:
                        await self._close(request)
        except Exception as exc:
            self._log_not_recorded("refresh", None, exc)

    async def add_express_run(self, executor_id: str, run: ExpressRun) -> None:
        try:
            async with self._lock:
                for request in self._requests_made_before(executor_id, run.started_at):
                    if any(earlier.started_at == run.started_at for earlier in request.express_runs):
                        continue
                    request.express_runs.append(run)
                    await self.redis_service.hset(
                        OPEN_CHECK_REQUESTS_HASH, request.redis_field, request.model_dump_json()
                    )
        except Exception as exc:
            self._log_not_recorded("express run", executor_id, exc)

    async def close_answered(
        self, result: JobResult, *, miner_hotkey: str, looked_at: datetime, is_express_run: bool
    ) -> None:
        # result was just published; looked_at is when the look at the node behind it began
        answered_at = datetime.now(UTC)
        try:
            async with self._lock:
                for request in self._requests_made_before(result.executor_info.uuid, looked_at):
                    if answered_at - request.requested_at > UNANSWERED_AFTER:
                        continue
                    await self._close(
                        request,
                        miner_hotkey=miner_hotkey,
                        is_rented=result.is_rented,
                        check_started_at=result.check_started_at,
                        check_finished_at=result.check_finished_at,
                        answered_at=answered_at,
                        answered_by="express" if is_express_run else "cycle",
                        passed=result.score > 0 or result.job_score > 0,
                        failure_reason=result.failure_reason_code,
                    )
        except Exception as exc:
            self._log_not_recorded("answer", result.executor_info.uuid, exc)

    def _requests_made_before(self, executor_id: str, moment: datetime) -> list[OpenCheckRequest]:
        return [
            request
            for request in self._open_requests.values()
            if request.executor_uuid == executor_id.lower() and request.requested_at <= moment
        ]

    async def _close(self, request: OpenCheckRequest, **answer: object) -> None:
        # logged before it is removed: a crash in between logs it twice, and lium-stats keeps one row per key
        log.info(
            CHECK_REQUEST_CLOSED,
            **request.model_dump(mode="json"),
            **{name: value.isoformat() if isinstance(value, datetime) else value for name, value in answer.items()},
        )
        await self.redis_service.hdel(OPEN_CHECK_REQUESTS_HASH, request.redis_field)
        self._open_requests.pop(request.redis_field, None)

    @staticmethod
    def _log_not_recorded(step: str, executor_id: str | None, exc: Exception) -> None:
        log.warning("Check request not recorded", step=step, executor_uuid=executor_id, error=repr(exc))
