"""DAH-8886: one record per request to check a node outside the cycle, from the request to its answer."""

import asyncio
import logging
from collections.abc import Coroutine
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
# asyncio keeps only a weak reference to a running task
background_writes: set[asyncio.Task[None]] = set()


class CheckRequestReason(StrEnum):
    NEW_NODE = "new_node"
    PROVIDER_RECHECK = "provider_recheck"
    NOTICE_FINISHED = "notice_finished"
    ADDRESS_CHANGED = "address_changed"
    MAINTENANCE_ENDED = "maintenance_ended"
    POD_GPUS_REPLACED = "pod_gpus_replaced"
    HOST_RETURNED = "host_returned"
    POD_BACK_ONLINE = "pod_back_online"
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
    """Keeps the open records and logs each one once it is answered.

    Every write runs in the background, one at a time and in order: a check or a publication never waits for it."""

    def __init__(self, redis_service: RedisService):
        self.redis_service = redis_service
        # the records of the last read: a cycle publishes thousands of results, few of them for an open request
        self._open_requests: dict[str, OpenCheckRequest] = {}
        self._lock = asyncio.Lock()

    def open(self, executor_id: str, reason: CheckRequestReason, requested_at: datetime) -> None:
        request = OpenCheckRequest(executor_uuid=executor_id.lower(), reason=reason, requested_at=requested_at)
        self._write_in_background("open", executor_id, self._open(request))

    def refresh(self) -> None:
        # reads what the connector added and ends the requests nobody answered in time
        self._write_in_background("refresh", None, self._refresh())

    def add_express_run(self, executor_id: str, run: ExpressRun) -> None:
        self._write_in_background("express run", executor_id, self._add_express_run(executor_id, run))

    def close_answered(
        self, result: JobResult, *, miner_hotkey: str, looked_at: datetime, is_express_run: bool
    ) -> None:
        # result was just published; looked_at is when the look at the node behind it began
        answered_at = datetime.now(UTC)
        answer = {
            "miner_hotkey": miner_hotkey,
            "is_rented": result.is_rented,
            # a manual rental is reported without a check: the lane sets only its start
            "check_started_at": result.check_started_at if result.check_finished_at else None,
            "check_finished_at": result.check_finished_at,
            "answered_at": answered_at,
            "answered_by": "express" if is_express_run else "cycle",
            "passed": result.score > 0 or result.job_score > 0,
            "failure_reason": result.failure_reason_code,
        }
        executor_id = result.executor_info.uuid
        self._write_in_background("answer", executor_id, self._close_answered(executor_id, looked_at, answered_at, answer))

    def _write_in_background(self, step: str, executor_id: str | None, write: Coroutine[None, None, None]) -> None:
        if settings.DRY_RUN:
            write.close()  # it shares Redis with the live validator
            return
        task = asyncio.create_task(self._write_in_turn(step, executor_id, write))
        background_writes.add(task)
        task.add_done_callback(background_writes.discard)

    async def _write_in_turn(self, step: str, executor_id: str | None, write: Coroutine[None, None, None]) -> None:
        async with self._lock:
            try:
                await write
            except Exception as exc:
                log.warning("Check request not recorded", step=step, executor_uuid=executor_id, error=repr(exc))

    async def _open(self, request: OpenCheckRequest) -> None:
        await self.redis_service.hsetnx(OPEN_CHECK_REQUESTS_HASH, request.redis_field, request.model_dump_json())
        await self.redis_service.expire(OPEN_CHECK_REQUESTS_HASH, OPEN_CHECK_REQUESTS_TTL_SECONDS)
        self._open_requests.setdefault(request.redis_field, request)

    async def _read_open_requests(self) -> None:
        stored = await self.redis_service.hgetall(OPEN_CHECK_REQUESTS_HASH)
        requests = [OpenCheckRequest.model_validate_json(raw) for raw in stored.values()]
        self._open_requests = {request.redis_field: request for request in requests}

    async def _refresh(self) -> None:
        await self._read_open_requests()
        for request in list(self._open_requests.values()):
            if datetime.now(UTC) - request.requested_at > UNANSWERED_AFTER:
                await self._close(request)

    async def _add_express_run(self, executor_id: str, run: ExpressRun) -> None:
        # a short run can end before the next refresh sees the request it was for
        await self._read_open_requests()
        for request in self._requests_made_before(executor_id, run.started_at):
            if any(earlier.started_at == run.started_at for earlier in request.express_runs):
                continue
            request.express_runs.append(run)
            await self.redis_service.hset(OPEN_CHECK_REQUESTS_HASH, request.redis_field, request.model_dump_json())

    async def _close_answered(
        self, executor_id: str, looked_at: datetime, answered_at: datetime, answer: dict[str, object]
    ) -> None:
        for request in self._requests_made_before(executor_id, looked_at):
            if answered_at - request.requested_at <= UNANSWERED_AFTER:
                await self._close(request, **answer)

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
