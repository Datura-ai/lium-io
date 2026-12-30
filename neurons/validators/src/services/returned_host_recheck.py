"""Asks for an express check of a host whose reports resumed, so a repaired host does not wait for the next wave."""

import logging
import time
from enum import StrEnum
from uuid import UUID

from clients.backend_client import BackendClient
from core.express_lane import ExpressLane
from core.log_message import StructuredLogger
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.host_report_events import HostReportEvent, HostReportsResumed
from services.machine_spec_publisher import MachineSpecPublisher
from services.node_check_locks import NodeOfMiner
from services.redis_service import RedisService, anchor_uuids, gpu_uuid_key
from services.telemetry_registry import TelemetryRegistry
from services.wave_node_results import WaveNodeResults, rental_of_node

log = StructuredLogger(logging.getLogger(__name__))

MIN_SILENCE_SECONDS = 180
REQUEST_INTERVAL_SECONDS = 30 * 60


class RecheckDecision(StrEnum):
    REQUESTED = "requested"
    SHORT_SILENCE = "short_silence"
    REQUESTED_RECENTLY = "requested_recently"
    NOT_LISTED = "not_listed"
    NOT_READY = "not_ready"
    RENTALS_UNKNOWN = "rentals_unknown"
    NO_FINISHED_CYCLE = "no_finished_cycle"
    PASSING = "passing"
    CHECKED_BY_WAVE = "checked_by_wave"


class ReturnedHostRecheck:
    def __init__(
        self,
        express_lane: ExpressLane,
        spec_publisher: MachineSpecPublisher,
        wave_results: WaveNodeResults,
        telemetry_registry: TelemetryRegistry,
        redis_service: RedisService,
        backend_client: BackendClient,
    ) -> None:
        self.express_lane = express_lane
        self.spec_publisher = spec_publisher
        self.wave_results = wave_results
        self.telemetry_registry = telemetry_registry
        self.redis_service = redis_service
        self.backend_client = backend_client
        self._requested_at: dict[str, float] = {}  # executor id -> monotonic

    async def handle(self, events: list[HostReportEvent]) -> None:
        # one decision and one log line per host whose reports resumed
        resumed = [event for event in events if isinstance(event, HostReportsResumed)]
        reasons_to_skip = {event.executor_id: await self._reason_to_skip(event) for event in resumed}
        rentals = None
        if None in reasons_to_skip.values():
            rentals = await self.backend_client.get_rented_executors_now()  # one read for all of them
        for event in resumed:
            decision = reasons_to_skip[event.executor_id] or self._decide_by_rental(event.executor_id, rentals)
            if decision is RecheckDecision.REQUESTED:
                self._requested_at[event.executor_id] = time.monotonic()
                self.express_lane.request_returned_host_check(event.executor_id)
            log.info(
                "Host reports resumed",
                executor_uuid=event.executor_id,
                silent_seconds=round(event.silent_seconds, 1),
                decision=decision,
            )

    async def _reason_to_skip(self, event: HostReportsResumed) -> RecheckDecision | None:
        # the first condition the host does not meet, rented or idle; None when it meets them all
        if event.silent_seconds < MIN_SILENCE_SECONDS:
            return RecheckDecision.SHORT_SILENCE
        if self._was_requested_recently(event.executor_id):
            return RecheckDecision.REQUESTED_RECENTLY
        node = self.express_lane.find_listed_node(event.executor_id)
        if node is None:
            return RecheckDecision.NOT_LISTED
        if not await self._is_ready_by_report(node):
            return RecheckDecision.NOT_READY
        return None

    def _was_requested_recently(self, executor_id: str) -> bool:
        requested_at = self._requested_at.get(executor_id)
        return requested_at is not None and time.monotonic() - requested_at < REQUEST_INTERVAL_SECONDS

    def _decide_by_rental(self, executor_id: str, rentals: RentedExecutorsResponse | None) -> RecheckDecision:
        # a rented host is checked whatever its last check said: the check also restores the customer's pod
        if rentals is None:
            return RecheckDecision.RENTALS_UNKNOWN
        if rental_of_node(executor_id, rentals) is not None:
            return RecheckDecision.REQUESTED
        passing = self.spec_publisher.passing_executor_ids
        if passing is None:
            return RecheckDecision.NO_FINISHED_CYCLE
        if executor_id in passing:
            return RecheckDecision.PASSING
        node = self.express_lane.find_listed_node(executor_id)
        if node is None:
            return RecheckDecision.NOT_LISTED
        if self.wave_results.has_check(node):
            return RecheckDecision.CHECKED_BY_WAVE
        return RecheckDecision.REQUESTED

    async def _is_ready_by_report(self, node: NodeOfMiner) -> bool:
        # the node's last report against its last accepted check
        try:
            report = await self.telemetry_registry.get_latest_report(UUID(node.executor_id))
            last_accepted_check = await self.redis_service.get_verified_job_info(node.miner_hotkey, node.executor_id)
        except Exception as exc:
            # one unreadable host must not cost the other returned hosts their checks
            log.error("Host report not read", executor_uuid=node.executor_id, error=repr(exc))
            return False
        if report is None:
            return False
        observation = report.observation
        disks = (observation.root_disk, observation.docker_disk)
        if not observation.docker_info_ok or any(disk is None or disk.read_only for disk in disks):
            return False
        if observation.gpu is None or observation.gpu.incomplete or not observation.gpu.devices:
            return False
        return {gpu_uuid_key(gpu.uuid) for gpu in observation.gpu.devices} == set(anchor_uuids(last_accepted_check))
