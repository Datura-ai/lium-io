"""DAH-8886: the open wave's result of each node, whether the wave checked it or the express lane did."""

from dataclasses import dataclass

from datura.requests.miner_requests import ExecutorSSHInfo
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.efa_link_probe import has_live_efa_port
from services.executor_rollout import _HELD_REASONS, _PORT_CHECK_DEFERRED, _carried_row, rental_pod_ids
from services.node_check_locks import CheckOwner, NodeOfMiner
from services.redis_service import gpu_uuid_key
from services.roce_link_probe import roce_fabric_host_of
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE, JobResult
from services.task.result_handler import rental_gpu_count

REASONS_WITHOUT_A_VERDICT = frozenset({*_HELD_REASONS, _PORT_CHECK_DEFERRED, VALIDATOR_REDIS_UNAVAILABLE})
LISTING_TERMS = (
    "price_per_gpu",
    "address",
    "port",
    "ssh_port",
    "port_range",
    "port_mappings",
    "expected_ssh_host_key",
)


def has_verdict(result: JobResult) -> bool:
    return not result.session_lost_in_port_check and result.failure_reason_code not in REASONS_WITHOUT_A_VERDICT


def _is_roce_or_efa_host(result: JobResult) -> bool:
    return roce_fabric_host_of(result) is not None or has_live_efa_port(result)


def _keep_idle_checks_of_earlier_pass(later: JobResult, earlier: JobResult) -> None:
    # an idle check does not run in every pass: the pass that skipped it must not hide its proof of the same cards
    if (
        later.is_successful
        and earlier.is_successful
        and earlier.idle_checks_passed
        and later.is_rented == earlier.is_rented
        and set(_gpu_uuids(later)) == set(_gpu_uuids(earlier))
    ):
        later.idle_checks_passed = list(dict.fromkeys([*earlier.idle_checks_passed, *(later.idle_checks_passed or [])]))


def _is_banned(node: NodeOfMiner, coldkey: str | None, result: JobResult, rented: RentedExecutorsResponse) -> bool:
    gpu_uuids = {*_gpu_uuids(result), *map(gpu_uuid_key, result.kernel_gpu_uuids_read or [])}
    banned_gpu_uuids = {gpu_uuid_key(uuid) for uuid in (*rented.banned_guids, *rented.banned_provider_guids)}
    return not banned_gpu_uuids.isdisjoint(gpu_uuids) or rented.is_provider_banned(
        miner_hotkey=node.miner_hotkey, miner_coldkey=coldkey, executor_uuid=node.executor_id
    )


def rental_of_node(executor_id: str, rented: RentedExecutorsResponse) -> RentedExecutor | None:
    executor_id = executor_id.lower()
    return next((rental for rented_id, rental in rented.executors.items() if rented_id.lower() == executor_id), None)


@dataclass(frozen=True)
class RecordedCheck:
    result: JobResult
    miner_coldkey: str | None
    owner: CheckOwner

    def is_newer_than(self, result: JobResult) -> bool:
        # a row built from the miner's answer alone has no run: the time it was observed orders it
        if self.result.run_id is None or result.run_id is None:
            return self.result.observed_at > result.observed_at
        return self.result.run_id > result.run_id


class WaveNodeResults:
    def __init__(self, published_gpu_uuids: dict[str, set[str]]) -> None:
        # MachineSpecPublisher's live map: the GPU set the backend holds for each executor
        self._published_gpu_uuids = published_gpu_uuids
        self._checks: dict[NodeOfMiner, RecordedCheck] = {}
        # executor id -> miner hotkey -> what that miner listed for it in this wave
        self._listings: dict[str, dict[str, ExecutorSSHInfo]] = {}
        # kept across waves: a RoCE/EFA host is known before its next check starts
        self._roce_or_efa_executor_ids: set[str] = set()
        self._rented_at_start = RentedExecutorsResponse(executors={})
        self.job_batch_id: str | None = None
        self.is_open = False
        self.is_cycle_recorded = True

    def open(self, job_batch_id: str, rented_at_start: RentedExecutorsResponse) -> None:
        self._checks = {}
        self._listings = {}
        self._rented_at_start = rented_at_start
        self.job_batch_id = job_batch_id
        self.is_open = True
        self.is_cycle_recorded = False

    def close(self) -> None:
        self.is_open = False

    def note_cycle_recorded(self) -> None:
        # the cycle's nodes are in the validated set, so nothing here has to keep the express lane off them
        self._checks = {}
        self.is_cycle_recorded = True

    def note_listings(self, miner_hotkey: str, executors: list[ExecutorSSHInfo]) -> None:
        # an express verdict recorded before the miner answered may be of another listing than the wave's
        for executor in executors:
            self._listings.setdefault(executor.uuid.lower(), {})[miner_hotkey] = executor
        self._checks = {
            node: check
            for node, check in self._checks.items()
            if check.owner is CheckOwner.WAVE
            or not self.must_be_judged_by_wave(node, check.miner_coldkey, check.result)
        }

    def is_fabric_host(self, executor_id: str) -> bool:
        return executor_id.lower() in self._roce_or_efa_executor_ids

    def is_unrecorded_cycle(self, job_batch_id: str | None) -> bool:
        return not self.is_cycle_recorded and job_batch_id == self.job_batch_id

    def has_rental_changed_since_start(self, executor_id: str, rented_now: RentedExecutorsResponse) -> bool:
        # the unrecorded cycle pays by the pods, and the GPUs they hold, of its own rented list
        if self.is_cycle_recorded:
            return False
        at_start, now = rental_of_node(executor_id, self._rented_at_start), rental_of_node(executor_id, rented_now)
        return (rental_pod_ids(at_start), rental_gpu_count(at_start)) != (rental_pod_ids(now), rental_gpu_count(now))

    def was_checked_under_another_rental(self, executor_id: str, result: JobResult) -> bool:
        # a check can read the rentals again before it ends; a failure built before it knew any has no pod ids
        if self.is_cycle_recorded:
            return False
        at_start = rental_of_node(executor_id, self._rented_at_start)
        if result.is_successful and bool(result.is_rented) != (at_start is not None):
            return True
        return result.rental_pod_ids is not None and (
            frozenset(result.rental_pod_ids) != rental_pod_ids(at_start)
            or result.rented_gpu_count != rental_gpu_count(at_start)
        )

    def must_be_judged_by_wave(self, node: NodeOfMiner, miner_coldkey: str | None, result: JobResult) -> bool:
        # an express result of a node whose cycle needs more than this one check of it
        gpu_uuids = set(_gpu_uuids(result))
        published_gpu_uuids = self._published_gpu_uuids.get(node.executor_id)
        if gpu_uuids and published_gpu_uuids and gpu_uuids != published_gpu_uuids:
            return True
        if not self.is_open:
            return False
        rented = self._rented_at_start
        listings = self._listings.get(node.executor_id, {})
        listing = listings.get(node.miner_hotkey)
        return (
            _is_roce_or_efa_host(result)
            or self.is_fabric_host(node.executor_id)
            or _is_banned(node, miner_coldkey, result, rented)
            or (
                bool(result.is_successful)
                and rented.gpu_splitting_config.get(result.executor_info.uuid) != result.gpu_splitting_min_count
            )
            or (
                listing is not None
                and any(getattr(listing, term) != getattr(result.executor_info, term) for term in LISTING_TERMS)
            )
            or any(miner_hotkey != node.miner_hotkey for miner_hotkey in listings)
        )

    def record_wave_check(self, node: NodeOfMiner, miner_coldkey: str | None, result: JobResult) -> None:
        if result.job_batch_id != self.job_batch_id:
            return
        if _is_roce_or_efa_host(result):
            self._roce_or_efa_executor_ids.add(node.executor_id)
        elif result.is_successful:
            self._roce_or_efa_executor_ids.discard(node.executor_id)
        self._record(node, RecordedCheck(result, miner_coldkey, CheckOwner.WAVE))

    def record_express_check(self, node: NodeOfMiner, miner_coldkey: str | None, result: JobResult) -> JobResult:
        """The result as the open wave pays it: under its job_batch_id, with the flags of the rented list it read."""
        rented = self._rented_at_start
        paid_by_wave = _carried_row(
            result, result, rented, node.miner_hotkey, miner_coldkey, job_batch_id=self.job_batch_id
        )
        if result.spec is not None:
            paid_by_wave.spec = {**result.spec, "is_spot": result.executor_info.uuid in rented.spot_executor_ids}
        self._record(node, RecordedCheck(paid_by_wave, miner_coldkey, CheckOwner.EXPRESS))
        return paid_by_wave

    def _record(self, node: NodeOfMiner, check: RecordedCheck) -> None:
        recorded = self._checks.get(node)
        if not self.is_open or (
            recorded is not None
            and (recorded.is_newer_than(check.result) or (has_verdict(recorded.result) and not has_verdict(check.result)))
        ):
            return
        if recorded is not None:
            _keep_idle_checks_of_earlier_pass(check.result, recorded.result)
        self._checks[node] = check

    def has_check(self, node: NodeOfMiner) -> bool:
        return node in self._checks

    def express_result(self, node: NodeOfMiner) -> JobResult | None:
        check = self._checks.get(node)
        return check.result if check is not None and check.owner is CheckOwner.EXPRESS else None

    def with_newer_express_results(self, miner_hotkey: str, wave_rows: list[JobResult]) -> list[JobResult]:
        """The miner's rows with each express result in place of an older row, or added for a node without one."""
        express_checks = {
            node: check
            for node, check in self._checks.items()
            if node.miner_hotkey == miner_hotkey and check.owner is CheckOwner.EXPRESS
        }
        newest_rows: list[JobResult] = []
        for row in wave_rows:
            check = express_checks.pop(NodeOfMiner.of(miner_hotkey, row.executor_info.uuid), None)
            newest_rows.append(check.result if check is not None and check.is_newer_than(row) else row)
        return newest_rows + [check.result for check in express_checks.values()]
