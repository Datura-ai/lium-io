"""DAH-8886: the full recheck verdicts that count for a wave in place of the wave's own check of the node."""

import asyncio
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from datura.requests.miner_requests import ExecutorSSHInfo
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.efa_link_probe import has_live_efa_port
from services.node_check_locks import NodeOfMiner
from services.redis_service import gpu_uuid_key
from services.roce_link_probe import roce_fabric_host_of
from services.task.checks.duplicate_executor import _gpu_uuids
from services.executor_rollout import _carried_row
from services.task.messages import (
    CYCLE_END_READ_REASONS,
    GpuPowerLimitMessages,
    MachineSpecMessages,
    PortCountMessages,
)
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE, JobResult

from core.config import settings

SECONDS_PER_BLOCK = 12
# a verdict recorded between two waves counts for the next one only while it is at most one cycle old
VERDICT_BETWEEN_WAVES_MAX_AGE_SECONDS = settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK


def is_roce_or_efa_host(result: JobResult) -> bool:
    return roce_fabric_host_of(result) is not None or has_live_efa_port(result)


REASONS_OF_A_CHECK_WITHOUT_A_VERDICT = frozenset(
    {
        *CYCLE_END_READ_REASONS,
        VALIDATOR_REDIS_UNAVAILABLE,
        PortCountMessages.VERDICT_WITHHELD_PORT_CHECK_DEFERRED.reason,
        GpuPowerLimitMessages.TIER_STATE_UNKNOWN.reason,
        MachineSpecMessages.SCRAPE_GPU_RESET_IN_PROGRESS.reason,
    }
)


def has_verdict_of_a_full_check(result: JobResult) -> bool:
    return (
        not result.session_lost_in_port_check
        and result.failure_reason_code not in REASONS_OF_A_CHECK_WITHOUT_A_VERDICT
    )


def keep_idle_checks_of_earlier_pass(later_pass: JobResult, earlier_result: JobResult) -> None:
    # an idle check runs once in hours: the pass that skipped it must not hide the proof of the same hardware
    if (
        later_pass.is_successful
        and earlier_result.is_successful
        and earlier_result.idle_checks_passed
        and later_pass.is_rented == earlier_result.is_rented
        and _gpu_uuids(later_pass) == _gpu_uuids(earlier_result)
    ):
        later_pass.idle_checks_passed = sorted(
            {*(later_pass.idle_checks_passed or []), *earlier_result.idle_checks_passed}
        )


@dataclass(frozen=True)
class ListingOfNode:
    # what the miner lists for a node: a check under another price, endpoint, port set or host key is of another
    # listing
    price_per_gpu: float | None
    address: str
    port: int
    ssh_port: int
    port_range: str | None
    port_mappings: str | None
    expected_ssh_host_key: str | None

    @classmethod
    def of(cls, executor_info: ExecutorSSHInfo) -> "ListingOfNode":
        return cls(
            executor_info.price_per_gpu,
            executor_info.address,
            executor_info.port,
            executor_info.ssh_port,
            executor_info.port_range,
            executor_info.port_mappings,
            executor_info.expected_ssh_host_key,
        )


@dataclass(frozen=True)
class RecordedVerdict:
    # the result of a run under a lease, so its run_id is set
    result: JobResult
    miner_hotkey: str
    miner_coldkey: str
    recorded_at_monotonic: float

    @property
    def node(self) -> NodeOfMiner:
        return NodeOfMiner.of(self.miner_hotkey, self.result.executor_info.uuid)

    def is_newer_than_wave_row(self, wave_row: JobResult) -> bool:
        # a row the wave built without checking the node (the miner's answer) has no run: its time orders it
        if wave_row.run_id is None:
            return self.result.observed_at > wave_row.observed_at
        return self.result.run_id > wave_row.run_id


class WaveNodeResults:
    """One wave's recheck verdicts. The newest check of a node counts for the cycle, the wave's or a recheck's."""

    def __init__(
        self,
        job_batch_id: str,
        rented_at_wave_start: RentedExecutorsResponse | None,
        drop_held_resets_of_node: Callable[[NodeOfMiner], None],
    ) -> None:
        self.job_batch_id = job_batch_id
        self._rented_at_wave_start = rented_at_wave_start
        self._drop_held_resets_of_node = drop_held_resets_of_node
        self._recheck_verdicts: dict[NodeOfMiner, RecordedVerdict] = {}
        self._nodes_checked_by_wave: set[NodeOfMiner] = set()
        self._nodes_yielded_to_a_running_recheck: set[NodeOfMiner] = set()
        self._no_yielded_node_is_being_rechecked = asyncio.Event()
        self._no_yielded_node_is_being_rechecked.set()
        # resolved once the recheck of a yielded node ended: True when the wave must check the node after all
        self._recheck_left_yielded_node_to_the_wave: dict[NodeOfMiner, asyncio.Future[bool]] = {}
        self._listing_the_miner_gave_the_wave: dict[NodeOfMiner, ListingOfNode] = {}
        # None until the wave launches its jobs
        self._miner_hotkeys_the_wave_asks: frozenset[str] | None = None
        self._cycle_recorded_checked_nodes_as_validated = False
        # rented, a RoCE or EFA host, other GPUs than published, listed by two miners: no recheck runs on these
        # while the wave is open
        self._executor_ids_kept_for_the_wave: set[str] = set()
        self.is_closed = False

    def accept(self, verdict: RecordedVerdict) -> None:
        """Left out once the wave has closed, for a miner the wave does not ask, for a node this wave found rented,
        and when a later run of the node is already accepted."""
        accepted = self._recheck_verdicts.get(verdict.node)
        if (
            self.is_closed
            or (
                self._miner_hotkeys_the_wave_asks is not None
                and verdict.miner_hotkey not in self._miner_hotkeys_the_wave_asks
            )
            or self._is_rented_at_wave_start(verdict.result.executor_info.uuid)
            or self._wave_must_check_node_itself(verdict)
            or self._was_reached_under_another_listing_than_the_waves(verdict)
            or (accepted is not None and accepted.result.run_id > verdict.result.run_id)
        ):
            return
        result_for_this_wave = self._result_as_this_wave_pays_it(verdict)
        if accepted is not None:
            keep_idle_checks_of_earlier_pass(result_for_this_wave, accepted.result)
        self._recheck_verdicts[verdict.node] = RecordedVerdict(
            result_for_this_wave, verdict.miner_hotkey, verdict.miner_coldkey, verdict.recorded_at_monotonic
        )
        if verdict.result.is_successful:
            # the wave's failure it was held for no longer stands, and an aborted cycle would still send it
            self._drop_held_resets_of_node(verdict.node)

    def note_miners_the_wave_asks(self, miner_hotkeys: frozenset[str]) -> None:
        self._miner_hotkeys_the_wave_asks = miner_hotkeys

    def note_listings_the_miner_gave_the_wave(self, miner_hotkey: str, executors: list[ExecutorSSHInfo]) -> None:
        # drops the verdicts the miner's answer outdates: of another listing, or carried for a node it lists no more
        for executor_info in executors:
            node = NodeOfMiner.of(miner_hotkey, executor_info.uuid)
            self._listing_the_miner_gave_the_wave[node] = ListingOfNode.of(executor_info)
        for node, accepted in list(self._recheck_verdicts.items()):
            if node.miner_hotkey == miner_hotkey and (
                self._was_reached_under_another_listing_than_the_waves(accepted)
                or (
                    accepted.result.carried_from_between_waves
                    and node not in self._listing_the_miner_gave_the_wave
                )
            ):
                del self._recheck_verdicts[node]

    def _was_reached_under_another_listing_than_the_waves(self, verdict: RecordedVerdict) -> bool:
        # it would pay the old price and publish the old endpoint
        listing = self._listing_the_miner_gave_the_wave.get(verdict.node)
        return listing is not None and listing != ListingOfNode.of(verdict.result.executor_info)

    def _is_rented_at_wave_start(self, executor_id: str) -> bool:
        rented = self._rented_at_wave_start
        return bool(rented) and str(executor_id).lower() in {str(rented_id).lower() for rented_id in rented.executors}

    def _wave_must_check_node_itself(self, verdict: RecordedVerdict) -> bool:
        # a ban on this wave's list, or a pass under another GPU splitting rule than the wave started with: the
        # wave's own ban and port checks decide on them
        rented = self._rented_at_wave_start
        if not rented:
            return False
        recheck_result = verdict.result
        executor_id = str(recheck_result.executor_info.uuid)
        gpu_uuids = {*_gpu_uuids(recheck_result), *map(gpu_uuid_key, recheck_result.kernel_gpu_uuids_read or [])}
        banned_gpu_uuids = {gpu_uuid_key(guid) for guid in (*rented.banned_guids, *rented.banned_provider_guids)}
        return (
            not gpu_uuids.isdisjoint(banned_gpu_uuids)
            or rented.is_provider_banned(
                miner_hotkey=verdict.miner_hotkey,
                miner_coldkey=verdict.miner_coldkey,
                gpu_uuids=sorted(gpu_uuids),
                executor_uuid=executor_id,
            )
            or (
                recheck_result.is_successful
                and rented.gpu_splitting_config.get(executor_id) != recheck_result.gpu_splitting_min_count
            )
        )

    def _result_as_this_wave_pays_it(self, verdict: RecordedVerdict) -> JobResult:
        recheck_result = verdict.result.model_copy(deep=True)
        rented = self._rented_at_wave_start
        if not rented:
            return recheck_result.model_copy(update={"job_batch_id": self.job_batch_id})
        # the wave pays by the list it started with: a recheck read another one, a later or an earlier cycle's
        paid_by_this_wave = _carried_row(
            recheck_result,
            recheck_result,
            rented,
            verdict.miner_hotkey,
            verdict.miner_coldkey,
            job_batch_id=self.job_batch_id,
        )
        if paid_by_this_wave.spec is not None:
            # the published spec names the tier too
            paid_by_this_wave.spec["is_spot"] = str(paid_by_this_wave.executor_info.uuid) in rented.spot_executor_ids
        return paid_by_this_wave

    def accepted_result_of_run(self, miner_hotkey: str, recheck_result: JobResult) -> JobResult | None:
        accepted = self._recheck_verdicts.get(NodeOfMiner.of(miner_hotkey, recheck_result.executor_info.uuid))
        if accepted is None or accepted.result.run_id != recheck_result.run_id:
            return None
        return accepted.result

    def has_verdict(self, miner_hotkey: str, executor_id: str) -> bool:
        return NodeOfMiner.of(miner_hotkey, executor_id) in self._recheck_verdicts

    def record_node_checked_by_wave(self, result: JobResult, miner_hotkey: str) -> None:
        if has_verdict_of_a_full_check(result):
            self._nodes_checked_by_wave.add(NodeOfMiner.of(miner_hotkey, result.executor_info.uuid))
        if result.is_rented or is_roce_or_efa_host(result):
            self.keep_node_for_the_wave(result.executor_info.uuid)

    def was_checked_by_wave(self, miner_hotkey: str, executor_id: str) -> bool:
        return NodeOfMiner.of(miner_hotkey, executor_id) in self._nodes_checked_by_wave

    def has_check_the_cycle_has_not_recorded_as_validated(self, miner_hotkey: str, executor_id: str) -> bool:
        return not self._cycle_recorded_checked_nodes_as_validated and self.was_checked_by_wave(
            miner_hotkey, executor_id
        )

    def note_node_yielded_to_recheck(self, node: NodeOfMiner) -> None:
        self._nodes_yielded_to_a_running_recheck.add(node)
        self._no_yielded_node_is_being_rechecked.clear()

    def note_recheck_of_node_ended(self, node: NodeOfMiner, wave_checks_node_left_without_verdict: bool) -> None:
        self._nodes_yielded_to_a_running_recheck.discard(node)
        if not self._nodes_yielded_to_a_running_recheck:
            self._no_yielded_node_is_being_rechecked.set()
        waiting_wave_check = self._recheck_left_yielded_node_to_the_wave.pop(node, None)
        if waiting_wave_check is not None and not waiting_wave_check.done():
            waiting_wave_check.set_result(
                wave_checks_node_left_without_verdict and node not in self._recheck_verdicts
            )

    async def recheck_leaves_yielded_node_to_the_wave(self, node: NodeOfMiner, max_seconds: float) -> bool:
        # True: the recheck ended, or never ran, and gave the node no verdict, so the wave checks it after all
        if node not in self._nodes_yielded_to_a_running_recheck:
            return False
        left_to_the_wave = self._recheck_left_yielded_node_to_the_wave.setdefault(
            node, asyncio.get_running_loop().create_future()
        )
        try:
            return await asyncio.wait_for(asyncio.shield(left_to_the_wave), max_seconds)
        except TimeoutError:
            return False

    async def wait_for_rechecks_of_yielded_nodes(self, max_seconds: float) -> None:
        # a node the wave gave up has no row until its recheck ends; closing before that costs it the cycle
        with suppress(TimeoutError):
            await asyncio.wait_for(self._no_yielded_node_is_being_rechecked.wait(), timeout=max_seconds)

    def note_cycle_recorded_checked_nodes_as_validated(self) -> None:
        self._cycle_recorded_checked_nodes_as_validated = True

    def keep_node_for_the_wave(self, executor_id: str) -> None:
        self._executor_ids_kept_for_the_wave.add(str(executor_id).lower())

    def keeps_node_for_the_wave(self, executor_id: str) -> bool:
        return not self.is_closed and str(executor_id).lower() in self._executor_ids_kept_for_the_wave

    def _verdict_of_row(self, miner_hotkey: str, wave_row: JobResult) -> RecordedVerdict | None:
        return self._recheck_verdicts.get(NodeOfMiner.of(miner_hotkey, wave_row.executor_info.uuid))

    def rows_without_a_newer_verdict(self, miner_hotkey: str, wave_rows: list[JobResult]) -> list[JobResult]:
        return [
            row
            for row in wave_rows
            if (verdict := self._verdict_of_row(miner_hotkey, row)) is None or not verdict.is_newer_than_wave_row(row)
        ]

    def rows_counted_for_the_cycle(self, miner_hotkey: str, wave_rows: list[JobResult]) -> list[JobResult]:
        """The miner's rows with each node's newest check: a recheck verdict in place of an older wave row, and as
        a row of its own for a node the wave has none for."""
        counted: list[JobResult] = []
        for wave_row in wave_rows:
            verdict = self._verdict_of_row(miner_hotkey, wave_row)
            if verdict is None:
                counted.append(wave_row)
                continue
            newest, earlier = (
                (verdict.result, wave_row) if verdict.is_newer_than_wave_row(wave_row) else (wave_row, verdict.result)
            )
            keep_idle_checks_of_earlier_pass(newest, earlier)
            counted.append(newest)
        nodes_with_a_wave_row = {NodeOfMiner.of(miner_hotkey, row.executor_info.uuid) for row in wave_rows}
        return counted + [
            verdict.result
            for node, verdict in self._recheck_verdicts.items()
            if node.miner_hotkey == miner_hotkey and node not in nodes_with_a_wave_row
        ]

    def merge_into(
        self,
        results_by_hotkey: dict[str, list[JobResult]],
        coldkeys: dict[str, str | None],
        miner_hotkeys_of_the_wave: set[str],
    ) -> None:
        # a miner whose job timed out still gets the rows of its rechecked nodes; one the wave did not ask gets none
        coldkey_by_rechecked_miner: dict[str, str] = {
            verdict.miner_hotkey: verdict.miner_coldkey
            for verdict in self._recheck_verdicts.values()
            if verdict.miner_hotkey in miner_hotkeys_of_the_wave
        }
        for miner_hotkey, miner_coldkey in coldkey_by_rechecked_miner.items():
            results_by_hotkey[miner_hotkey] = self.rows_counted_for_the_cycle(
                miner_hotkey, results_by_hotkey.get(miner_hotkey, [])
            )
            if not coldkeys.get(miner_hotkey):
                coldkeys[miner_hotkey] = miner_coldkey

    def close(self) -> None:
        self.is_closed = True


class RecheckVerdicts:
    """Hands each full recheck verdict to the wave open at that moment; one recorded between two waves waits
    for the next wave, which then does not check the node again."""

    def __init__(self, drop_held_resets_of_node: Callable[[str, NodeOfMiner], None]) -> None:
        self._drop_held_resets_of_node = drop_held_resets_of_node
        self.wave_results: WaveNodeResults | None = None
        # failed ones too, so a newer failure replaces an older pass before the next wave reads them
        self._recorded_between_waves: dict[NodeOfMiner, RecordedVerdict] = {}

    def record(self, recheck_result: JobResult, miner_hotkey: str, miner_coldkey: str) -> None:
        if recheck_result.is_rented or is_roce_or_efa_host(recheck_result):
            # the wave's own row carries the pod checks and the measured links a recheck has not
            return
        verdict = RecordedVerdict(recheck_result, miner_hotkey, miner_coldkey, time.monotonic())
        if self.wave_results is not None and not self.wave_results.is_closed:
            # what the open wave leaves out never waits for the next one
            self.wave_results.accept(verdict)
            return
        waiting = self._recorded_between_waves.get(verdict.node)
        if waiting is None or waiting.result.run_id < recheck_result.run_id:
            self._recorded_between_waves[verdict.node] = verdict

    def open_wave_results(
        self, job_batch_id: str, rented_at_wave_start: RentedExecutorsResponse | None
    ) -> WaveNodeResults:
        self.wave_results = WaveNodeResults(
            job_batch_id, rented_at_wave_start, lambda node: self._drop_held_resets_of_node(job_batch_id, node)
        )
        oldest_recorded_at = time.monotonic() - VERDICT_BETWEEN_WAVES_MAX_AGE_SECONDS
        for verdict in self._recorded_between_waves.values():
            if verdict.result.is_successful and verdict.recorded_at_monotonic >= oldest_recorded_at:
                verdict.result.carried_from_between_waves = True
                self.wave_results.accept(verdict)
        self._recorded_between_waves = {}
        return self.wave_results

    def note_cycle_recorded_checked_nodes_as_validated(self) -> None:
        if self.wave_results is not None:
            self.wave_results.note_cycle_recorded_checked_nodes_as_validated()

    def note_recheck_of_node_ended(self, node: NodeOfMiner, wave_checks_node_left_without_verdict: bool) -> None:
        if self.wave_results is not None:
            self.wave_results.note_recheck_of_node_ended(node, wave_checks_node_left_without_verdict)
