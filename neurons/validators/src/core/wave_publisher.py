import asyncio
import logging
from datetime import datetime

from incentive.scoring import ScoredWave

from core.miner_wave import SettledWave, WaveResults, WaveStart
from core.log_message import StructuredLogger, _m
from services.executor_rollout import (
    WithheldVerdict,
)
from services.machine_spec_publisher import MachineSpecPublisher
from services.pod_ssh_probe import attach_pod_ssh, pod_ssh_only_results
from services.task.availability import (
    RunningOutageTally,
    silence_availability_errors_on_our_own_outage,
)
from services.task.models import JobResult

logger = logging.getLogger("core.validator")

# Executor uuid request_job_to_miner reports a miner-level failure under (no real executor).
FAILED_MINER_EXECUTOR_UUID = "11111111-1111-1111-1111-111111111111"


def specs_to_publish(results: list[JobResult]) -> list[JobResult]:
    """All but a zeroed duplicate under the keeper's own executor UUID (that backend row hears the keeper) and a
    result carried over a renter GPU reset or a Lium filler start (the backend keeps the row it has)."""
    return [
        result
        for result in results
        if not result.duplicate_shares_kept_row
        and not result.carried_for_renter_gpu_reset
        and not result.carried_for_rental_change
    ]


class WavePublisher:
    def __init__(self, spec_publisher: MachineSpecPublisher, default_extra: dict):
        self.spec_publisher = spec_publisher
        self.log = StructuredLogger(logger, default_extra)

    async def publish_cycle(
        self,
        start: WaveStart,
        wave: WaveResults,
        settled: SettledWave,
        scored: ScoredWave,
        scored_at: datetime | None,
        pod_ssh_probe: asyncio.Task,
        outage_tally: RunningOutageTally | None,
    ) -> list[str]:
        # every node the cycle has a word on goes to the backend, then counts as validated for the express lane
        job_batch_id = start.inputs.job_batch_id
        # Publication attaches SSH observations and can suppress availability errors.
        publication = scored.publication_results(scored_at)
        self.silence_availability_errors_if_cycle_was_our_outage(publication, outage_tally)

        # each node's pod SSH observations ride on its result; a probed rented
        # node the cycle has no result for gets one carrying only them. A withheld
        # executor has a result this cycle, held back, so it gets none.
        pod_ssh = await pod_ssh_probe
        with_result = attach_pod_ssh(publication, pod_ssh)

        published_executor_ids = await self.publish_cycle_specs(publication, wave.coldkeys)

        # built after the spec publish awaits: an express pass landing meanwhile must count too
        reported = (
            with_result
            | {str(withheld.result.executor_info.uuid).lower() for withheld in settled.withheld_results}
            # the express lane's result under this cycle's id stands: no observations-only one over it
            | {
                uuid
                for uuid, batch in self.spec_publisher.express_published.items()
                if batch == job_batch_id
            }
        )
        result_missing = pod_ssh_only_results(start.rented_executors, pod_ssh, reported, job_batch_id)
        # Not the whole miner's batch, not scored: no scored_at, and not "validated" for
        # the express lane below.
        await self.publish_result_missing(result_missing, start.miners, wave.coldkeys, job_batch_id)
        await self.publish_session_lost_findings(settled.withheld_results, wave.coldkeys, pod_ssh)
        await self.publish_withheld_pod_states(settled.withheld_results)

        self.spec_publisher.note_cycle_results(
            job_batch_id,
            publication,
            {str(withheld.result.executor_info.uuid).lower() for withheld in settled.withheld_results},
        )

        # DAH-3405: a withheld executor was handled by this cycle too — the express
        # lane must not treat it as never validated and run a first pass on it.
        published_executor_ids.extend(
            withheld.result.executor_info.uuid for withheld in settled.withheld_results
        )
        return published_executor_ids

    def silence_availability_errors_if_cycle_was_our_outage(self, publication: dict[str, list[JobResult]], outage_tally: RunningOutageTally | None) -> None:
        # DAH-2748: a cycle where most nodes failed at the connect is our own
        # outage, not theirs; reporting it would empty the market in one cycle.
        cycle_results = [result for results in publication.values() for result in results]
        silenced_count = silence_availability_errors_on_our_own_outage(cycle_results)
        if not silenced_count:
            return
        logger.error(
            _m(
                "[sync] Most of the cycle could not be reached; reporting no availability errors",
                extra={"silenced_results": silenced_count},
            )
        )
        # DAH-5635: a node published early gets back what the last cycle published for it
        if outage_tally is not None:
            published = self.spec_publisher.cycle_published_availability
            for miner_hotkey, results in publication.items():
                mine = {uuid: e for (hotkey, uuid), e in published.items() if hotkey == miner_hotkey}
                outage_tally.restore_published_early(results, mine, miner_hotkey)

    async def publish_cycle_specs(self, publication: dict[str, list[JobResult]], miner_coldkeys: dict[str, str | None]) -> list[str]:
        # the scored specs of every miner that answered; returns the executor ids the cycle handled
        published_executor_ids: list[str] = []
        for miner_hotkey, results in publication.items():
            miner_coldkey = miner_coldkeys.get(miner_hotkey)
            if miner_coldkey:
                await self.spec_publisher.publish_machine_specs(
                    specs_to_publish(results), miner_hotkey, miner_coldkey
                )
                for result in results:
                    if result.carried_for_renter_gpu_reset:
                        await self.spec_publisher.publish_pod_states(result, miner_hotkey)
                # an unpublished duplicate copy is still handled by this cycle: the
                # express lane must not run it as a new node
                published_executor_ids.extend(
                    result.executor_info.uuid
                    for result in results
                    if result.executor_info.uuid != FAILED_MINER_EXECUTOR_UUID
                )
        return published_executor_ids

    async def publish_result_missing(
        self, result_missing: dict[str, list[JobResult]], miners, miner_coldkeys: dict, job_batch_id: str
    ) -> None:
        """Publish the observations-only results (EXECUTOR_RESULT_MISSING), one miner at a time.

        The coldkey is the miner's answer's when it answered, else the metagraph's; a hotkey that is
        in neither is not registered any more and its nodes are skipped.
        """
        if not result_missing:
            return
        metagraph_coldkeys = {miner.hotkey: miner.coldkey for miner in miners}
        skipped = []
        for miner_hotkey, results in result_missing.items():
            miner_coldkey = miner_coldkeys.get(miner_hotkey) or metagraph_coldkeys.get(miner_hotkey)
            if not miner_coldkey:
                skipped.extend(result.executor_info.uuid for result in results)
                continue
            await self.spec_publisher.publish_machine_specs(
                results, miner_hotkey, miner_coldkey, is_whole_miner_batch=False
            )
        self.log.info(
            "[sync] rented nodes without a result reported with their pod SSH observations",
            job_batch_id=job_batch_id,
            executors=sum(len(results) for results in result_missing.values()),
            skipped_unregistered=skipped,
        )

    async def publish_withheld_pod_states(self, withheld_results: list[WithheldVerdict]) -> None:
        """DAH-7816: a withheld verdict still delivers what its run observed of the node's pods (a container the
        backend is deleting found gone), with no spec and so no verdict. The backend's write is idempotent, so the
        session-lost publish's copy of the same states changes nothing."""
        for withheld in withheld_results:
            await self.spec_publisher.publish_pod_states(withheld.result, withheld.miner_hotkey)

    async def publish_session_lost_findings(
        self,
        withheld_results: list[WithheldVerdict],
        miner_coldkeys: dict[str, str | None],
        pod_ssh: dict[str, list] | None = None,
    ) -> None:
        """DAH-5718: a run whose session died in the port check has no score, but what its finished checks found (a
        GPU safety failure) still hides the node, and its rented pods' SSH observations still go out (review
        4470167895: billing reads a silent pod from them). Unscored (scored_at None) and not the miner's whole batch,
        like an early publish; with no finding availability_errors stays None, so the stored reasons are left alone.
        A finding goes out alone: the backend merges a session-lost report by reason code, and a validator-side copy
        of the earlier list goes stale (an express recheck clears a hold; review 4510532986). A run with neither
        publishes nothing."""
        pod_ssh = pod_ssh or {}
        for withheld in withheld_results:
            result = withheld.result
            executor_uuid = str(result.executor_info.uuid).lower()
            miner_coldkey = miner_coldkeys.get(withheld.miner_hotkey)
            if not result.session_lost_in_port_check or not miner_coldkey:
                continue
            result.pod_ssh = pod_ssh.get(executor_uuid, result.pod_ssh)
            if not result.availability_errors:
                result.availability_errors = None  # no finding: None leaves the stored reasons alone
            # review 4482976707: a reaped container's state (StaleContainerCleanupCheck) goes out too
            if not result.availability_errors and not result.pod_ssh and not result.pod_states:
                continue
            await self.spec_publisher.publish_machine_specs(
                [result], withheld.miner_hotkey, miner_coldkey, is_whole_miner_batch=False
            )
