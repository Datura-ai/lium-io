import asyncio
import json
import logging
from datetime import UTC, datetime

import redis.exceptions
from incentive.burn_service import verified_burner_hotkey

from clients.backend_client import BackendClient, BackendRejected
from clients.subtensor_client import SubtensorClient
from core.config import settings
from core.log_message import StructuredLogger
from core.settlement import share_moved, tempo_index
from services.redis_service import (
    RedisService,
)

logger = logging.getLogger("core.validator")

# accepted submissions whose inclusion the backend has not acknowledged yet, {tempo_index: block}, each retried
# every cycle until its own acknowledgement, so the attribution has the block every vector went in at
PENDING_INCLUSION_KEY = "settlement_pending_inclusion"
# DAH-8118: [tempo_index, block before submission] until the backend acknowledges. A null block means live
# submissions have taken over LastUpdate. Retry that window first when enforcement resumes.
UNLANDED_WINDOW_KEY = "settlement_unlanded_window"
# cycle reports the backend has not acknowledged yet, replayed every cycle until it does
UNACKED_CYCLE_REPORTS_KEY = "settlement_unacked_cycle_reports"
UNACKED_LIVE_WEIGHTS_KEY = "settlement_unacked_live_weights"
UNACKED_CYCLE_REPORTS_MAX = 200
# one cycle's settlement HTTP (kept reports, pending inclusions, this cycle's report) is cut off past this, retries
# included, so a slow backend cannot hold up the cycle; what was not delivered stays in Redis for the next cycle
SETTLEMENT_REPORTING_BUDGET_SECONDS = 60
# the shadow comparison runs after the live weights; this caps how long it can hold up the rest of the tick
SHADOW_COMPARISON_BUDGET_SECONDS = 30


class SettlementService:
    def __init__(
        self, backend_client: BackendClient, redis_service: RedisService, subtensor_client: SubtensorClient, default_extra: dict
    ):
        self.backend_client = backend_client
        self.redis_service = redis_service
        self.subtensor_client = subtensor_client
        self.log = StructuredLogger(logger, default_extra)
        # the tempo index already submitted (or read, in shadow, or found empty): should_set_weights stays true for a
        # tick or two after a submission, and a second attempt for the same frozen window would be rejected as too fast
        self._settled_tempo_done: int | None = None
        self._latest_inclusion_block = 0
        # inclusions not acknowledged yet, also held here: a Redis down at both keeps must not lose one
        self._unlanded_window: tuple[int, int | None] | None = None
        # live weights went out while the kept window could not be read: LastUpdate no longer tells if it landed
        self._live_sent_window_unread = False
        self._unacknowledged_inclusions: dict[str, int] = {}

    async def report_cycle_scores(
        self,
        cycle_scores: dict[str, float],
        node_shares: list[dict],
        burner_hotkey: str | None,
        job_batch_id: str,
        job_block: int,
        scored_at: datetime,
    ) -> None:
        """DAH-4001: hand the cycle's vector and per-node rows to the backend for delayed settlement. Never fails
        the cycle.

        A report the backend does not acknowledge is kept in Redis and replayed at every later cycle, so a
        backend outage delays a cycle's settlement instead of dropping its scores: under enforce nothing else
        ever submits them.
        """
        if burner_hotkey is None:
            # withheld shares have nowhere safe to go; a substitute recipient is worse than a skipped cycle
            self.log.error(
                "[settlement] no verified burner in this cycle's miners; cycle not reported",
                cycle_id=job_batch_id,
            )
            return
        try:
            cycle_started_at = datetime.strptime(job_batch_id, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        except ValueError:
            cycle_started_at = scored_at
        payload = {
            "cycle_id": job_batch_id,
            "cycle_started_at": cycle_started_at.isoformat(),
            "scored_at": scored_at.isoformat(),
            "block": job_block,
            "burn_hotkey": burner_hotkey,
            "hotkey_scores": cycle_scores,
            "mode": settings.SETTLEMENT_MODE,
            "node_shares": node_shares,
        }
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SETTLEMENT_REPORTING_BUDGET_SECONDS
        # kept before any network wait: the budget below may cut a delivery off, and the replay then sends it
        if not await self._keep_cycle_report(payload):
            # Redis could not keep it, so this send is its only chance: before anything else that needs Redis
            try:
                delivered = await asyncio.wait_for(
                    self._deliver_cycle_report(payload), timeout=SETTLEMENT_REPORTING_BUDGET_SECONDS
                )
            except TimeoutError:
                delivered = False
            if not delivered:
                self.log.error(
                    "[settlement] cycle report neither kept nor delivered; its scores are lost",
                    cycle_id=job_batch_id,
                )
        await self.deliver_kept_cycle_reports(job_batch_id, deadline)

    async def deliver_kept_cycle_reports(self, job_batch_id: str, deadline: float) -> None:
        """Send the reports kept from earlier cycles until the loop time `deadline`. Every cycle runs it, also one that
        reports nothing of its own: a kept report sent only after the backend froze its window counts in none."""
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(self._deliver_kept_settlement_reports(), timeout=max(0.0, deadline - loop.time()))
        except TimeoutError:
            self.log.warning(
                "[settlement] reporting budget spent; undelivered kept reports wait for the next cycle",
                cycle_id=job_batch_id,
            )
        await self._cap_kept_cycle_reports()

    async def _deliver_kept_settlement_reports(self) -> None:
        await self._retry_pending_inclusion()
        await self._replay_unacked_cycle_reports()

    async def _deliver_cycle_report(self, payload: dict) -> bool:
        try:
            receipt = await self.backend_client.report_cycle_scores(payload)
        except BackendRejected as exc:
            # a 4xx is the report itself being wrong; keeping it would block every later report behind it
            self.log.error(
                "[settlement] cycle report rejected by the backend; dropped",
                cycle_id=payload["cycle_id"],
                error=str(exc),
            )
            return True
        except Exception as exc:
            receipt = None
            self.log.error(
                "[settlement] cycle report failed", cycle_id=payload["cycle_id"], error=str(exc)
            )
        if receipt is None:
            return False
        self.log.info(
            "[settlement] cycle reported",
            cycle_id=receipt.cycle_id,
            created=receipt.created,
            hotkeys=len(payload["hotkey_scores"]),
        )
        return True

    async def _keep_cycle_report(self, payload: dict) -> bool:
        try:
            await self.redis_service.lpush(UNACKED_CYCLE_REPORTS_KEY, json.dumps(payload).encode())
        except Exception as exc:
            self.log.error(
                "[settlement] could not keep the cycle report; sending it once without replay",
                cycle_id=payload["cycle_id"],
                error=str(exc),
            )
            return False
        return True

    async def _cap_kept_cycle_reports(self) -> None:
        """Trimmed only after the cycle's delivery pass: trimming before it would drop the oldest report even when the
        backend is back and could take it. Past the cap during a long outage the oldest are dropped, and logged."""
        try:
            kept_count = await self.redis_service.llen(UNACKED_CYCLE_REPORTS_KEY)
            if kept_count <= UNACKED_CYCLE_REPORTS_MAX:
                return
            await self.redis_service.ltrim(UNACKED_CYCLE_REPORTS_KEY, UNACKED_CYCLE_REPORTS_MAX)
        except Exception as exc:
            self.log.warning("[settlement] could not cap the kept cycle reports", error=str(exc))
            return
        self.log.error(
            "[settlement] kept cycle reports over the cap; the oldest are dropped and their scores lost",
            dropped=kept_count - UNACKED_CYCLE_REPORTS_MAX,
        )

    async def _replay_unacked_cycle_reports(self) -> None:
        try:
            kept = await self.redis_service.lrange(UNACKED_CYCLE_REPORTS_KEY)
        except Exception as exc:
            self.log.warning("[settlement] could not read kept cycle reports", error=str(exc))
            return
        # oldest first (lpush puts the newest at the head); the first failure ends the pass, so a backend that is
        # still down costs one timeout per cycle, not one per kept report
        for raw in reversed(kept):
            if not await self._deliver_cycle_report(json.loads(raw)):
                break
            try:
                await self.redis_service.lrem(UNACKED_CYCLE_REPORTS_KEY, raw)
            except Exception:
                pass

    async def report_live_weights(self, inclusion_block: int, cycle_ids: list[str]) -> None:
        """DAH-4001: tell the backend where live weights landed and which cycles they summed, so it credits the epochs
        they pay to those cycles instead of the last settled window. Kept in Redis before it is sent: a lost report
        misattributes epochs. Never fails the tempo."""
        report = {"inclusion_block": inclusion_block, "cycle_ids": cycle_ids}
        try:
            await self.redis_service.lpush(UNACKED_LIVE_WEIGHTS_KEY, json.dumps(report).encode())
        except Exception as exc:
            self.log.error(
                "[settlement] could not keep the live weights report; sending it once without replay",
                inclusion_block=inclusion_block,
                error=str(exc),
            )
            await self._send_live_weights(report)
            return
        await self.drain_live_weights()
        try:
            # one report per tempo: past the cap during a long outage the oldest go, as for the cycle reports
            await self.redis_service.ltrim(UNACKED_LIVE_WEIGHTS_KEY, UNACKED_CYCLE_REPORTS_MAX)
        except Exception:
            pass

    async def drain_live_weights(self) -> None:
        """Send the kept live weights reports, oldest first, until one is not taken: after every tempo's submission in
        every mode, so the first failure costs one request per tempo and never delays a submission."""
        try:
            kept = list(reversed(await self.redis_service.lrange(UNACKED_LIVE_WEIGHTS_KEY)))
        except Exception as exc:
            self.log.warning(
                "[settlement] could not read kept live weights reports", error=str(exc)
            )
            return
        for raw in kept:
            if not await self._send_live_weights(json.loads(raw)):
                return
            try:
                await self.redis_service.lrem(UNACKED_LIVE_WEIGHTS_KEY, raw)
            except Exception:
                pass

    async def _send_live_weights(self, report: dict) -> bool:
        """Whether the report is done with: taken, or rejected as wrong (keeping it would block every later one)."""
        try:
            # bounded like the cycle reports: a hung backend costs one budget per tempo and the report stays kept
            receipt = await asyncio.wait_for(
                self.backend_client.report_live_weights(report["inclusion_block"], report["cycle_ids"]),
                timeout=SETTLEMENT_REPORTING_BUDGET_SECONDS,
            )
            return receipt is not None
        except BackendRejected as exc:
            self.log.bind(**{"error": str(exc), **report}).error(
                "[settlement] live weights report rejected by the backend; dropped"
            )
            return True
        except Exception as exc:
            self.log.warning(
                "[settlement] live weights report failed; kept for the next tempo",
                error=str(exc),
                inclusion_block=report["inclusion_block"],
            )
            return False

    def settlement_burner(self, miners) -> str | None:
        """The verified burner. A test network has none, so our own hotkey stands in; on mainnet a burner that fails
        its check is None and nothing is reported or paid to a substitute."""
        burner = verified_burner_hotkey(miners)
        if burner is None and settings.BITTENSOR_NETWORK != "finney":
            return self.backend_client.keypair.ss58_address
        return burner

    async def current_tempo(self) -> tuple[int, int, int]:
        client = self.subtensor_client
        tempo, block = map(int, await client.run_chain_read(lambda: (client.get_tempo(), client.get_current_block())))
        return tempo_index(block, tempo), tempo, block

    async def current_block_or_none(self) -> int | None:
        try:
            return await self.subtensor_client.run_chain_read(self.subtensor_client.get_current_block)
        except Exception:
            return None

    async def _fetch_settled_window(self, index: int, tempo: int):
        try:
            return await self.backend_client.get_settled_weights(index, tempo)
        except Exception as exc:
            self.log.error(
                "[settlement] settled weights request raised", tempo_index=index, error=str(exc)
            )
            return None

    async def _submit_vector(self, vector: dict[str, float], active_hotkeys: set[str]) -> tuple[bool, int | None]:
        """Whether the chain accepted the vector, and the block read right after it in the same chain call."""
        try:
            return await self.subtensor_client.set_weights(
                miner_scores=vector,
                active_hotkeys=active_hotkeys,
                wait_for_inclusion=True,
                include_registered_scored=True,
            )
        except Exception as exc:
            self.log.error("[settlement] set_weights raised", error=str(exc))
            return False, None

    async def submit_settled_window(self, active_hotkeys: set[str]) -> bool:
        """DAH-4001 enforce: submit the backend's settled vector for this tempo. When the backend cannot serve one
        (unreachable, or nothing scored in its window) submit nothing: the chain keeps paying the weights already
        in force, and an unreachable backend is asked again on the next tick. Returns whether this tempo is settled
        on chain."""
        index, tempo, block_before = await self.current_tempo()
        if index == getattr(self, "_settled_tempo_done", None):
            return True
        # a window that landed but is not reported reads as not landed, and the next one would decide its deposits
        # again: it waits, and the landed vector stays in force meanwhile
        if not await self._retry_pending_inclusion():
            self.log.error(
                "[settlement] an accepted window is not reported yet; the next one waits",
                tempo_index=index,
            )
            await self._alert_if_near_activity_cutoff()
            return False
        if not await self._recover_window():
            await self._alert_if_near_activity_cutoff()
            return False
        window_index = self._unlanded_window[0] if self._unlanded_window else index
        # Fetching freezes the window. Preserve its index before either the fetch or the
        # chain write can take effect, even if neither pending-report write later succeeds.
        if self._unlanded_window is None or self._unlanded_window[1] is None:
            # Recovery can observe a landing newer than the head sampled by current_tempo.
            # Persist that floor too, so a restart cannot attribute it to this window.
            baseline = max(block_before, self._latest_inclusion_block)
            if not await self._keep_unlanded_window((window_index, baseline)):
                return False
        window = await self._fetch_settled_window(window_index, tempo)
        if window is not None and window.inclusion_block is not None:
            await self._keep_unlanded_window(None)  # a stale keep of a window already on chain: never sent twice
            return False
        if window is None or not any(window.hotkey_scores.values()):  # all zero would land as uniform weights
            if window is not None:
                await self._keep_unlanded_window(None)
            if window is not None and window_index == index:
                self._settled_tempo_done = index  # frozen empty: asking again only gets the same answer
            self.log.error(
                "[settlement] no settled window; the weights in force stay",
                tempo_index=index,
                reason="backend unreachable" if window is None else "empty window",
            )
            await self._alert_if_near_activity_cutoff()
            return False
        accepted, block = await self._submit_vector(window.hotkey_scores, active_hotkeys)
        if accepted:
            self._settled_tempo_done = index
            # the block read before the submission when the read after it fails: the window's deposits are owed
            # back only once its inclusion is reported, so it is never left unreported
            await self._confirm_inclusion(window_index, block if block is not None else block_before)
        else:
            await self._alert_if_near_activity_cutoff()
        self.log.info(
            "[settlement] window submitted"
            if accepted
            else "[settlement] window submission failed",
            tempo_index=window_index,
            submitted_in_tempo=index,
            cycles=len(window.cycle_ids),
            hotkeys=len(window.hotkey_scores),
            withheld_shares=window.withheld_count,
            withheld_total=window.withheld_total,
            refunded_shares=window.refunded_count,
            refunded_total=window.refunded_total,
            mass_inactive_skipped=window.mass_inactive_skipped,
        )
        return accepted

    async def _pending_inclusions(self) -> dict[str, int] | None:
        """None when Redis cannot be read: the caller must not write the map back, or it erases older entries."""
        try:
            kept = await self.redis_service.get(PENDING_INCLUSION_KEY)
        except Exception:
            return None
        return {**(json.loads(kept) if kept else {}), **self._unacknowledged_inclusions}

    async def _confirm_inclusion(self, index: int, block: int) -> bool:
        """Tell the backend the block read right after the chain accepted the tempo's vector (the extrinsic landed
        at or just before it); kept before the report, so a restart while it is in flight does not lose it, and
        retried until the backend answers. Returns whether it answered."""
        self._latest_inclusion_block = max(self._latest_inclusion_block, block)
        await self._keep_pending_inclusion(index, block)
        try:
            confirmed = await self.backend_client.report_settled_weights_result(index, block)
        except Exception as exc:
            self.log.warning(
                "[settlement] inclusion report raised", tempo_index=index, error=str(exc)
            )
            confirmed = None
        # Clear only this window, and only after acknowledgement. If clearing fails,
        # retain its exact inclusion for the next retry, including after a restart.
        if confirmed is not None and self._unlanded_window and self._unlanded_window[0] == index:
            if not await self._keep_unlanded_window(None):
                return False
        # kept again when unanswered: the keep above may have met a Redis that has recovered since
        await self._keep_pending_inclusion(index, block if confirmed is None else None)
        return confirmed is not None

    async def _keep_pending_inclusion(self, index: int, block: int | None) -> bool:
        # None drops the tempo's entry. Each tempo's stays until its own acknowledgement: a later one never clears it
        if block is None:
            self._unacknowledged_inclusions.pop(str(index), None)
        else:
            self._unacknowledged_inclusions[str(index)] = block
        pending = await self._pending_inclusions()
        if pending is None:
            self.log.warning(
                "[settlement] could not read the pending inclusions; left as they are",
                tempo_index=index,
            )
            return False
        if block is None:
            pending.pop(str(index), None)
        else:
            pending[str(index)] = block
        try:
            return bool(await self.redis_service.set(PENDING_INCLUSION_KEY, json.dumps(pending)))
        except Exception as exc:
            self.log.warning("[settlement] could not keep the pending inclusions", error=str(exc))
            return False

    async def drain_pending_after_live(self) -> None:
        """A backend outage must not prevent the live submission or discard its predecessor."""
        try:
            await asyncio.wait_for(self._retry_pending_inclusion(), timeout=SETTLEMENT_REPORTING_BUDGET_SECONDS)
        except TimeoutError:
            self.log.warning("[settlement] inclusion still pending after live submission")

    async def _retry_pending_inclusion(self) -> bool:
        """Whether every kept inclusion is acknowledged now; stops at the first one the backend does not take."""
        pending = await self._pending_inclusions()
        if pending is None:
            return False
        if pending and not await self._load_unlanded_window():
            return False
        for index, block in sorted(pending.items()):
            if not await self._confirm_inclusion(int(index), int(block)):
                return False
        return True

    async def _load_unlanded_window(self, *, allow_unavailable: bool = False) -> bool:
        if self._unlanded_window is not None:
            return True
        try:
            raw = await self.redis_service.get(UNLANDED_WINDOW_KEY)
        except Exception as exc:
            if allow_unavailable and isinstance(exc, (OSError, redis.exceptions.RedisError)):
                self.log.warning("[settlement] saved window unavailable, continuing live weights", error=str(exc))
                self._live_sent_window_unread = True
                return True
            self.log.error("[settlement] cannot read the saved window", error=str(exc))
            return False
        try:
            kept = json.loads(raw) if raw else None
            if kept is not None:
                if not isinstance(kept, list) or len(kept) != 2:
                    raise ValueError("invalid saved window")
                index, before = kept
                window = (int(index), int(before) if before is not None else None)
                if self._live_sent_window_unread:
                    window = (window[0], None)
                    if not await self._keep_unlanded_window(window):
                        return allow_unavailable
                self._unlanded_window = window
            self._live_sent_window_unread = False
        except Exception as exc:
            self.log.error("[settlement] cannot read the saved window", error=str(exc))
            return False
        return True

    async def _recover_window(self, *, before_live: bool = False) -> bool:
        """Only attribute LastUpdate while the saved attempt is the sole possible writer."""
        if not await self._load_unlanded_window():
            return False
        if self._unlanded_window is None or self._unlanded_window[1] is None:
            return True
        index, before = self._unlanded_window
        if before_live:
            pending = await self._pending_inclusions()
            if pending is None:
                return False
            if str(index) in pending:
                return await self._handoff_landing(index, int(pending[str(index)]))
        try:
            landed = await self.subtensor_client.run_chain_read(self.subtensor_client.get_my_last_update_block)
        except Exception as exc:
            self.log.error("[settlement] cannot read where weights landed", tempo_index=index, error=str(exc))
            return False
        if landed <= before:
            return True
        if before_live:
            return await self._handoff_landing(index, landed)
        return await self._confirm_inclusion(index, landed)

    async def _handoff_landing(self, index: int, landed: int) -> bool:
        # The in-memory copy alone cannot survive a restart after live weights replace LastUpdate.
        # Save the exact block first. Only then can this window leave the retry queue.
        if not await self._keep_pending_inclusion(index, landed):
            return False
        return await self._keep_unlanded_window(None)

    async def prepare_live_submission(self) -> bool:
        """Resolve any earlier landing before a live submission can replace LastUpdate.
        If it never landed, persist the window without a chain baseline until enforce retries it.
        """
        # Live weights must keep going out during Redis outages. An enforce rollback
        # requires both settlement keys drained first. Never ignore a known or malformed window.
        allow_unavailable = settings.SETTLEMENT_MODE in ("off", "shadow") and not self._unacknowledged_inclusions
        if not await self._load_unlanded_window(allow_unavailable=allow_unavailable):
            return False
        if self._unlanded_window is None or self._unlanded_window[1] is None:
            return True
        if not await self._recover_window(before_live=True):
            return False
        if self._unlanded_window is None:
            return True
        return await self._keep_unlanded_window((self._unlanded_window[0], None))

    async def _keep_unlanded_window(self, unlanded: tuple[int, int | None] | None) -> bool:
        try:
            if not await self.redis_service.set(UNLANDED_WINDOW_KEY, json.dumps(unlanded)):
                self.log.error("[settlement] saved window write refused")
                return False
        except Exception as exc:
            self.log.warning("[settlement] could not keep the unlanded window", error=str(exc))
            return False
        self._unlanded_window = unlanded
        return True

    async def _alert_if_near_activity_cutoff(self) -> None:
        """Error-log when no weights of ours were accepted for more than half the subnet's activity cutoff."""
        client = self.subtensor_client

        def read_activity() -> tuple[int, int]:
            blocks_since_update = client.get_last_update(client.get_current_block())
            return blocks_since_update, int(client.subtensor.get_subnet_hyperparameters(client.netuid).activity_cutoff)

        try:
            blocks_since_update, activity_cutoff = await client.run_chain_read(read_activity)
        except Exception as exc:
            self.log.warning("[settlement] could not read activity cutoff", error=str(exc))
            return
        if blocks_since_update * 2 < activity_cutoff:
            return
        self.log.error(
            "[settlement] no accepted weights for more than half the activity cutoff; the validator goes inactive at the cutoff",
            blocks_since_update=blocks_since_update,
            activity_cutoff=activity_cutoff,
        )

    async def shadow_settled_window(self, live_scores: dict[str, float]) -> None:
        """DAH-4001 shadow: fetch this tempo's settled vector and log how far it sits from the live one just
        submitted. Never raises: shadow is a comparison and must not end the sync tick."""
        try:
            await asyncio.wait_for(
                self._log_settled_window_against_live(live_scores), timeout=SHADOW_COMPARISON_BUDGET_SECONDS
            )
        except Exception as exc:
            self.log.error("[settlement] shadow comparison failed", error=str(exc))

    async def _log_settled_window_against_live(self, live_scores: dict[str, float]) -> None:
        index, tempo, _ = await self.current_tempo()
        if index == getattr(self, "_settled_tempo_done", None):
            return
        if self._unlanded_window is not None or self._live_sent_window_unread:
            # a later window fetched now would take over the refunds this one still pays when enforce retries it
            self.log.warning("[settlement] shadow: saved window pending or unread; not compared", tempo_index=index)
            return
        window = await self._fetch_settled_window(index, tempo)
        if window is None:
            self.log.warning("[settlement] shadow: backend unreachable", tempo_index=index)
            return
        self._settled_tempo_done = index
        self.log.info(
            "[settlement] shadow window",
            tempo_index=index,
            cycles=len(window.cycle_ids),
            hotkeys=len(window.hotkey_scores),
            withheld_shares=window.withheld_count,
            withheld_total=window.withheld_total,
            refunded_shares=window.refunded_count,
            refunded_total=window.refunded_total,
            mass_inactive_skipped=window.mass_inactive_skipped,
            share_moved_vs_live=round(share_moved(live_scores, window.hotkey_scores), 6),
        )
