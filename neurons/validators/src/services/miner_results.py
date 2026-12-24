import logging
from collections.abc import Callable, Iterator

from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    ExecutorSSHInfo,
)
from incentive.config import BASE_GPU_MAP
from payload_models.payloads import (
    MinerJobRequestPayload,
)

from core.config import settings
from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.task.availability import (
    availability_errors,
    build_executor_unreachable_by_miner_event,
    build_rented_executor_not_listed_event,
)
from services.task.result_handler import rental_pay_flags
from services.task.models import JobResult
from services.task.pipeline import YieldedToRecheck

logger = logging.getLogger("services.miner_service")

# Emitted instead of a validation result for an executor under a special manual (bare-metal)
# rental. Distinct string so manual passes are greppable in Loki and can never be mistaken for a
# node that actually passed validation -- nothing about this node was verified.
MANUAL_RENTAL_FORCED_PASS_EVENT = "Executor force-passed as special manual rental (not validated)"


class MinerResults:
    def __init__(self, express_passed: Callable[[str, str, str], bool]):
        self.express_passed = express_passed
        # per miner hotkey, the rented executor uuids it left out of its previous answer (one-cycle grace: a
        # single miss is mostly a key upload that missed the miner's 10 s window, so the row starts at the second).
        # shortcut: in memory, so a restart costs one extra cycle before a real outage is reported.
        self.rented_missed_last_cycle: dict[str, set[str]] = {}

    def should_process_miner_answer(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        msg: AcceptSSHKeyRequest,
        executor_id: str | None,
    ) -> bool:
        # Process empty answers too when manual rentals or missing nodes still need rows.
        return bool(
            msg.executors
            or self.has_manual_rental_executors(payload, rented_data)
            or self.has_not_listed_rented_executors(payload, rented_data, msg.executors, executor_id)
            or self.build_unreachable_known_results(payload, rented_data, msg, executor_id, log=False)
        )

    def append_miner_answer_rows(
        self,
        results: list[JobResult],
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        msg: AcceptSSHKeyRequest,
        executor_id: str | None,
        answered_at: float,
    ) -> None:
        # Only rows inferred from the answer can be superseded by a later express pass.
        results.extend(self.build_manual_rental_results(payload, rented_data, existing=results))
        answer_rows = self.build_not_listed_rented_results(
            payload, rented_data, msg.executors, executor_id
        ) + self.build_unreachable_known_results(payload, rented_data, msg, executor_id)
        for row in answer_rows:
            row.observed_at = answered_at
        results.extend(answer_rows)

    def filter_task_results(
        self,
        executors: list[ExecutorSSHInfo],
        raw_results: list,
        default_extra: dict,
    ) -> list[JobResult]:
        # keep successful JobResults; log every executor whose task ended in an
        # exception/timeout/empty result instead of silently dropping it (DAH-2365)
        results: list[JobResult] = []
        for executor_info, result in zip(executors, raw_results):
            if isinstance(result, YieldedToRecheck):
                # DAH-8886: the recheck that follows gives this node its row
                continue
            if result and not isinstance(result, BaseException):
                results.append(result)
                continue
            if result is None:
                error_type = None
                error = "empty result"
            else:
                error_type = type(result).__name__
                # str(TimeoutError()) is "", so fall back to the type name to avoid an empty error
                error = str(result) or error_type
            logger.warning(
                _m(
                    "Executor task dropped without result",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": str(executor_info.uuid),
                            "executor_ip_address": executor_info.address,
                            "error_type": error_type,
                            "error": error,
                        }
                    ),
                ),
            )
        return results

    def _iter_manual_rental_candidates(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
    ):
        """Yield (executor_uuid, info, rented_executor) for this miner's force-passable rentals.

        Shared by the cheap `has_manual_rental_executors` probe and the actual synthesis so the
        two can never disagree about which executors qualify.
        """
        if not rented_data or not rented_data.manual_rental_executors:
            return

        for executor_uuid, info in rented_data.manual_rental_executors.items():
            executor_uuid = str(executor_uuid)

            rented_executor = rented_data.executors.get(executor_uuid)
            if not rented_executor:
                # Flagged by the backend but not listed as rented (e.g. the pod is DELETING, which
                # get_rented_pods_with_ports excludes). Without an address there is nothing to build.
                continue
            if rented_executor.miner_hotkey != payload.miner_hotkey:
                # Belongs to a different miner's job request.
                continue
            if info.gpu_model not in BASE_GPU_MAP:
                # A real result can never reach the incentive layer with an unknown model --
                # GpuModelValidCheck is fatal and halts the pipeline first. A synthetic one skips
                # the whole pipeline, so it has to make that check itself: RentalPriceIncentive's
                # get_base_model_for_gpu does a raising BASE_GPU_MAP[...] subscript, and it is
                # called from calculate_mining_scores, which has no per-result try/except. An
                # unknown model (e.g. a SKU retired from the map since the rental was created)
                # would therefore abort weight-setting for EVERY miner on the subnet this cycle.
                # Dropping the entry costs this one node its emission; raising costs everyone's.
                logger.warning(
                    _m(
                        "Manual rental executor has a GPU model that is not in BASE_GPU_MAP; "
                        "skipping its forced pass to protect this cycle's weight calculation",
                        extra=get_extra_info({
                            "job_batch_id": payload.job_batch_id,
                            "miner_hotkey": payload.miner_hotkey,
                            "executor_uuid": executor_uuid,
                            "gpu_model": info.gpu_model,
                        }),
                    ),
                )
                continue

            yield executor_uuid, info, rented_executor

    def has_manual_rental_executors(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
    ) -> bool:
        """Whether this miner has any force-passable manual rental, without building anything.

        Used to decide whether a zero-executor AcceptSSHKeyRequest is a genuine miner failure or
        the expected shape when every executor has been handed to a renter.
        """
        return any(self._iter_manual_rental_candidates(payload, rented_data))

    def build_manual_rental_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        existing: list[JobResult],
    ) -> list[JobResult]:
        """Synthesise forced-pass results for this miner's special manual (bare-metal) rentals.

        A manually-rented node is handed to the renter at root level and the platform stops
        provisioning it, so the miner can no longer install our SSH key on it. The miner silently
        drops such an executor from AcceptSSHKeyRequest (it filters on a successful pubkey upload),
        which means TaskService.create_task never runs for it and it would score 0. The forced pass
        therefore has to be synthesised out here, from the backend's list, rather than short-circuited
        inside per-executor validation.

        The node is never contacted: score, gpu_model and gpu_count come entirely from the backend.

        `spec` is deliberately left None. The backend skips its whole executor upsert on a null spec,
        which is what we want -- a synthesised spec that validated but disagreed with the stored row
        would flip the executor inactive and take billing down with it.
        """
        already_scored = {str(result.executor_info.uuid) for result in existing}
        results: list[JobResult] = []

        for executor_uuid, info, rented_executor in self._iter_manual_rental_candidates(
            payload, rented_data
        ):
            if executor_uuid in already_scored:
                # The node answered after all. A real result always beats a synthesised one.
                continue

            try:
                executor_port = int(rented_executor.executor_ip_port)
            except (TypeError, ValueError):
                executor_port = 0

            executor_info = ExecutorSSHInfo(
                uuid=executor_uuid,
                address=rented_executor.executor_ip_address,
                port=executor_port,
                # No SSH is attempted for a manual rental; these exist only to satisfy the model.
                ssh_username="",
                ssh_port=0,
                python_path="",
                root_dir="",
            )

            # Read the incentive-layer gates off rented_data exactly as ResultHandler does, rather
            # than hardcoding them: forcing score=1.0 buys a place in the mining pool, it does not
            # exempt the node from spot-tier or Discord exclusions.
            pay_flags = rental_pay_flags(rented_data, executor_uuid)
            is_in_maintenance = executor_uuid in (rented_data.maintenance_executor_ids or [])
            discord_connected_ids = rented_data.provider_discord_connected_executor_ids
            provider_discord_connected = (
                True if discord_connected_ids is None else executor_uuid in discord_connected_ids
            )

            log_text = _m(
                MANUAL_RENTAL_FORCED_PASS_EVENT,
                extra=get_extra_info({
                    "job_batch_id": payload.job_batch_id,
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_uuid": executor_uuid,
                    "executor_ip_address": rented_executor.executor_ip_address,
                    "gpu_model": info.gpu_model,
                    "gpu_count": info.gpu_count,
                    "reason": "special_manual_rental",
                }),
            ).to_full_string()

            results.append(
                JobResult(
                    spec=None,
                    executor_info=executor_info,
                    score=1.0,
                    job_score=1.0,
                    job_batch_id=payload.job_batch_id,
                    log_status="success",
                    log_text=log_text,
                    gpu_model=info.gpu_model,
                    gpu_count=info.gpu_count,
                    # Rented exempts the minimum-driver gate, which we cannot measure here.
                    is_rented=True,
                    # Not measurable without the node; a false reading would silently cut the score.
                    sysbox_runtime=True,
                    is_spot=pay_flags["is_spot"],
                    is_on_spot_pay_list=pay_flags["is_on_spot_pay_list"],
                    is_flex=pay_flags["is_flex"],
                    provider_discord_connected=provider_discord_connected,
                    is_in_maintenance=is_in_maintenance,
                )
            )

        if results:
            logger.info(
                _m(
                    "Forced pass for special manual rentals",
                    extra=get_extra_info({
                        "job_batch_id": payload.job_batch_id,
                        "miner_hotkey": payload.miner_hotkey,
                        "executors": len(results),
                        "executor_uuids": [str(r.executor_info.uuid) for r in results],
                    }),
                ),
            )

        return results

    def _missing_rented(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> Iterator[tuple[str, RentedExecutor]]:
        """Yield (executor_uuid, rented_executor) for this miner's rented executors missing from
        ``miner_returned_executors`` (DAH-3558). Shared by the cheap
        ``has_not_listed_rented_executors`` probe and ``build_not_listed_rented_results`` so the
        two never disagree.

        Only the cycle's whole-miner request (``executor_id`` None) reports: the express lane and
        the rental key-submit ask for one executor and keep their own retry when the miner does
        not return it (DAH-2958). The rented list is the backend's, subnet-wide, with no validator
        assignment on it; like the manual-rental synthesis this assumes the one-validator
        deployment prod runs (every ``miner_executor.validator_hotkey`` row is ours) — a second
        validator would need the portal's assignment here.
        """
        if not rented_data or executor_id is not None:
            return

        miner_returned_ids = {str(executor.uuid).lower() for executor in miner_returned_executors}
        manual_rental_ids = {
            str(uuid).lower() for uuid in (rented_data.manual_rental_executors or {})
        }

        for raw_uuid, rented_executor in rented_data.executors.items():
            executor_uuid = str(raw_uuid).lower()
            if rented_executor.miner_hotkey != payload.miner_hotkey:
                continue
            if executor_uuid in miner_returned_ids or executor_uuid in manual_rental_ids:
                continue
            yield executor_uuid, rented_executor

    def _not_listed_rented_to_report(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> Iterator[tuple[str, RentedExecutor]]:
        """The missing rented executors that get a row: only those the miner also left out of its previous
        answer (one-cycle grace)."""
        for executor_uuid, rented_executor in self._missing_rented(
            payload, rented_data, miner_returned_executors, executor_id
        ):
            if executor_uuid not in self.rented_missed_last_cycle.get(payload.miner_hotkey, ()):
                continue
            yield executor_uuid, rented_executor

    def has_not_listed_rented_executors(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> bool:
        """Whether an empty answer from the miner still has rented executors to report (DAH-3558).

        A miner whose only executors are rented and down answers with zero executors; that used to
        end as one miner-level failure row and nothing about the nodes.
        """
        # the raw list, not the graced one: a first miss must still reach the build, which records it
        return any(
            self._missing_rented(
                payload, rented_data, miner_returned_executors, executor_id
            )
        )

    def build_not_listed_rented_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> list[JobResult]:
        """One failed result per rented executor of this miner that its answer left out (DAH-3558).

        A node the miner does not put in ``AcceptSSHKeyRequest.executors`` gets no pipeline, and
        the wave writes nothing about it: no report row, no availability error. The backend's
        staleness sweep (EXECUTOR_INACTIVE_MID_RENTAL, lium-platform penalty_trigger.py) reads the
        row as the silence it replaces: ``stale_window_penalises`` drops this code before it
        decides (lium-platform#509, the on-switch prerequisite), so a stale window's verdict is
        what it was before the row existed. Why the miner
        left the node out is not known here (providers run their own miner versions), so the row
        says only that the miner did not return it.

        ``miner_returned_executors`` is the miner's answer before any lane filtering: an executor
        the express lane holds was still returned by the miner, and every real result is for a
        returned executor, so a uuid gets one row at most. Manual rentals are skipped — the miner
        cannot install a key on a node handed to the renter at root, and
        ``build_manual_rental_results`` synthesises their pass. The node is never contacted;
        address and port come from the backend's rented list. Flag off: [].
        """
        results = [
            self._not_listed_rented_job_result(payload, executor_uuid, rented_executor)
            for executor_uuid, rented_executor in self._not_listed_rented_to_report(
                payload, rented_data, miner_returned_executors, executor_id
            )
        ]
        if rented_data and executor_id is None:
            # this miner's misses replace its previous ones: a node it returned, or whose rental ended, drops out
            self.rented_missed_last_cycle[payload.miner_hotkey] = {
                executor_uuid
                for executor_uuid, _ in self._missing_rented(
                    payload, rented_data, miner_returned_executors, executor_id
                )
            }
        if results:
            logger.info(
                _m(
                    "Rented executors missing from the miner's answer reported",
                    extra=get_extra_info({
                        "job_batch_id": payload.job_batch_id,
                        "miner_hotkey": payload.miner_hotkey,
                        "executor_uuids": [result.executor_info.uuid for result in results],
                        "count": len(results),
                    }),
                ),
            )
        return results

    def _not_listed_rented_job_result(
        self, payload: MinerJobRequestPayload, executor_uuid: str, rented_executor: RentedExecutor
    ) -> JobResult:
        """The failed result for one rented executor the miner did not return (DAH-3558): the
        event, its log line and the ``JobResult`` the cycle stores."""
        try:
            executor_port = int(rented_executor.executor_ip_port)
        except (TypeError, ValueError):
            executor_port = 0

        event = build_rented_executor_not_listed_event(
            executor_uuid=executor_uuid,
            host=rented_executor.executor_ip_address,
            port=executor_port,
            miner_hotkey=payload.miner_hotkey,
        )
        log_text = _m(
            event.event,
            extra=get_extra_info({
                **event.model_dump(mode="json"),
                "job_batch_id": payload.job_batch_id,
                "miner_hotkey": payload.miner_hotkey,
                "executor_uuid": executor_uuid,
                "executor_ip_address": rented_executor.executor_ip_address,
                "executor_port": executor_port,
                "rented_pods": [pod.pod_id for pod in rented_executor.pods],
            }),
        )
        logger.warning(log_text)
        return JobResult(
            spec=None,
            executor_info=ExecutorSSHInfo(
                uuid=executor_uuid,
                address=rented_executor.executor_ip_address,
                port=executor_port,
                # The miner never handed over SSH details; these only satisfy the model.
                ssh_username="",
                ssh_port=0,
                python_path="",
                root_dir="",
            ),
            score=0,
            job_score=0,
            collateral_deposited=False,
            job_batch_id=payload.job_batch_id,
            log_status="error",
            log_text=log_text.to_full_string(),
            validation_event=event,
            gpu_model=None,
            gpu_count=0,
            sysbox_runtime=False,
            is_rented=True,
            availability_errors=[
                error.model_dump(mode="json") for error in availability_errors([event])
            ],
            failure_reason_code=event.reason_code,
        )

    def build_unreachable_known_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        msg: AcceptSSHKeyRequest,
        executor_id: str | None,
        log: bool = True,
    ) -> list[JobResult]:
        """One failed result per unrented executor the miner knows and did not return.

        ``msg.known_executor_ids`` minus ``msg.executors`` is what the miner tried and could not
        reach (DAH-3338). Rented ones are left to ``build_not_listed_rented_results``; only the
        cycle's whole-miner request reports, as there. A miner that predates the field sends None
        and gets nothing. Flag off: [].

        A miner that reached none of its nodes is down itself (its own network, a restart), not its
        nodes: that wave writes none of these rows, so one miner-side blip does not mark every node
        down (Pixel, 19 Oct). A node that answered with a refusal (``refused_executors``) was reached. Manual rentals are left out, as the miner cannot reach them anyway. The
        zero-executor wave then fails as before.
        """
        if (
            not settings.UNREACHABLE_EXECUTOR_REPORT_ENABLED
            or msg.known_executor_ids is None
            or executor_id is not None
        ):
            return []
        known = list(dict.fromkeys(str(uuid).lower() for uuid in msg.known_executor_ids))
        reached = {str(executor.uuid).lower() for executor in msg.executors}
        manual = {str(uuid).lower() for uuid in ((rented_data and rented_data.manual_rental_executors) or {})}
        reachable = set(known) - manual
        # a node that answered with a refusal was reached: the miner is up even when no node took the key
        refused = {str(uuid).lower(): str(text)[:200] for uuid, text in (msg.refused_executors or {}).items()}
        if reachable and not (reached | refused.keys()) & reachable:
            if log:
                logger.warning(
                    _m(
                        "Miner reached none of its known executors; no unreachable rows this wave",
                        extra=get_extra_info({
                            "job_batch_id": payload.job_batch_id,
                            "miner_hotkey": payload.miner_hotkey,
                            "known": len(reachable),
                        }),
                    )
                )
            return []
        # The express lane verified it under this cycle's id after the miner's list came in (a node back from a
        # reboot): that pass stands, or this stale row would hide the node until the next cycle.
        skip = reached | manual | {
            uuid for uuid in known if self.express_passed(uuid, payload.job_batch_id, payload.miner_hotkey)
        }
        if rented_data:
            skip |= {str(uuid).lower() for uuid in rented_data.executors}
        results = []
        for executor_uuid in known:
            if executor_uuid in skip:
                continue
            event = build_executor_unreachable_by_miner_event(
                executor_uuid=executor_uuid, miner_hotkey=payload.miner_hotkey, refusal=refused.get(executor_uuid)
            )
            log_text = _m(
                event.event,
                extra=get_extra_info({
                    **event.model_dump(mode="json"),
                    "job_batch_id": payload.job_batch_id,
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_uuid": executor_uuid,
                }),
            )
            if log:
                logger.warning(log_text)
            results.append(
                JobResult(
                    spec=None,
                    executor_info=ExecutorSSHInfo(
                        uuid=executor_uuid,
                        # The miner sends only the id of a node it could not reach.
                        address="",
                        port=0,
                        ssh_username="",
                        ssh_port=0,
                        python_path="",
                        root_dir="",
                    ),
                    score=0,
                    job_score=0,
                    collateral_deposited=False,
                    job_batch_id=payload.job_batch_id,
                    log_status="error",
                    log_text=log_text.to_full_string(),
                    validation_event=event,
                    gpu_model=None,
                    gpu_count=0,
                    sysbox_runtime=False,
                    is_rented=False,
                    availability_errors=[
                        error.model_dump(mode="json") for error in availability_errors([event])
                    ],
                    failure_reason_code=event.reason_code,
                )
            )
        return results

    def build_failed_job_result(self, payload: MinerJobRequestPayload, reason: str):
        executor_info = ExecutorSSHInfo(
            # Special uuid for failed miners
            uuid="11111111-1111-1111-1111-111111111111",
            address=payload.miner_address,
            port=payload.miner_port,
            ssh_username="unknown",
            ssh_port=0,
            python_path="",
            root_dir="",
        )

        job_result = JobResult(
            spec=None,
            executor_info=executor_info,
            score=0,
            job_score=0,
            collateral_deposited=False,
            job_batch_id=payload.job_batch_id,
            log_status="error",
            log_text=reason,
            gpu_model=None,
            gpu_count=0,
            sysbox_runtime=False,
        )

        return {
            "miner_hotkey": payload.miner_hotkey,
            "miner_coldkey": payload.miner_coldkey,
            "results": [job_result],
        }
