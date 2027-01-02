from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

from core.utils import _m, get_extra_info, get_logger
from services.redis_service import DUPLICATED_MACHINE_SET, gpu_uuid_key

from ..messages import DuplicateExecutorMessages as Msg, render_message
from ..models import JobResult
from ..pipeline import CheckResult, Context

logger = get_logger(__name__)

CYCLE_CHECK_ID = "executor.cycle.duplicate_across_miners"
# Loki key for the cycle-level verdicts below, enforced or observed.
ACROSS_MINERS_OUTCOME = "DUPLICATE_ACROSS_MINERS"
GPU_ALIAS_OUTCOME = "GPU_ALIAS_SAME_MINER"
GPU_ALIAS_CHECK_ID = "executor.cycle.gpu_alias_same_miner"

MATCH_SSH_ENDPOINT = "ssh_endpoint"
MATCH_EXECUTOR_UUID = "executor_uuid"
MATCH_IP_PORT = "ip_port"
MATCH_GPU_UUID = "gpu_uuid"
MATCH_SSH_HOST_KEY = "ssh_host_key"


class DuplicateExecutorCheck:
    """Ensure a miner is not registering the same executor UUID multiple times.

    The original pipeline cleared verification when Redis flagged duplicates. Keeping the
    guard avoids wasted scoring cycles and enforces one-to-one miner/executor mappings.

    The set is fed by the backend and keyed per miner hotkey, so it cannot see one machine that
    two hotkeys report under one executor UUID (the backend keeps a single row for it). That case
    is settled once per cycle, after every pipeline has ended, by `keep_one_miner_per_executor`.
    """

    check_id = "executor.validate.duplicate"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        redis_service = ctx.services.redis
        is_duplicate = await redis_service.is_elem_exists_in_set(
            DUPLICATED_MACHINE_SET,
            f"{ctx.miner_hotkey}:{ctx.executor.uuid}",
        )

        if is_duplicate:
            what: dict[str, str] = {
                "executor_uuid": ctx.executor.uuid,
                "miner_hotkey": ctx.miner_hotkey,
            }
            event = render_message(
                Msg.DUPLICATE,
                ctx=ctx,
                check_id=self.check_id,
                what=what,
            )
            return CheckResult(
                passed=False,
                event=event,
                updates={"clear_verified_job_info": True},
            )

        event = render_message(
            Msg.UNIQUE,
            ctx=ctx,
            check_id=self.check_id,
            what={"executor_uuid": ctx.executor.uuid},
        )
        return CheckResult(passed=True, event=event)


@dataclass(frozen=True)
class AcrossMinersDuplicate:
    """One scored copy of a machine that two or more miner hotkeys reported this cycle."""

    executor_uuid: str
    hotkey: str
    other_hotkeys: tuple[str, ...]
    matched_on: str
    # set when this copy loses its score: the hotkey that keeps it
    kept_by: str | None
    enforced: bool


def _ssh_endpoint(result: JobResult) -> str:
    info = result.executor_info
    return f"{info.address.strip().lower()}:{info.ssh_port}"


def _gpu_uuids(result: JobResult) -> list[str]:
    details = ((result.spec or {}).get("gpu") or {}).get("details") or []
    # one spelling per card, so two spellings of one UUID are the same GPU
    return sorted({gpu_uuid_key(str(d["uuid"])) for d in details if isinstance(d, dict) and d.get("uuid")})


def _reported_keys(result: JobResult) -> list[tuple[str, str]]:
    info = result.executor_info
    keys = [
        (MATCH_EXECUTOR_UUID, str(info.uuid).lower()),
        (MATCH_IP_PORT, f"{info.address.strip().lower()}:{info.port}"),
    ]
    keys.extend((MATCH_GPU_UUID, uuid) for uuid in _gpu_uuids(result))
    return keys


def _uuid_key(result: JobResult) -> str:
    """The executor UUID in the backend's spelling."""
    reported = str(result.executor_info.uuid)
    try:
        return str(UUID(reported))
    except ValueError:
        return reported.lower()


def _listed_elsewhere(hotkey: str, result: JobResult, owner_hotkeys: dict[str, str]) -> bool:
    return owner_hotkeys.get(_uuid_key(result), hotkey) != hotkey


def _listed_copies(copies: list[tuple[str, JobResult]], owner_hotkeys: dict[str, str]) -> dict[str, str]:
    """The listed hotkey of each executor UUID that has its listed copy in `copies`."""
    return {_uuid_key(result): hotkey for hotkey, result in copies if owner_hotkeys.get(_uuid_key(result)) == hotkey}


def _keeper(
    copies: list[tuple[str, JobResult]], rental_hotkeys: dict[str, str], listed_scored: dict[str, str]
) -> str:
    """A copy under another hotkey than the one its UUID scored under (`listed_scored`) keeps the score
    only when every copy is one. Among the rest: the hotkey the backend's rental names, then a hotkey
    with a rented copy, then the hotkey whose SS58 address sorts first. Copies under one executor UUID
    all read as rented, so the rental's own hotkey decides between them."""
    copies = [copy for copy in copies if not _listed_elsewhere(*copy, listed_scored)] or copies
    hotkeys = {hotkey for hotkey, _ in copies}
    holders = {
        rental_hotkeys.get(str(result.executor_info.uuid).lower()) for _, result in copies if result.is_rented
    } & hotkeys
    rented = {hotkey for hotkey, result in copies if result.is_rented}
    return min(holders or rented or hotkeys)


def _log(duplicate: AcrossMinersDuplicate, result: JobResult, default_extra: dict | None) -> None:
    if duplicate.kept_by is not None:
        message = (
            "Executor scored under two miner hotkeys this cycle; one hotkey keeps the score"
            if duplicate.enforced
            else "Executor scored under two miner hotkeys this cycle (observe mode, both keep the score)"
        )
    elif duplicate.matched_on == MATCH_SSH_HOST_KEY:
        message = "One verified SSH host key answered on two endpoints this cycle (logged only)"
    else:
        message = "Executor reported under two miner hotkeys this cycle on a node-reported key (logged only)"
    logger.warning(
        _m(
            message,
            extra=get_extra_info(
                {
                    **(default_extra or {}),
                    "outcome": ACROSS_MINERS_OUTCOME,
                    "executor_uuid": duplicate.executor_uuid,
                    "miner_hotkey": duplicate.hotkey,
                    "other_hotkeys": list(duplicate.other_hotkeys),
                    "kept_by_hotkey": duplicate.kept_by,
                    "matched_on": duplicate.matched_on,
                    "enforced": duplicate.enforced,
                    "job_batch_id": result.job_batch_id,
                    "score": result.score,
                    "job_score": result.job_score,
                }
            ),
        )
    )


def keep_one_miner_per_executor(
    job_results: dict[str, list[JobResult]],
    default_extra: dict | None = None,
    rental_hotkeys: dict[str, str] | None = None,
    owner_hotkeys: dict[str, str] | None = None,
) -> list[AcrossMinersDuplicate]:
    """One machine earns under one miner hotkey per cycle.

    Scored copies from different hotkeys that the validator reached on the same SSH endpoint
    (address and ssh_port) are one machine: each request installs its own fresh key, so a
    passing login there means that machine admitted that hotkey. One hotkey keeps the score
    (`_keeper`; `rental_hotkeys` maps a rented executor UUID to the hotkey its rental names); the copies of the others are logged with every hotkey involved and score 0 with
    EXECUTOR_DUPLICATE_ACROSS_MINERS.

    `owner_hotkeys` maps an executor UUID to the hotkey the backend lists it under. While that
    hotkey's copy keeps its score, copies of the UUID under other hotkeys score 0 on any endpoint.
    Two copies on one endpoint are settled with the same preference. A UUID that is not listed, or
    whose listed copy did not score, changes nothing.

    Other matches on what the node itself reports (executor UUID, listed ip:port, GPU UUIDs) are
    logged only, never zeroed: any miner can report another node's values. So is one verified
    SSH host key on two endpoints, which also covers two copies under one hotkey. One hotkey's own
    repeats are left to MinerService, unscored copies have nothing to pay twice, and a result
    the validator did not log in for (a forced pass, `ssh_port` 0) proves no endpoint.
    """
    scored = [
        (hotkey, result)
        for hotkey in sorted(job_results)
        for result in job_results[hotkey]
        if result.is_successful
    ]

    by_endpoint: dict[str, list[tuple[str, JobResult]]] = defaultdict(list)
    for hotkey, result in scored:
        if result.executor_info.ssh_port > 0:
            by_endpoint[_ssh_endpoint(result)].append((hotkey, result))

    # The first round finds the listed copies that hold their score, also in keep_one_executor_per_gpu;
    # the second settles each endpoint knowing them, so its keeper does not lose the score further down.
    listed_scored: dict[str, str] = {}
    aliases: set[int] = set()
    for _ in range(2):
        keepers = {}
        for endpoint, copies in by_endpoint.items():
            listed_here = _listed_copies([c for c in copies if id(c[1]) not in aliases], owner_hotkeys or {})
            keepers[endpoint] = _keeper(copies, rental_hotkeys or {}, {**listed_here, **listed_scored})
        standing = [(hotkey, r) for hotkey, r in scored if keepers.get(_ssh_endpoint(r), hotkey) == hotkey]
        aliases = {id(result) for _, result, *_ in _gpu_aliases(standing)}
        listed_scored = _listed_copies([c for c in standing if id(c[1]) not in aliases], owner_hotkeys or {})

    duplicates: list[AcrossMinersDuplicate] = []
    zeroed: list[tuple[JobResult, str, bool, dict]] = []
    for endpoint, copies in by_endpoint.items():
        hotkeys = {hotkey for hotkey, _ in copies}
        if len(hotkeys) < 2:
            continue
        kept_by = keepers[endpoint]
        kept_uuids = {str(r.executor_info.uuid).lower() for h, r in copies if h == kept_by}
        for hotkey, result in copies:
            if hotkey == kept_by:
                continue
            duplicate = AcrossMinersDuplicate(
                executor_uuid=str(result.executor_info.uuid),
                hotkey=hotkey,
                other_hotkeys=tuple(sorted(hotkeys - {hotkey})),
                matched_on=MATCH_SSH_ENDPOINT,
                kept_by=kept_by,
                enforced=True,
            )
            duplicates.append(duplicate)
            _log(duplicate, result, default_extra)
            what = {
                "executor_uuid": duplicate.executor_uuid,
                "ssh_endpoint": endpoint,
                "miner_hotkey": hotkey,
                "kept_by_hotkey": kept_by,
            }
            shares_row = str(result.executor_info.uuid).lower() in kept_uuids
            zeroed.append((result, kept_by, shares_row or _listed_elsewhere(hotkey, result, listed_scored), what))

    reported_once: set[tuple[str, int]] = set()
    for hotkey, result in standing:
        if not _listed_elsewhere(hotkey, result, listed_scored):
            continue
        kept_by = listed_scored[_uuid_key(result)]
        duplicate = AcrossMinersDuplicate(
            executor_uuid=str(result.executor_info.uuid),
            hotkey=hotkey,
            other_hotkeys=(kept_by,),
            matched_on=MATCH_EXECUTOR_UUID,
            kept_by=kept_by,
            enforced=True,
        )
        duplicates.append(duplicate)
        _log(duplicate, result, default_extra)
        reported_once.add((hotkey, id(result)))
        what = {
            "executor_uuid": duplicate.executor_uuid,
            "ssh_endpoint": _ssh_endpoint(result),
            "miner_hotkey": hotkey,
            "kept_by_hotkey": kept_by,
        }
        zeroed.append((result, kept_by, True, what))

    by_reported: dict[tuple[str, str], list[tuple[str, JobResult]]] = defaultdict(list)
    for hotkey, result in scored:
        for key in _reported_keys(result):
            by_reported[key].append((hotkey, result))
    for (kind, _), copies in sorted(by_reported.items()):
        hotkeys = {hotkey for hotkey, _ in copies}
        if len(hotkeys) < 2 or len({_ssh_endpoint(result) for _, result in copies}) == 1:
            continue
        for hotkey, result in copies:
            if (hotkey, id(result)) in reported_once:
                continue
            reported_once.add((hotkey, id(result)))
            duplicate = AcrossMinersDuplicate(
                executor_uuid=str(result.executor_info.uuid),
                hotkey=hotkey,
                other_hotkeys=tuple(sorted(hotkeys - {hotkey})),
                matched_on=kind,
                kept_by=None,
                enforced=False,
            )
            duplicates.append(duplicate)
            _log(duplicate, result, default_extra)

    # The endpoint match above is one address and port. One sshd reached through a second port or a
    # relay address is the same machine on two endpoints, under one hotkey or two: the host key the
    # validator pinned and verified for the login is the same. Logged only: an image that ships its
    # host keys would give every node built from it one key.
    by_host_key: dict[str, list[tuple[str, JobResult]]] = defaultdict(list)
    for hotkey, result in scored:
        host_key = (result.executor_info.ssh_host_key or "").strip()
        if result.ssh_host_key_verified and host_key and result.executor_info.ssh_port > 0:
            by_host_key[host_key].append((hotkey, result))
    for _, copies in sorted(by_host_key.items()):
        if len({_ssh_endpoint(result) for _, result in copies}) < 2:
            continue
        hotkeys = {hotkey for hotkey, _ in copies}
        for hotkey, result in copies:
            duplicate = AcrossMinersDuplicate(
                executor_uuid=str(result.executor_info.uuid),
                hotkey=hotkey,
                other_hotkeys=tuple(sorted(hotkeys - {hotkey})),
                matched_on=MATCH_SSH_HOST_KEY,
                kept_by=None,
                enforced=False,
            )
            duplicates.append(duplicate)
            _log(duplicate, result, default_extra)

    for result, kept_by, shares_row, what in zeroed:
        result.score = 0
        result.job_score = 0
        result.failure_reason_code = Msg.ACROSS_MINERS.reason
        result.validation_event = render_message(
            Msg.ACROSS_MINERS, ctx=None, check_id=CYCLE_CHECK_ID, what=what
        )
        result.duplicate_kept_by = kept_by
        result.duplicate_shares_kept_row = shares_row
    return duplicates


def _gpu_aliases(scored: list[tuple[str, JobResult]]) -> list[tuple[str, JobResult, JobResult, str]]:
    """(hotkey, result, keeper, GPU UUID) for each result that loses to another executor of its hotkey."""
    aliases: list[tuple[str, JobResult, JobResult, str]] = []
    by_gpu: dict[tuple[str, str], list[JobResult]] = defaultdict(list)
    for hotkey, result in scored:
        for gpu_uuid in _gpu_uuids(result):
            by_gpu[hotkey, gpu_uuid].append(result)
    seen: set[int] = set()
    for (hotkey, gpu_uuid), copies in sorted(by_gpu.items(), key=lambda item: item[0]):
        if len({str(r.executor_info.uuid).lower() for r in copies}) < 2:
            continue
        keeper = min(copies, key=lambda r: (not r.is_rented, str(r.executor_info.uuid).lower()))
        for result in copies:
            if result is keeper or result.is_rented or id(result) in seen:
                continue
            seen.add(id(result))
            aliases.append((hotkey, result, keeper, gpu_uuid))
    return aliases


def keep_one_executor_per_gpu(
    job_results: dict[str, list[JobResult]],
    default_extra: dict | None = None,
) -> list[tuple[str, JobResult]]:
    """One miner's GPU earns under one of its executors per cycle.

    Scored executors of one hotkey that report a shared GPU UUID are one set of cards listed
    more than once. The rented copy keeps the score, else the lowest executor UUID; a rented copy
    is never zeroed. The others are logged and score 0. Returns the (hotkey, result) pairs that
    lost the score.
    """
    scored = [(hotkey, r) for hotkey, results in job_results.items() for r in results if r.is_successful]
    aliases = _gpu_aliases(scored)
    for hotkey, result, keeper, gpu_uuid in aliases:
        what = {
            "executor_uuid": str(result.executor_info.uuid),
            "kept_by_executor_uuid": str(keeper.executor_info.uuid),
            "gpu_uuid": gpu_uuid,
            "miner_hotkey": hotkey,
        }
        logger.warning(
            _m(
                "One miner reported the same GPU under two executors this cycle; one executor keeps the score",
                extra=get_extra_info(
                    {
                        **(default_extra or {}),
                        "outcome": GPU_ALIAS_OUTCOME,
                        **what,
                    }
                ),
            )
        )
        result.score = 0
        result.job_score = 0
        result.failure_reason_code = Msg.GPU_ALIAS.reason
        result.validation_event = render_message(
            Msg.GPU_ALIAS, ctx=None, check_id=GPU_ALIAS_CHECK_ID, what=what
        )
    return [(hotkey, result) for hotkey, result, *_ in aliases]
