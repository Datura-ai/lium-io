import asyncio
import contextlib
import functools
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Self, TypeVar

import aiohttp
import bittensor
import numpy as np
from bittensor.utils.weight_utils import process_weights_for_netuid
from datura.chain import (
    ChainConnection,
    ChainEndpoint,
    EndpointCursor,
    EndpointSource,
    is_chain_error,
)
from pydantic import BaseModel, Field, ValidationError

from clients.validator_portal_api import OptedInMiner, ValidatorPortalAPI
from core.config import settings
from incentive.burn_service import verified_burner_hotkey
from core.utils import _m, get_extra_info, get_logger
from services.redis_service import NORMALIZED_SCORE_CHANNEL, RedisService
from services.node_host import trusted_session

if TYPE_CHECKING:
    from bittensor_wallet import bittensor_wallet

logger = get_logger(__name__)
ChainReadResult = TypeVar("ChainReadResult")

SYNC_CYCLE = 12
SUBTENSOR_BACKOFF_INITIAL = 12
SUBTENSOR_BACKOFF_MAX = 300
PORTAL_MINERS_CACHE_KEY: str = "validator:portal:opted_in_miners:last_good"
PORTAL_MINERS_CACHE_ALERT_SECONDS: int = 60 * 60


class OptedInMinerSnapshot(BaseModel):
    cached_at: float = Field(ge=0)
    miners: list[OptedInMiner]


@dataclass(frozen=True)
class MissingScoredHotkeys:
    active_in_last_cycle: list[str]
    inactive_in_last_cycle: list[str]


class ProviderPortalDataUnavailable(RuntimeError):
    """No live or Redis-cached provider snapshot is available."""


def _close_subtensor_safely(subtensor) -> None:
    """Close a bittensor.subtensor and its substrate/WS independently.

    Why: the leaking-mid-rate-limit case can leave the WS in a half-broken
    state where one close path raises while a sibling still works; we want
    to drive the TCP FIN through whichever path still functions.
    """
    if subtensor is None:
        return
    try:
        subtensor.close()
    except Exception:
        pass
    substrate = getattr(subtensor, "substrate", None)
    if substrate is not None:
        try:
            substrate.close()
        except Exception:
            pass
        ws = getattr(substrate, "ws", None)
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def scored_registered_neurons(
    miners: Sequence[bittensor.NeuronInfo],
    registered: Sequence[bittensor.NeuronInfo],
    miner_scores: dict[str, float],
) -> list[bittensor.NeuronInfo]:
    """Registered neurons with a score that the served-miner list does not carry."""
    selected = {miner.hotkey for miner in miners}
    return [neuron for neuron in registered if neuron.hotkey in miner_scores and neuron.hotkey not in selected]


def fold_unregistered_into_burner(
    miner_scores: dict[str, float], present_hotkeys: set[str], burner_hotkey: str | None
) -> dict[str, float]:
    """A settled vector is a day old and may name a hotkey that deregistered since. Its share goes to the verified
    burner instead of to everyone else through normalization; with no verified burner it is dropped as before."""
    folded = {hotkey: score for hotkey, score in miner_scores.items() if hotkey in present_hotkeys}
    lost = sum(score for hotkey, score in miner_scores.items() if hotkey not in present_hotkeys)
    if lost > 0 and burner_hotkey is not None and burner_hotkey in present_hotkeys:
        folded[burner_hotkey] = folded.get(burner_hotkey, 0.0) + lost
    return folded


@contextlib.contextmanager
def _log_sync_block(name: str, *, extra: dict | None = None):
    """Time a synchronous call that runs inside the asyncio event loop. Emits a single
    log on exit with elapsed ms — doubles as a breadcrumb trail when async HTTP clients
    report timeouts that were actually caused by the loop being frozen here.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            _m(
                f"[sync-block] {name} ({elapsed_ms}ms)",
                extra=get_extra_info({
                    **(extra or {}),
                    "sync_block": name,
                    "elapsed_ms": elapsed_ms,
                }),
            )
        )


def _convert_weights_with_positive_floor(
    uids,
    weights,
) -> tuple[list[int], list[int], list[tuple[int, float]]]:
    """Max-upscale floats to u16 like bittensor's `convert_weights_and_uids_for_emit`,
    but bump u16=0 → u16=1 whenever the source float was strictly positive. SDK-zeroed
    entries (quantile/permit/max-limit exclusions) stay dropped.

    Returns (uids, weights, floored) where `floored` is a list of `(uid, original_weight)`
    tuples for entries whose float weight was positive but rounded to 0 and were lifted to 1.
    """
    uids_l = uids.tolist() if hasattr(uids, "tolist") else list(uids)
    weights_l = weights.tolist() if hasattr(weights, "tolist") else list(weights)
    if not weights_l:
        return [], [], []
    max_w = float(max(weights_l))
    if max_w <= 0:
        return [], [], []
    out_uids: list[int] = []
    out_vals: list[int] = []
    floored: list[tuple[int, float]] = []
    for u, w in zip(uids_l, weights_l):
        wf = float(w)
        if wf <= 0:
            continue
        v = round(wf / max_w * 65535)
        if v == 0:
            v = 1
            floored.append((int(u), wf))
        out_uids.append(int(u))
        out_vals.append(int(v))
    return out_uids, out_vals, floored


def _select_floor_candidates(
    uint_uids,
    miners,
    active_hotkeys: set[str],
    burn_uids: set[int],
) -> list[tuple[int, str]]:
    """Pick the hotkeys that had a live executor last cycle but are missing from the
    u16 vector. Burn uids are never candidates — they fund the floor, they don't take it.

    Returns a list of `(uid, hotkey)` tuples sorted by uid so the transfer is deterministic.
    """
    present = {int(u) for u in uint_uids}
    return sorted(
        (int(miner.uid), miner.hotkey)
        for miner in miners
        if miner.hotkey in active_hotkeys
        and int(miner.uid) not in present
        and int(miner.uid) not in burn_uids
    )


def _largest_burn_index(uids: list[int], weights: list[int], burn_uids: set[int]) -> int | None:
    """Index of the burn entry currently carrying the most u16 mass, or None when the vector has no burner."""
    burn_indexes = [ind for ind, uid in enumerate(uids) if uid in burn_uids]
    if not burn_indexes:
        return None
    return max(burn_indexes, key=lambda ind: weights[ind])


def _apply_eligibility_floor(
    uint_uids,
    uint_weights,
    miners,
    active_hotkeys: set[str],
    burn_uids: set[int],
) -> tuple[list[int], list[int], list[str]]:
    """Give one u16 unit to every live hotkey the vector dropped, taken from the largest
    burn entry so no earning miner is diluted. Builds new lists, never mutates the inputs.

    Returns (uids, weights, floored_hotkeys).
    """
    out_uids = [int(u) for u in uint_uids]
    out_weights = [int(w) for w in uint_weights]
    floored_hotkeys: list[str] = []
    for uid, hotkey in _select_floor_candidates(out_uids, miners, active_hotkeys, burn_uids):
        donor = _largest_burn_index(out_uids, out_weights, burn_uids)
        if donor is None or out_weights[donor] <= 1:
            break
        out_weights[donor] -= 1
        out_uids.append(uid)
        out_weights.append(1)
        floored_hotkeys.append(hotkey)
    return out_uids, out_weights, floored_hotkeys


def _classify_missing_scored_hotkeys(
    miner_scores: dict[str, float],
    selected_miner_hotkeys: set[str],
    registered_hotkeys: set[str],
    active_hotkeys: set[str],
) -> MissingScoredHotkeys:
    missing_hotkeys = sorted(
        hotkey
        for hotkey, score in miner_scores.items()
        if score > 0
        and hotkey in registered_hotkeys
        and hotkey not in selected_miner_hotkeys
    )
    active_missing_hotkeys = [
        hotkey for hotkey in missing_hotkeys if hotkey in active_hotkeys
    ]
    inactive_missing_hotkeys = [
        hotkey for hotkey in missing_hotkeys if hotkey not in active_hotkeys
    ]
    return MissingScoredHotkeys(
        active_in_last_cycle=active_missing_hotkeys,
        inactive_in_last_cycle=inactive_missing_hotkeys,
    )


class SubtensorClient:
    # Static class variables (shared across all instances)
    _instance = None
    _initialized = False
    _subtensor = None
    _warm_up_task = None
    # only the connector reads the chain in a thread: the main validator also calls the same
    # websocket from the loop, and the sync substrate client cannot serve two threads at once
    _chain_reads_in_thread = False

    wallet: "bittensor_wallet"
    miners: list[bittensor.NeuronInfo] = []
    uid_to_evm_address: dict[int, str] = {}
    hotkey_to_evm_address: dict[str, str] = {}
    hotkeys_routed_via_central_miner: frozenset[str] = frozenset()

    @classmethod
    def get_instance(cls) -> Self:
        """Get the singleton instance of SubtensorClient."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        # Prevent multiple initializations
        if SubtensorClient._initialized:
            return

        # Instance variables (belong to this specific instance)
        self.wallet = settings.get_bittensor_wallet()
        self.netuid = settings.BITTENSOR_NETUID
        self.config = settings.get_bittensor_config()
        self.redis_service = RedisService()
        self._has_alerted_for_stale_portal_snapshot = False
        self._chain_read_lock = asyncio.Lock()
        self._miners_fetch_lock = asyncio.Lock()

        # Calculate version key
        major, minor, patch = map(int, settings.VERSION.split('.'))
        self.version_key = major * 10000 + minor * 100 + patch

        self.default_extra = {
            "version_key": self.version_key,
        }

        # Set debug miner if configured
        self.debug_miner = None
        if settings.debug.USE_LOCAL_MINER:
            self.debug_miner = settings.get_debug_miner()

        self._endpoint_cursor = EndpointCursor(
            settings.get_chain_endpoints(),
            retry_after_seconds=settings.BITTENSOR_CHAIN_ENDPOINT_RETRY_AFTER_SECONDS,
        )
        self.initialize_subtensor()

        SubtensorClient._initialized = True

        logger.info(
            _m(
                "SubtensorClient initialized",
                extra=get_extra_info(self.default_extra),
            ),
        )

    # Property for static variable
    @property
    def subtensor(self):
        return SubtensorClient._subtensor

    def _log_endpoint_switched(
        self, previous: ChainEndpoint, current: ChainEndpoint, reason: str, error: Exception
    ) -> None:
        logger.warning(
            _m(
                f"Subtensor endpoint switched from={previous.value} to={current.value}",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "from": previous.value,
                        "to": current.value,
                        "from_source": previous.source,
                        "to_source": current.source,
                        "reason": reason,
                        "error": repr(error),  # a timeout has an empty str()
                    }
                ),
            ),
        )

    def _connect_subtensor(self) -> ChainConnection[bittensor.Subtensor]:
        """Dial the current entry of the ordered endpoint list; when it refuses, move to the next
        one (`Subtensor endpoint switched from=… to=…`) until one answers, so a proxy outage never
        leaves the validator without a chain client (metagraph sync and set_weights would stop).
        Raises the last error when every entry failed. Returns the client and which setting chose
        the endpoint."""
        cursor = self._endpoint_cursor
        last_error: Exception | None = None
        for _attempt in range(len(cursor.candidates)):
            endpoint = cursor.current
            try:
                subtensor = bittensor.Subtensor(network=endpoint.value, config=self.config)
            except Exception as e:
                last_error = e
                if len(cursor.candidates) == 1:
                    raise
                previous, current = cursor.advance()
                self._log_endpoint_switched(previous, current, "connect failed", e)
                continue
            return ChainConnection(subtensor, cursor.current_source_label())
        assert last_error is not None
        raise last_error

    def _switch_endpoint_after_read_failure(self, error: Exception) -> None:
        """A chain read on the connected endpoint failed: drop the client and move the cursor
        to the next entry, so the redial that follows skips the failing one. A Redis or portal
        error leaves the cursor on the healthy endpoint."""
        if not is_chain_error(error):
            return
        if SubtensorClient._subtensor is None or len(self._endpoint_cursor.candidates) == 1:
            return
        self._drop_subtensor()
        previous, current = self._endpoint_cursor.advance()
        self._log_endpoint_switched(previous, current, "read failed", error)

    def _return_to_first_endpoint(self) -> None:
        """A sync cycle starts on the first entry that is not resting: after a cycle ran on a
        fallback node, once the failed endpoint's retry window is over, the client is dropped and
        the next dial tries it again (the proxy may be back). Inside the window the fallback client
        stays, so a dead proxy is not redialled every cycle."""
        if not self._endpoint_cursor.move_to_first_ready_endpoint():
            return
        self._drop_subtensor()

    def _drop_subtensor(self) -> None:
        """Close the client before it is forgotten: its websocket is still open."""
        subtensor = SubtensorClient._subtensor
        SubtensorClient._subtensor = None
        if subtensor is None:
            return
        try:
            subtensor.close()
        except Exception as e:
            logger.warning(
                _m(
                    "Failed to close subtensor cleanly",
                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                ),
            )

    def _log_subtensor_connected(
        self, subtensor: bittensor.Subtensor, endpoint_source: EndpointSource
    ) -> None:
        logger.info(
            _m(
                "Subtensor connected",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "chain_endpoint": subtensor.chain_endpoint,
                        "network": subtensor.network,
                        "endpoint_source": endpoint_source,
                    }
                ),
            ),
        )

    def initialize_subtensor(self):
        new_subtensor = None
        try:
            logger.info(
                _m(
                    "Initializing subtensor",
                    extra=get_extra_info(self.default_extra),
                ),
            )
            new_subtensor, endpoint_source = self._connect_subtensor()
            self._log_subtensor_connected(new_subtensor, endpoint_source)

            # check registered
            self.check_registered(new_subtensor)

            old_subtensor = SubtensorClient._subtensor
            SubtensorClient._subtensor = new_subtensor
            # Hand-off complete; clear local ref so the finally block does not
            # close the now-installed instance.
            new_subtensor = None
            if old_subtensor is not None:
                _close_subtensor_safely(old_subtensor)
        except Exception as e:
            logger.error(
                _m(
                    "[Error] failed initializing subtensor",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "error": str(e),
                        }
                    ),
                ),
                exc_info=True,
            )
        finally:
            # If construction succeeded but install failed, close the orphan
            # before its WS becomes a zombie counted against our source-IP cap.
            if new_subtensor is not None:
                _close_subtensor_safely(new_subtensor)

    def set_subtensor(self):
        if (
            SubtensorClient._subtensor
            and SubtensorClient._subtensor.substrate
            and SubtensorClient._subtensor.substrate.ws
            and not SubtensorClient._subtensor.substrate.ws.close_code
        ):
            return

        with _log_sync_block("set_subtensor.initialize", extra=self.default_extra):
            self.initialize_subtensor()

    def check_registered(self, subtensor: bittensor.Subtensor):
        try:
            if not subtensor.is_hotkey_registered(
                netuid=self.netuid,
                hotkey_ss58=self.wallet.get_hotkey().ss58_address,
            ):
                logger.error(
                    _m(
                        f"[check_registered] Wallet: {self.wallet} is not registered on netuid {self.netuid}.",
                        extra=get_extra_info(self.default_extra),
                    ),
                )
                exit()
            logger.info(
                _m(
                    "[check_registered] Validator is registered",
                    extra=get_extra_info(self.default_extra),
                ),
            )
        except Exception as e:
            logger.error(
                _m(
                    "[check_registered] Checking validator registered failed",
                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                ),
            )

    def get_metagraph(self):
        with _log_sync_block("get_metagraph", extra=self.default_extra):
            return self.subtensor.metagraph(netuid=self.netuid)

    def get_node(self):
        # return SubstrateInterface(url=self.config.subtensor.chain_endpoint)
        return self.subtensor.substrate

    def get_current_block(self):
        with _log_sync_block("get_current_block"):
            node = self.get_node()
            return node.query("System", "Number", []).value

    def get_weights_rate_limit(self):
        with _log_sync_block("get_weights_rate_limit"):
            node = self.get_node()
            return node.query("SubtensorModule", "WeightsSetRateLimit", [self.netuid]).value

    def get_uid_for_hotkey(self, hotkey):
        metagraph = self.get_metagraph()
        return metagraph.hotkeys.index(hotkey)

    def get_evm_address_for_hotkey(self, hotkey):
        return self.hotkey_to_evm_address.get(hotkey, None)

    async def run_chain_read(
        self, chain_read: Callable[..., ChainReadResult], *args: object, timeout: float | None = None
    ) -> ChainReadResult:
        # every blocking chain call: off the event loop and one at a time, since the substrate websocket is not
        # thread-safe and a call on the loop stalls every other task (Redis pool waits included) until it returns
        if not self._chain_reads_in_thread:
            return chain_read(*args)
        # the timeout covers the wait behind an earlier read too, since that read can hang
        async with asyncio.timeout(timeout):
            await self._chain_read_lock.acquire()
            # cancelling the caller does not stop the thread: the lock is released when the thread
            # ends, so no second read shares the websocket with it
            read_in_thread = asyncio.ensure_future(asyncio.to_thread(chain_read, *args))
            read_in_thread.add_done_callback(lambda _: self._chain_read_lock.release())
            return await asyncio.shield(read_in_thread)

    def _pause_chain_reads_in_thread(self) -> contextlib.AbstractAsyncContextManager:
        # the loop-side redial closes or replaces the websocket a chain read thread may be using
        return self._chain_read_lock if self._chain_reads_in_thread else contextlib.nullcontext()

    def _read_uid_to_evm_address(self) -> dict[int, str]:
        with _log_sync_block("sync_evm_address_maps", extra=self.default_extra):
            node = self.get_node()
            associated_evms = node.query_map(module="SubtensorModule", storage_function="AssociatedEvmAddress", params=[self.netuid])
            # the query map pages lazily, so it is iterated here, inside the timed chain read;
            # async-substrate-interface 2.x yields decoded records: ("0x…", block_number)
            return {uid: evm_address[0] for uid, evm_address in associated_evms}

    async def sync_evm_address_maps(self) -> None:
        # the maps are read by the loop, so they are updated here, never from the thread
        self.uid_to_evm_address.update(await self.run_chain_read(self._read_uid_to_evm_address))

        for miner in self.miners:
            self.hotkey_to_evm_address[miner.hotkey] = self.uid_to_evm_address.get(miner.uid, None)

        logger.info(
            _m(
                "Synced ethereum addresses map",
                extra=get_extra_info({
                    **self.default_extra,
                    "uid_to_evm_address": len(self.uid_to_evm_address),
                }),
            ),
        )

    def get_my_uid(self):
        return self.get_uid_for_hotkey(self.wallet.hotkey.ss58_address)

    def get_tempo(self):
        return self.subtensor.tempo(self.netuid)

    async def _load_cached_opted_in_miners_snapshot(
        self,
    ) -> OptedInMinerSnapshot | None:
        try:
            cached_json = await self.redis_service.get(PORTAL_MINERS_CACHE_KEY)
        except Exception as exc:
            logger.warning(
                _m(
                    "[fetch_miners] failed to read provider snapshot cache",
                    extra=get_extra_info(
                        {**self.default_extra, "error": str(exc)}
                    ),
                )
            )
            return None

        if cached_json is None:
            return None

        try:
            return OptedInMinerSnapshot.model_validate_json(cached_json)
        except (ValidationError, TypeError) as exc:
            logger.error(
                _m(
                    "[fetch_miners] invalid provider snapshot cache",
                    extra=get_extra_info(
                        {**self.default_extra, "error": str(exc)}
                    ),
                )
            )
            return None

    async def _store_opted_in_miners_snapshot(
        self,
        miners: list[OptedInMiner],
    ) -> None:
        snapshot = OptedInMinerSnapshot(cached_at=time.time(), miners=miners)
        try:
            await self.redis_service.set(
                PORTAL_MINERS_CACHE_KEY,
                snapshot.model_dump_json(),
            )
        except Exception as exc:
            logger.warning(
                _m(
                    "[fetch_miners] failed to cache provider snapshot",
                    extra=get_extra_info(
                        {**self.default_extra, "error": str(exc)}
                    ),
                )
            )

    def _report_cached_opted_in_miners_usage(
        self,
        snapshot: OptedInMinerSnapshot,
    ) -> None:
        cache_age_seconds = int(max(0, time.time() - snapshot.cached_at))
        log_context = {
            **self.default_extra,
            "provider_count": len(snapshot.miners),
            "cache_age_seconds": cache_age_seconds,
            "snapshot_source": "redis_cache",
        }
        logger.warning(
            _m(
                "[fetch_miners] using cached provider snapshot",
                extra=get_extra_info(log_context),
            )
        )
        if (
            cache_age_seconds >= PORTAL_MINERS_CACHE_ALERT_SECONDS
            and not self._has_alerted_for_stale_portal_snapshot
        ):
            logger.critical(
                _m(
                    "[fetch_miners] provider snapshot cache exceeded alert threshold",
                    extra=get_extra_info(
                        {
                            **log_context,
                            "alert_threshold_seconds": PORTAL_MINERS_CACHE_ALERT_SECONDS,
                        }
                    ),
                )
            )
            self._has_alerted_for_stale_portal_snapshot = True

    async def _resolve_opted_in_miners(self) -> list[OptedInMiner]:
        live_miners = await ValidatorPortalAPI.get_opted_in_miners()
        if live_miners is not None:
            if not live_miners:
                previous_snapshot = await self._load_cached_opted_in_miners_snapshot()
                if previous_snapshot is not None and previous_snapshot.miners:
                    logger.warning(
                        _m(
                            "[fetch_miners] opted-in provider count dropped to zero",
                            extra=get_extra_info(
                                {
                                    **self.default_extra,
                                    "previous_provider_count": len(previous_snapshot.miners),
                                    "provider_count": 0,
                                }
                            ),
                        )
                    )
            await self._store_opted_in_miners_snapshot(live_miners)
            self._has_alerted_for_stale_portal_snapshot = False
            logger.info(
                _m(
                    "[fetch_miners] resolved opted-in providers",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "provider_count": len(live_miners),
                            "snapshot_source": "portal",
                        }
                    ),
                )
            )
            return live_miners

        cached_snapshot = await self._load_cached_opted_in_miners_snapshot()
        if cached_snapshot is None:
            raise ProviderPortalDataUnavailable(
                "provider portal unavailable and no cached snapshot exists"
            )
        self._report_cached_opted_in_miners_usage(cached_snapshot)
        return cached_snapshot.miners

    def _build_serving_miners_with_opted_in_routing(
        self,
        opted_in_miners: Sequence[OptedInMiner],
    ) -> list[bittensor.NeuronInfo]:
        metagraph = self.get_metagraph()
        opted_in_by_hotkey = {
            opted_in.miner_hotkey: opted_in for opted_in in opted_in_miners
        }
        self.hotkeys_routed_via_central_miner = frozenset(opted_in_by_hotkey)
        for neuron in metagraph.neurons:
            opted_in = opted_in_by_hotkey.get(neuron.hotkey)
            if opted_in is not None:
                neuron.axon_info.ip = opted_in.central_miner_ip
                neuron.axon_info.port = opted_in.central_miner_port

        burner_uids = {*settings.BURNERS, *settings.NEW_BURNERS}
        return [
            neuron
            for neuron in metagraph.neurons
            if neuron.axon_info.is_serving or neuron.uid in burner_uids
        ]

    async def fetch_miners(self, chain_read_timeout: float | None = None) -> None:
        if self.debug_miner:
            miners = [self.debug_miner]
        else:
            try:
                opted_in_miners = await self._resolve_opted_in_miners()
            except ProviderPortalDataUnavailable:
                if not self.miners:
                    raise
                logger.warning(
                    _m(
                        "[fetch_miners] using in-memory provider snapshot",
                        extra=get_extra_info(
                            {
                                **self.default_extra,
                                "provider_count": len(self.miners),
                            }
                        ),
                    )
                )
                return
            miners = await self.run_chain_read(
                self._build_serving_miners_with_opted_in_routing, opted_in_miners, timeout=chain_read_timeout
            )

        logger.info(
            _m(
                f"[fetch_miners] Found {len(miners)} miners",
                extra=get_extra_info(self.default_extra),
            ),
        )

        self.miners = miners

    async def get_miner(self, hotkey: str, chain_read_timeout: float | None = None) -> bittensor.NeuronInfo:
        miners = await self.get_miners(chain_read_timeout)

        neurons = [n for n in miners if n.hotkey == hotkey]
        if not neurons:
            raise ValueError(f"Miner with {hotkey=} not present in this subnetwork")
        return neurons[0]

    async def get_miners(self, chain_read_timeout: float | None = None) -> list[bittensor.NeuronInfo]:
        # chain_read_timeout bounds the chain read and the wait for another caller's first load, each on its own
        # (so a lookup takes at most twice it plus the portal); the portal and its cached-snapshot fallback keep their own
        if not self.miners:
            if not self._chain_reads_in_thread:
                await self.fetch_miners(chain_read_timeout)
                return self.miners
            # a caller arriving during the first load waits for it instead of reading the chain again; the wait is
            # bounded too, since the load it waits on may be an unbounded one (the connector's warm-up)
            async with asyncio.timeout(chain_read_timeout):
                await self._miners_fetch_lock.acquire()
            try:
                if not self.miners:
                    await self.fetch_miners(chain_read_timeout)
            finally:
                self._miners_fetch_lock.release()
        return self.miners
    
    async def send_weights_to_lium(self, payload: dict):
        """Send weights to lium. Without a chain block the backend refuses the report (422), so it is not sent."""
        if payload.get("current_block") is None:
            logger.warning(_m("[send_weights_to_lium] No current block; latest-set-weights not sent", extra=get_extra_info({})))
            return
        try:
            keypair = settings.get_bittensor_wallet().get_hotkey()
            validator_hotkey = keypair.ss58_address
            api_url = f"{settings.COMPUTE_REST_API_URL}/validator/{validator_hotkey}/latest-set-weights"
            blob_for_signing = json.dumps(payload, sort_keys=True)
            signature = f"0x{keypair.sign(blob_for_signing).hex()}"
            logger.info(
                _m(
                    "[send_weights_to_lium] Sending weights to lium",
                    extra=get_extra_info({"api_url": api_url}),
                ),
            )
            async with trusted_session(timeout=aiohttp.ClientTimeout(total=5)) as session:
                url = f"{api_url}"
                async with session.post(url, json=payload, headers={"Authorization": f"{signature}"}) as response:
                    if response.status >= 400:
                        logger.error(
                            _m(
                                "[send_weights_to_lium] latest-set-weights refused",
                                extra=get_extra_info({"status": response.status, "body": (await response.text())[:500]}),
                            ),
                        )
        except Exception as e:
            logger.error(_m("[send_weights_to_lium] Failed to post latest-set-weights", extra=get_extra_info({"error": str(e)})))

    def _log_scored_hotkeys_missing_from_selected_miners(
        self,
        miner_scores: dict[str, float],
        selected_miners: Sequence[bittensor.NeuronInfo],
        registered_miners: Sequence[bittensor.NeuronInfo],
        active_hotkeys: set[str],
    ) -> None:
        missing_hotkeys = _classify_missing_scored_hotkeys(
            miner_scores=miner_scores,
            selected_miner_hotkeys={miner.hotkey for miner in selected_miners},
            registered_hotkeys={miner.hotkey for miner in registered_miners},
            active_hotkeys=active_hotkeys,
        )
        if not (
            missing_hotkeys.active_in_last_cycle
            or missing_hotkeys.inactive_in_last_cycle
        ):
            return

        log_diagnostic = (
            logger.critical
            if missing_hotkeys.active_in_last_cycle
            else logger.warning
        )
        log_diagnostic(
            _m(
                "[set_weights] scored miners missing from selected miner set",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "active_missing_hotkeys": missing_hotkeys.active_in_last_cycle,
                        "inactive_missing_hotkeys": missing_hotkeys.inactive_in_last_cycle,
                    }
                ),
            ),
        )

    async def set_weights(
        self,
        miner_scores: dict[str, float],
        active_hotkeys: set[str] | None = None,
        wait_for_inclusion: bool = False,
        include_registered_scored: bool = False,
    ) -> tuple[bool, int | None]:
        """Set weights using accumulated scores with burning already applied. Returns whether the chain accepted
        them and, when it did, the block the chain recorded them in (LastUpdate; None when that read failed).

        The miner_scores dict already includes burning logic from calculate_final_weights
        called per cycle. This method just normalizes and sends to chain.

        `active_hotkeys` are the hotkeys with at least one live executor in the last
        completed cycle — they get the u16 floor when the vector would drop them.
        """
        miners = await self.get_miners()
        logger.info(
            _m(
                "[set_weights] accumulated scores",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        **miner_scores,
                    }
                ),
            ),
        )

        if not miner_scores:
            logger.info(
                _m(
                    "[set_weights] No miner scores available, skipping set_weights.",
                    extra=get_extra_info(self.default_extra),
                ),
            )
            return False, None

        metagraph = await self.run_chain_read(self.get_metagraph)
        if include_registered_scored:
            # DAH-4001: a settled vector is a day old. A provider that removed its last node since then is no longer
            # in the served-miner list, but its hotkey is still registered and the pay the backend approved is its.
            miners = list(miners) + scored_registered_neurons(miners, metagraph.neurons, miner_scores)
            miner_scores = fold_unregistered_into_burner(
                miner_scores, {miner.hotkey for miner in miners}, verified_burner_hotkey(metagraph.neurons)
            )
        self._log_scored_hotkeys_missing_from_selected_miners(
            miner_scores=miner_scores,
            selected_miners=miners,
            registered_miners=metagraph.neurons,
            active_hotkeys=active_hotkeys or set(),
        )

        # Build uids and weights arrays
        uids = np.zeros(len(miners), dtype=np.int64)
        weights = np.zeros(len(miners), dtype=np.float32)
        miner_hotkeys = []

        for ind, miner in enumerate(miners):
            uids[ind] = miner.uid
            weights[ind] = miner_scores.get(miner.hotkey, 0.0)
            miner_hotkeys.append(miner.hotkey)

        logger.debug(
            _m(
                f"[set_weights] uids: {uids} weights: {weights}",
                extra=get_extra_info(self.default_extra),
            ),
        )

        # Publish normalized scores
        normalized_scores = [
            {"uid": int(uid), "weight": float(weight), "miner_hotkey": miner_hotkey}
            for uid, weight, miner_hotkey in zip(uids, weights, miner_hotkeys)
        ]
        message = {"normalized_scores": normalized_scores}
        await self.redis_service.publish(NORMALIZED_SCORE_CHANNEL, message)

        # Process weights for blockchain
        # reads the subnet's weight limits from the chain
        processed_uids, processed_weights = await self.run_chain_read(
            functools.partial(
                process_weights_for_netuid,
                uids=uids,
                weights=weights,
                netuid=self.netuid,
                subtensor=self.subtensor,
                metagraph=metagraph,
            )
        )

        logger.info(
            _m(
                f"[set_weights] processed_uids: {processed_uids} processed_weights: {processed_weights}",
                extra=get_extra_info(self.default_extra),
            ),
        )

        uint_uids, uint_weights, floored = _convert_weights_with_positive_floor(
            processed_uids, processed_weights
        )

        # DAH-2622: a hotkey that had a live executor last cycle keeps u16=1 even when it
        # scored nothing, so the chain never deregisters it for a zero emission.
        uint_uids, uint_weights, floor_hotkeys = _apply_eligibility_floor(
            uint_uids,
            uint_weights,
            miners,
            active_hotkeys or set(),
            # only the uids that actually receive burn, mirroring BurnService.is_burner —
            # a retired burner slot is an ordinary miner uid and must be able to take the floor
            set(settings.NEW_BURNERS),
        )

        logger.info(
            _m(
                "[set_weights] eligibility floor applied",
                extra=get_extra_info({
                    **self.default_extra,
                    "floor_hotkeys": floor_hotkeys,
                    "floor_count": len(floor_hotkeys),
                }),
            ),
        )

        # Resolve floored uids back to hotkeys so the log row is human-debuggable.
        uid_to_hotkey = dict(zip([int(u) for u in uids], miner_hotkeys))
        floored_entries = [
            {"uid": uid, "hotkey": uid_to_hotkey.get(uid), "original_score": original_score}
            for uid, original_score in floored
        ]

        logger.info(
            _m(
                f"[set_weights] uint_uids: {uint_uids} uint_weights: {uint_weights}",
                extra=get_extra_info({
                    **self.default_extra,
                    "version_key": self.version_key,
                    "floored_from_zero_count": len(floored),
                    "floored_from_zero": floored_entries,
                }),
            ),
        )

        try:
            current_block = await self.run_chain_read(self.get_current_block)
        except Exception:
            current_block = None

        # Send weights to lium
        payload = {
            "netuid": int(self.netuid),
            "uids": [int(u) for u in list(uint_uids)],
            "weights": [int(w) for w in list(uint_weights)],
            "version_key": int(self.version_key),
            "wait_for_finalization": False,
            "wait_for_inclusion": wait_for_inclusion,
            "current_block": current_block,
            "updated_at": datetime.utcnow().isoformat() + "Z",
        }
        await self.send_weights_to_lium(payload)

        def submit() -> tuple[bool, str, int | None]:
            result, msg = self.subtensor.set_weights(
                wallet=self.wallet,
                netuid=self.netuid,
                uids=uint_uids,
                weights=uint_weights,
                version_key=self.version_key,
                wait_for_finalization=False,
                wait_for_inclusion=wait_for_inclusion,
            )
            if result is not True:
                return result, msg, None
            # the chain's own record of the block the weights landed in: the head has moved on by any later read, and
            # a block a tempo late puts the epoch on the previous submission (reviews 6305462817, 6306442047)
            try:
                return result, msg, self.get_my_last_update_block()
            except Exception:
                return result, msg, None

        result, msg, block = await self.run_chain_read(submit)
        if result is True:
            logger.info(
                _m(
                    "[set_weights] set weights successfully",
                    extra=get_extra_info(self.default_extra),
                ),
            )
        else:
            logger.error(
                _m(
                    "[set_weights] set weights failed",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "msg": msg,
                        }
                    ),
                ),
            )
        return result is True, block

    def get_my_last_update_block(self) -> int:
        """The block this validator's latest accepted weights were included in (LastUpdate of its uid)."""
        node = self.get_node()
        uid = node.query("SubtensorModule", "Uids", [self.netuid, self.wallet.hotkey.ss58_address]).value
        return int(node.query("SubtensorModule", "LastUpdate", [self.netuid]).value[uid])

    def get_last_update(self, block):
        try:
            node = self.get_node()
            last_update_blocks = (
                block
                - node.query("SubtensorModule", "LastUpdate", [self.netuid]).value[
                    self.get_my_uid()
                ]
            )
        except Exception as e:
            logger.error(
                _m(
                    "[get_last_update] Error getting last update",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "error": str(e),
                        }
                    ),
                ),
            )
            # means that the validator is not registered yet. The validator should break if this is the case anyways
            last_update_blocks = 1000

        logger.info(
            _m(
                f"[get_last_update] last set weights successfully {last_update_blocks} blocks ago",
                extra=get_extra_info(self.default_extra),
            ),
        )
        return last_update_blocks

    def _read_weights_timing(self) -> tuple[int, int, int, int]:
        current_block = self.get_current_block()
        return current_block, self.get_last_update(current_block), self.get_tempo(), self.get_weights_rate_limit()

    async def should_set_weights(self) -> bool:
        """Check if current block is for setting weights."""
        try:
            current_block, last_update, tempo, weights_rate_limit = await self.run_chain_read(self._read_weights_timing)

            blocks_till_epoch = tempo - (current_block + self.netuid + 1) % (tempo + 1)

            should_set_weights = last_update >= tempo

            logger.info(
                _m(
                    "[should_set_weights] Checking should set weights",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "weights_rate_limit": weights_rate_limit,
                            "tempo": tempo,
                            "current_block": current_block,
                            "last_update": last_update,
                            "blocks_till_epoch": blocks_till_epoch,
                            "should_set_weights": should_set_weights,
                        }
                    ),
                ),
            )
            return should_set_weights
        except Exception as e:
            logger.error(
                _m(
                    "[should_set_weights] Checking set weights failed",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "error": str(e),
                        }
                    ),
                ),
            )
            return False

    def _read_time_from_block(self, block: int) -> str:
        node = self.get_node()
        block_hash = node.get_block_hash(block)
        return datetime.fromtimestamp(
            node.query("Timestamp", "Now", block_hash=block_hash).value / 1000
        ).strftime("%Y-%m-%d %H:%M:%S")

    async def get_time_from_block(self, block: int):
        max_retries = 3
        retries = 0
        while retries < max_retries:
            try:
                return await self.run_chain_read(self._read_time_from_block, block)
            except Exception as e:
                logger.error(
                    _m(
                        "[get_time_from_block] Error getting time from block",
                        extra=get_extra_info(
                            {
                                **self.default_extra,
                                "retries": retries,
                                "error": str(e),
                            }
                        ),
                    ),
                )
                retries += 1
        return "Unknown"

    async def _warm_up_subtensor(self):
        count = 0
        backoff = SUBTENSOR_BACKOFF_INITIAL
        while True:
            try:
                async with self._pause_chain_reads_in_thread():
                    self._return_to_first_endpoint()
                    self.set_subtensor()

                if SubtensorClient._subtensor is None:
                    raise RuntimeError("subtensor is not initialized")

                if count == 0:
                    # the connector's rents join this first load; the main validator fetches as on main
                    if self._chain_reads_in_thread:
                        await self.get_miners()
                    else:
                        await self.fetch_miners()
                    await self.sync_evm_address_maps()

                count += 1
                if count > 10:
                    await self.fetch_miners()
                    await self.sync_evm_address_maps()
                    count = 1

                backoff = SUBTENSOR_BACKOFF_INITIAL
                await asyncio.sleep(SYNC_CYCLE)
            except ProviderPortalDataUnavailable as exc:
                logger.error(
                    _m(
                        "[_warm_up_subtensor] Provider portal snapshot unavailable",
                        extra=get_extra_info(
                            {**self.default_extra, "error": str(exc), "backoff": backoff}
                        ),
                    ),
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, SUBTENSOR_BACKOFF_MAX)
            except Exception as e:
                async with self._pause_chain_reads_in_thread():
                    self._switch_endpoint_after_read_failure(e)
                logger.error(
                    _m(
                        "[_warm_up_subtensor] Failed to connect into subtensor",
                        extra=get_extra_info({
                            **self.default_extra,
                            "error": str(e),
                            "backoff": backoff,
                        }),
                    ),
                    exc_info=True,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, SUBTENSOR_BACKOFF_MAX)

    @classmethod
    async def initialize(cls, chain_reads_in_thread: bool = False) -> Self:
        """Initialize the singleton instance asynchronously."""
        instance = cls.get_instance()
        instance._chain_reads_in_thread = chain_reads_in_thread

        # Start warm-up task only once (static)
        if cls._warm_up_task is None or cls._warm_up_task.done():
            cls._warm_up_task = asyncio.create_task(instance._warm_up_subtensor())

        return instance

    @classmethod
    async def shutdown(cls):
        """Shutdown the singleton instance and cancel the warm-up task."""
        if cls._warm_up_task and not cls._warm_up_task.done():
            cls._warm_up_task.cancel()
            try:
                await cls._warm_up_task
            except asyncio.CancelledError:
                pass
        if cls._instance is not None and cls._instance._chain_reads_in_thread:
            # a read cancelled with the warm-up still runs in its thread; the next instance would
            # share its websocket if the new instance's own dial failed
            async with cls._instance._chain_read_lock:
                pass
        cls._warm_up_task = None
        cls._instance = None
        cls._initialized = False

    @classmethod
    def get_subtensor(cls) -> bittensor.Subtensor:
        """Get the subtensor instance directly."""
        if cls._subtensor is None:
            instance = cls.get_instance()
            instance.set_subtensor()
        return cls._subtensor

    def get_miner_alpha_per_block(self) -> float:
        # Read both inputs at one block so a split change cannot mix chain states.
        node = self.get_node()
        block_hash = node.get_chain_head()
        if not block_hash:
            raise ValueError("Missing chain head for miner allocation")
        # query_multi raises on a node error. query decodes the storage default instead: miner 0.41.
        storage_keys = [
            node.create_storage_key("SubtensorModule", storage_name, [self.netuid], block_hash=block_hash)
            for storage_name in ("SubnetEmissionWeights", "SubnetAlphaOutEmission")
        ]
        values = {key.storage_function: value for key, value in node.query_multi(storage_keys, block_hash=block_hash)}
        weights, issuance_rao = values.get("SubnetEmissionWeights"), values.get("SubnetAlphaOutEmission")

        u64_max = (1 << 64) - 1
        if not isinstance(weights, list) or len(weights) != 5 or any(
            not isinstance(weight, int) or isinstance(weight, bool) or not 0 <= weight <= u64_max for weight in weights
        ):
            raise ValueError("Expected five unsigned 64-bit subnet emission weights")
        # Burn, recycle, owner, validator, miner. Gamma can receive a separate share.
        miner_weight = weights[4]
        if not miner_weight or not isinstance(issuance_rao, int) or isinstance(issuance_rao, bool) or issuance_rao <= 0:
            raise ValueError("Miner weight and alpha issuance must be positive")
        return (miner_weight / u64_max) * (issuance_rao / 1_000_000_000)

    def get_alpha_rate(self) -> float:
        # `subtensor.get_subnet_price()` reads the `Swap.AlphaSqrtPrice` storage item,
        # which the finney runtime removed when the `Swap` pallet was migrated to a new
        # AMM — querying it now raises `Storage function "Swap.AlphaSqrtPrice" not found`.
        # `subtensor.subnet()` is resilient: it attempts `get_subnet_price()` and, on that
        # failure, falls back to the `tao_in / alpha_in` reserve ratio, yielding the same
        # alpha price in TAO. This keeps the query working without a bittensor SDK upgrade.
        subnet = self.subtensor.subnet(netuid=self.netuid)
        if subnet is None or subnet.price is None:
            raise RuntimeError(f"No subnet price available for netuid {self.netuid}")
        return subnet.price.tao
