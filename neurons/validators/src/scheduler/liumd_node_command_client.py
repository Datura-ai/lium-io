import asyncio
import dataclasses
import json
import logging
import secrets
import time
from collections import defaultdict
from typing import Any

import bittensor
from pydantic import TypeAdapter

from clients.subtensor_client import SubtensorClient
from core.config import settings
from scheduler.commands.base import NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.liumd_exec_client import (
    REFUSAL_ERRORS_BY_EXIT,
    FinishedExchange,
    exchange_signed_document,
    liumd_command,
)
from services.validation_observations import queue_observation, scheduler_pass_id
from services.local_verify_client import EXECUTOR_DEADLINE_MARGIN_SECONDS, INTENT_TTL_SECONDS, LocalVerifyUnavailable, sign_intent
from services.miner_service import MinerService, NodeHeldByLane, NodeSshConnection

logger = logging.getLogger(__name__)

REQUEST_SCHEMA = "lium.commands/1"
ANSWER_SCHEMA = "lium.commands_result/1"
LIUMD_SUBCOMMAND = "commands"
ERROR_TEXT_MAX_CHARS = 300
# the `LocalVerifyUnavailable` reason of an exchange that failed on the connection, not in the node's answer
TRANSPORT_FAILURE_REASON = "transport"
# a kept connection no call used for this long is closed, so a node that left the list does not keep its session
KEPT_CONNECTION_MAX_IDLE_SECONDS = 300
# a kept connection older than this is replaced, so the miner is asked again where the node is
KEPT_CONNECTION_MAX_AGE_SECONDS = 600


@dataclasses.dataclass(frozen=True)
class CommandOutcome:
    # one entry of the node's answer, in request order
    reading: dict[str, Any] | None
    error: str | None
    elapsed_ms: int | None


@dataclasses.dataclass(frozen=True)
class NodeTiming:
    # the node's own stages; a stage the node did not report is None
    admission_ms: int | None
    commands_ms: int | None
    total_ms: int | None


@dataclasses.dataclass(frozen=True)
class CommandsAnswer:
    build_sha: str
    outcomes: list[CommandOutcome]
    node_timing: NodeTiming


@dataclasses.dataclass
class KeptConnection:
    node_ssh: NodeSshConnection
    miner_hotkey: str
    listed_endpoint: tuple[str, int | None]
    opened_at: float    # time.monotonic()
    last_used_at: float    # time.monotonic()


@dataclasses.dataclass
class CommandsTiming:
    # filled as the call goes; a stage that did not happen stays None
    sent_commands: tuple[str, ...] = ()
    key_exchange_ms: int | None = None
    ssh_connect_ms: int | None = None
    is_connection_reused: bool | None = None
    exchange_ms: int | None = None
    answer: CommandsAnswer | None = None
    failure_reason: str | None = None


def get_command_input(command: NodeCommand) -> dict[str, Any]:
    # the command's fields as the request carries them; canonical JSON signs integers only
    command_input = dataclasses.asdict(command)
    raise_on_float(command_input, command.name)
    return command_input


def raise_on_float(value: Any, command_name: str) -> None:
    if isinstance(value, float):
        raise TypeError(f"{command_name}: a float cannot be signed, use an int")
    if isinstance(value, dict):
        for nested_value in value.values():
            raise_on_float(nested_value, command_name)
    if isinstance(value, list | tuple):
        for nested_value in value:
            raise_on_float(nested_value, command_name)


def build_commands_request(
    *, executor_id: str, miner_hotkey: str, commands: list[NodeCommand], one_at_a_time: bool, now: float
) -> dict[str, Any]:
    # the envelope `build_intent` gives the `run` intent, with the command list in place of its steps
    return {
        "schema": REQUEST_SCHEMA,
        "nonce": secrets.token_hex(16),
        "issued_at": int(now),
        "expires_at": int(now) + INTENT_TTL_SECONDS,
        "executor_uuid": executor_id,
        "miner_hotkey": miner_hotkey,
        "commands": [{"name": command.name, "input": get_command_input(command)} for command in commands],
        "one_at_a_time": one_at_a_time,
    }


def parse_commands_answer(finished: FinishedExchange, command_count: int) -> CommandsAnswer:
    # raises LocalVerifyUnavailable for anything but a well-formed answer to a request of `command_count` commands
    if finished.oversized or finished.stderr_flood:
        raise LocalVerifyUnavailable("malformed", "answer or stderr over the cap")
    if finished.exit_status in REFUSAL_ERRORS_BY_EXIT:
        raise LocalVerifyUnavailable("refused", f"exit {finished.exit_status}: {get_text(finished.stdout)}")
    if finished.exit_status != 0:
        raise LocalVerifyUnavailable("unexpected_exit", f"exit {finished.exit_status}: {get_text(finished.stderr_tail)}")
    try:
        answer = json.loads(finished.stdout)
    except ValueError:
        raise LocalVerifyUnavailable("malformed", "answer is not JSON")
    if not isinstance(answer, dict) or answer.get("schema") != ANSWER_SCHEMA:
        raise LocalVerifyUnavailable("schema_mismatch", get_text(finished.stdout))
    entries = answer.get("readings")
    if not isinstance(entries, list) or len(entries) != command_count or not all(isinstance(e, dict) for e in entries):
        raise LocalVerifyUnavailable("malformed", "readings do not match the request")
    return CommandsAnswer(
        build_sha=str(answer.get("build_sha")),
        outcomes=[
            CommandOutcome(reading=entry.get("reading"), error=entry.get("error"), elapsed_ms=entry.get("elapsed_ms"))
            for entry in entries
        ],
        node_timing=parse_node_timing(answer.get("timing_ms")),
    )


def parse_node_timing(timing_ms: Any) -> NodeTiming:
    timing_ms_by_stage = timing_ms if isinstance(timing_ms, dict) else {}
    return NodeTiming(
        admission_ms=get_stage_ms(timing_ms_by_stage, "admission"),
        commands_ms=get_stage_ms(timing_ms_by_stage, "commands"),
        total_ms=get_stage_ms(timing_ms_by_stage, "total"),
    )


def get_stage_ms(timing_ms_by_stage: dict[str, Any], stage: str) -> int | None:
    stage_ms = timing_ms_by_stage.get(stage)
    return stage_ms if isinstance(stage_ms, int) else None


def get_text(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")[:ERROR_TEXT_MAX_CHARS]


class LiumdNodeCommandClient:
    """The scheduler's `NodeCommandClient`: one signed `liumd commands` request per call, each a new exec channel
    on the node's one kept SSH connection."""

    def __init__(
        self, *, miner_service: MinerService, subtensor_client: SubtensorClient, keypair: bittensor.Keypair
    ) -> None:
        self.miner_service = miner_service
        self.subtensor_client = subtensor_client
        self.keypair = keypair
        # two calls for one node must not overlap: the first call to finish releases the node's lane claim,
        # and only one call at a time opens or drops the node's connection
        self.lock_by_executor_id: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.kept_connection_by_executor_id: dict[str, KeptConnection] = {}

    async def do_many(
        self, node: Node, commands: list[NodeCommand], *, one_at_a_time: bool
    ) -> dict[NodeCommand, Any]:
        # every command of the list in one request; a command without a reading is logged and left out
        self.close_idle_connections(time.monotonic())
        async with self.lock_by_executor_id[node.executor_id]:
            timing = CommandsTiming()
            started_at = time.time()
            holding_lane = None
            try:
                return await self.run_commands_on_node(node, commands, one_at_a_time, timing)
            except NodeHeldByLane as exc:
                holding_lane = exc.lane
                logger.info("liumd commands skipped: node=%s is driven by another lane", node.executor_id)
                return {}
            except (Exception, asyncio.CancelledError) as exc:
                timing.failure_reason = type(exc).__name__
                raise
            finally:
                if scheduler_pass_id.get() is not None:
                    queue_observation("scheduler_exchange", {
                        "pass_id": scheduler_pass_id.get(), "executor_uuid": node.executor_id, "miner_hotkey": node.miner_hotkey,
                        "started_at": started_at, "finished_at": time.time(), "blocked_by_lane": holding_lane is not None,
                        "holding_lane": holding_lane, "sent_commands": timing.sent_commands,
                        "answered": timing.answer is not None, "failure_reason": timing.failure_reason,
                        "commands": [command.name for command in commands],
                    })
                log_commands_timing(node, commands, timing)

    def commands_admitted_before_wave(self, commands: list[NodeCommand]) -> list[NodeCommand]:
        # Budget each active worker, admission lifetime and cleanup before the observed next wave.
        if not settings.VALIDATION_COMPARISON_ENABLED:
            return commands
        next_wave = self.miner_service.next_wave_estimate
        available = (next_wave or 0) - time.monotonic() - INTENT_TTL_SECONDS - EXECUTOR_DEADLINE_MARGIN_SECONDS
        admitted = []
        for command in commands:
            seconds = command.active_worker_seconds
            if seconds == 0:
                admitted.append(command)
            elif seconds is not None and seconds < available:
                admitted.append(command)
                available -= seconds
        return admitted

    async def run_commands_on_node(
        self, node: Node, commands: list[NodeCommand], one_at_a_time: bool, timing: CommandsTiming
    ) -> dict[NodeCommand, Any]:
        commands = self.commands_admitted_before_wave(commands)
        if not commands:
            timing.failure_reason = "no_wave_window"
            return {}
        async with self.miner_service.claim_node_for_scheduler_call(node.executor_id):
            node_ssh = await self.get_live_connection(node, timing)
            commands = self.commands_admitted_before_wave(commands)
            if not commands:
                timing.failure_reason = "no_wave_window"
                return {}
            # built and signed only now: the request's lifetime must not be spent on the key exchange
            request = build_commands_request(
                executor_id=node.executor_id,
                miner_hotkey=node.miner_hotkey,
                commands=commands,
                one_at_a_time=one_at_a_time,
                now=time.time(),
            )
            exchange_started = time.perf_counter()
            try:
                timing.sent_commands = tuple(command.name for command in commands)
                finished = await exchange_signed_document(
                    node_ssh.connection, liumd_command(LIUMD_SUBCOMMAND), sign_intent(request, self.keypair)
                )
                timing.exchange_ms = int((time.perf_counter() - exchange_started) * 1000)
                timing.answer = parse_commands_answer(finished, len(commands))
                if scheduler_pass_id.get() is not None:
                    queue_observation("scheduler_readings", {
                        "pass_id": scheduler_pass_id.get(), "executor_uuid": node.executor_id,
                        "miner_hotkey": node.miner_hotkey, "build_sha": timing.answer.build_sha,
                        "registration": node_ssh.observed_registration,
                        "commands": [{"name": command.name, "container_name": getattr(command, "container_name", None),
                                      "outcome": outcome}
                                     for command, outcome in zip(commands, timing.answer.outcomes, strict=True)],
                    })
            except LocalVerifyUnavailable as exc:
                timing.failure_reason = exc.reason
                if exc.reason == TRANSPORT_FAILURE_REASON:
                    self.drop_connection(node.executor_id)
                logger.warning(
                    "liumd commands gave no readings: node=%s commands=%s error=%s",
                    node.executor_id,
                    ",".join(command.name for command in commands),
                    exc,
                )
                return {}
        readings = get_readings_by_command(node, commands, timing.answer)
        machine = ReadMachineSpecs()
        if machine in readings and node_ssh.observed_registration is not None:
            registration = node_ssh.observed_registration
            context_fields = {"executor_ip": "executor_ip_address", "executor_port": "executor_port",
                              "executor_ssh_port": "executor_ssh_port", "executor_ssh_username": "executor_ssh_username"}
            session_context = {key: registration[source] for source, key in context_fields.items() if source in registration}
            passed = registration.get("tdx_attestation_passed")
            readings[machine] = readings[machine].model_copy(update={
                "session_tdx_attestation_passed": passed if type(passed) is bool else None,
                "session_event_context": session_context,
            })
        return readings

    async def get_live_connection(self, node: Node, timing: CommandsTiming) -> NodeSshConnection:
        # the node's kept connection while open, young and opened through this miner, else a new one over a fresh key
        kept = self.kept_connection_by_executor_id.get(node.executor_id)
        now = time.monotonic()
        if (
            kept is not None
            and kept.miner_hotkey == node.miner_hotkey
            and kept.listed_endpoint == (node.public_address, node.executor_port)
            and now - kept.opened_at <= KEPT_CONNECTION_MAX_AGE_SECONDS
            and not kept.node_ssh.connection.is_closed()
        ):
            kept.last_used_at = now
            timing.key_exchange_ms = 0
            timing.ssh_connect_ms = 0
            timing.is_connection_reused = True
            return kept.node_ssh
        self.drop_connection(node.executor_id)
        miner = await self.subtensor_client.get_miner(node.miner_hotkey)
        node_ssh = await self.miner_service.open_node_ssh_connection_with_key_removed(
            node.miner_hotkey, miner.axon_info.ip, miner.axon_info.port, node.executor_id
        )
        opened_at = time.monotonic()
        self.kept_connection_by_executor_id[node.executor_id] = KeptConnection(
            node_ssh=node_ssh, miner_hotkey=node.miner_hotkey, listed_endpoint=(node.public_address, node.executor_port),
            opened_at=opened_at, last_used_at=opened_at
        )
        timing.key_exchange_ms = node_ssh.key_exchange_ms
        timing.ssh_connect_ms = node_ssh.ssh_connect_ms
        timing.is_connection_reused = False
        return node_ssh

    def drop_connection(self, executor_id: str) -> None:
        kept = self.kept_connection_by_executor_id.pop(executor_id, None)
        if kept is not None:
            kept.node_ssh.connection.close()

    def close_idle_connections(self, now: float) -> None:
        # kept connections unused for too long; one whose node lock is held belongs to a running call
        for executor_id, kept in list(self.kept_connection_by_executor_id.items()):
            is_in_use = self.lock_by_executor_id[executor_id].locked()
            if not is_in_use and now - kept.last_used_at > KEPT_CONNECTION_MAX_IDLE_SECONDS:
                self.drop_connection(executor_id)


def get_readings_by_command(
    node: Node, commands: list[NodeCommand], answer: CommandsAnswer
) -> dict[NodeCommand, Any]:
    # the commands the node answered with a reading that fits the command's reading type
    readings_by_command: dict[NodeCommand, Any] = {}
    for command, outcome in zip(commands, answer.outcomes, strict=True):
        error = outcome.error
        if error is None and isinstance(outcome.reading, dict):
            try:
                # nested readings (a list of dataclasses) are built too, not left as dicts
                readings_by_command[command] = TypeAdapter(command.reading_type).validate_python(outcome.reading)
                continue
            except Exception as exc:
                # a reading type's own code may raise on a malformed document; only this command loses its reading
                error = f"reading does not fit {command.reading_type.__name__}: {type(exc).__name__}: {exc}"
        logger.warning(
            "liumd command gave no reading: node=%s command=%s error=%s",
            node.executor_id,
            command.name,
            error or "no reading",
        )
    return readings_by_command


def log_commands_timing(node: Node, commands: list[NodeCommand], timing: CommandsTiming) -> None:
    # one grep-able key=value line per call; a stage that did not happen is "-"
    answer = timing.answer
    node_timing = answer.node_timing if answer else NodeTiming(admission_ms=None, commands_ms=None, total_ms=None)
    elapsed_ms_by_command = (
        ",".join(f"{command.name}:{outcome.elapsed_ms}" for command, outcome in zip(commands, answer.outcomes))
        if answer
        else "-"
    )
    logger.info(
        "liumd_commands_timing node=%s commands=%s key_exchange_ms=%s ssh_connect_ms=%s connection_reused=%s "
        "exchange_ms=%s node_admission_ms=%s node_commands_ms=%s node_total_ms=%s command_elapsed_ms=%s build_sha=%s",
        node.executor_id,
        ",".join(command.name for command in commands),
        timing.key_exchange_ms if timing.key_exchange_ms is not None else "-",
        timing.ssh_connect_ms if timing.ssh_connect_ms is not None else "-",
        str(timing.is_connection_reused).lower() if timing.is_connection_reused is not None else "-",
        timing.exchange_ms if timing.exchange_ms is not None else "-",
        node_timing.admission_ms if node_timing.admission_ms is not None else "-",
        node_timing.commands_ms if node_timing.commands_ms is not None else "-",
        node_timing.total_ms if node_timing.total_ms is not None else "-",
        elapsed_ms_by_command,
        answer.build_sha if answer else "-",
    )
