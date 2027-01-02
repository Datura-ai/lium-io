"""DAH-2748: validation errors that mean "someone could not reach something".

An availability error says the platform could not talk to a machine or a service, not that the
machine failed a check. One is enough to take the node off the market: a node nobody can reach
cannot serve a customer, and offering it produces a failed rental.

The class is shared on purpose. A new reachability check joins it by naming who could not reach
what and emitting the event — the validator reaching the node today, the container reaching
Docker Hub or Hugging Face tomorrow. Nothing downstream changes: the backend hides any node
whose last cycle carried an availability error, and the provider portal shows the reason.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field
from services.node_check_locks import NodeOfMiner
from services.task.models import AVAILABILITY_CATEGORY, JobResult, ValidationEvent, build_msg


class ReachSource(StrEnum):
    """Who tried to reach something."""

    VALIDATOR = "validator"
    CONTAINER = "container"
    MINER = "miner"


class ReachTarget(StrEnum):
    """What could not be reached. Add a member for every new reachability check."""

    EXECUTOR_SSH = "executor_ssh"
    # The executor's HTTP API, the miner's side of the node.
    EXECUTOR_API = "executor_api"
    # A card on the node (GpuLossHoldCheck): the validator cannot reach it through NVML.
    GPU = "gpu"
    # The node's renting ports (PortCountCheck): too few answer for every GPU split to be rented.
    EXECUTOR_PORTS = "executor_ports"
    # The node as a whole: a fatal check failed (failed_check_event).
    NODE = "node"
    # The internet, from a container on the node (ContainerOutboundCheck).
    INTERNET = "internet"


# The longest peer-supplied text a reading may keep: the node writes it, the portal shows it.
MAX_PEER_TEXT_LENGTH = 500
# Above this share of one cycle failing at the connect, the validator itself is the suspect and
# the cycle reports nothing about reachability.
FLEET_SHARE_THAT_MEANS_OUR_OWN_OUTAGE = 0.5
# Below this many checked nodes a share says nothing: one bad node out of two is already "most of
# them". A validator this small also cannot empty the market, so it reports what it found.
SMALLEST_FLEET_THAT_CAN_SHOW_AN_OUTAGE = 5


class AvailabilityErrorCode(StrEnum):
    """The code the backend stores and the portal shows. One per check."""

    EXECUTOR_SSH_UNREACHABLE = "EXECUTOR_SSH_UNREACHABLE"
    # DAH-3558: the backend lists the executor as rented, the miner answered the wave without it.
    RENTED_EXECUTOR_NOT_LISTED = "RENTED_EXECUTOR_NOT_LISTED"
    # An unrented node the miner lists (known_executor_ids) but could not reach to install our key.
    EXECUTOR_UNREACHABLE_BY_MINER = "EXECUTOR_UNREACHABLE_BY_MINER"
    # DAH-4457: a GPU dropped out of NVML and the node has not yet read clean and passed the load test (GpuLossHoldCheck).
    GPU_LOST = "GPU_LOST"
    # DAH-4683: NVML reports a card's memory broken (GpuMemoryHealthCheck).
    GPU_MEMORY_HEALTH_FAILED = "GPU_MEMORY_HEALTH_FAILED"
    # DAH-5395: a run ended by a failure that hides the node at once (failed_check_event).
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    # DAH-5351: a busy card's clock collapsed by a thermal slowdown, or still unproven since (GpuThermalThrottleCheck).
    GPU_THERMAL_COLLAPSE = "GPU_THERMAL_COLLAPSE"
    # A reported card the create step cannot attach, so every rent on it fails (GpuKernelCountCheck).
    GPU_KERNEL_UNATTACHABLE = "GPU_KERNEL_UNATTACHABLE"
    # DAH-6241: a card measured below the GPU model the node reports (CapabilityCheck, GpuModelVerdictCheck).
    GPU_MODEL_MISMATCH = "GPU_MODEL_MISMATCH"
    # DAH-6241: a card of a judged model whose GPU check gave no numbers after its one tolerated miss.
    GPU_MODEL_NOT_MEASURED = "GPU_MODEL_NOT_MEASURED"
    # lio#2305: a claimed card whose own work-proof gave no right answer, until a run on it passes.
    GPU_WORK_PROOF_FAILED = "GPU_WORK_PROOF_FAILED"
    # DAH-6539: the node at this address is not the account's (NodeAccountCheck); hidden, a running rental runs on.
    NODE_ACCOUNT_MISMATCH = "NODE_ACCOUNT_MISMATCH"
    # DAH-6539: the account read failed or stalled; a reach failure, so silenced with our own outage like one.
    NODE_ACCOUNT_UNVERIFIED = "NODE_ACCOUNT_UNVERIFIED"
    # DAH-7041: the host answered a kernel.pid_max the create refuses every rental on (HostPidMaxCheck).
    HOST_PID_MAX_UNUSABLE = "HOST_PID_MAX_UNUSABLE"
    # DAH-6855: an executor that applies the rental egress rules itself runs a rental network without them.
    RENTAL_EGRESS_RULES_MISSING = "RENTAL_EGRESS_RULES_MISSING"
    # the host's lium-rentals network is one the create refuses every rental on (RentalNetworkCheck).
    RENTAL_NETWORK_UNUSABLE = "RENTAL_NETWORK_UNUSABLE"
    # the host answered net.ipv4.ip_forward=0: no pod on it reaches the network (HostIpForwardCheck).
    HOST_IP_FORWARD_DISABLED = "HOST_IP_FORWARD_DISABLED"
    # the host's system disk answers with I/O errors or was turned read-only by the kernel (SystemDiskCheck)
    SYSTEM_DISK_FAILED = "SYSTEM_DISK_FAILED"
    # a rented host whose Sysbox is below SYSBOX_MIN_VERSION, with the switch on (SysboxRequiredCheck)
    SYSBOX_BELOW_MINIMUM_VERSION = "SYSBOX_BELOW_MINIMUM_VERSION"
    # a confirmed outbound outage from a container on the node's own rental network (ContainerOutboundCheck)
    NO_OUTBOUND_INTERNET = "NO_OUTBOUND_INTERNET"


# Faults the node itself proved: never a sign of our own outage, and never silenced with one.
NODE_GPU_FAULT_CODES = frozenset(
    {
        AvailabilityErrorCode.GPU_LOST,
        AvailabilityErrorCode.GPU_MEMORY_HEALTH_FAILED,
        AvailabilityErrorCode.GPU_THERMAL_COLLAPSE,
        AvailabilityErrorCode.GPU_KERNEL_UNATTACHABLE,
        AvailabilityErrorCode.GPU_MODEL_MISMATCH,
        AvailabilityErrorCode.GPU_MODEL_NOT_MEASURED,
        AvailabilityErrorCode.GPU_WORK_PROOF_FAILED,
        # read off the machine itself (its host key or account files)
        AvailabilityErrorCode.NODE_ACCOUNT_MISMATCH,
        # the host's own answer to the read, never a read that got none
        AvailabilityErrorCode.HOST_PID_MAX_UNUSABLE,
        # read back off the host's own iptables after the executor had to apply them (RentalEgressGuardCheck)
        AvailabilityErrorCode.RENTAL_EGRESS_RULES_MISSING,
        AvailabilityErrorCode.RENTAL_NETWORK_UNUSABLE,
        AvailabilityErrorCode.HOST_IP_FORWARD_DISABLED,
        AvailabilityErrorCode.SYSTEM_DISK_FAILED,
        # the Sysbox version the node itself reported
        AvailabilityErrorCode.SYSBOX_BELOW_MINIMUM_VERSION,
        # only raised for REASONS_THAT_HIDE_AT_ONCE, all read off the node's own report or probe
        AvailabilityErrorCode.VERIFICATION_FAILED,
    }
)


# DAH-8541: the driver hold of a rented node below the floor. The backend refuses new rentals on it at once and leaves
# the running ones, their score and the node's heartbeat alone.
APPLIES_WHEN_FREE = "applies_when_free"


def _is_the_nodes_own_fault(error: dict[str, Any]) -> bool:
    """A lost or broken GPU, or a node that declares fewer ports than it needs (DAH-3698).

    Neither depends on our probe, so neither is counted as our outage or silenced with one. A
    probe that verified too few of enough declared ports stays a reach failure: counted, silenced.
    """
    if error.get("reason_code") in NODE_GPU_FAULT_CODES:
        return True
    seen = error.get("what_we_saw") or {}
    declared, required = seen.get("declared_port_count"), seen.get("required")
    return (
        error.get("reason_code") == "INSUFFICIENT_PORTS"
        and isinstance(declared, int)
        and isinstance(required, int)
        and declared < required
    )


def build_availability_event(
    *,
    code: AvailabilityErrorCode,
    reach_source: ReachSource,
    reach_target: ReachTarget,
    event_text: str,
    impact: str,
    remediation: str,
    what_we_saw: dict[str, str | int | None],
) -> ValidationEvent:
    """One availability error, naming who could not reach what."""
    return build_msg(
        event=event_text,
        reason=str(code),
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact=impact,
        remediation=remediation,
        what={
            "reach_source": str(reach_source),
            "reach_target": str(reach_target),
            **what_we_saw,
        },
    )


class AvailabilityError(BaseModel):
    """One reachability check that failed, in the shape the provider portal renders.

    A cycle can fail more than one — the image registry and the model hub, say — and each needs
    its own line: what could not be reached, and what we saw when we tried.
    """

    reason_code: str
    reach_source: str
    reach_target: str
    message: str
    remediation: str | None = None
    what_we_saw: dict[str, Any] = Field(default_factory=dict)


def availability_errors(events: list[ValidationEvent] | None) -> list[AvailabilityError]:
    """Every availability error this cycle raised, in the order the checks ran.

    The whole event list is read, not only the last one: a check that fails early still hides
    the node. One entry per reason code — a check that fires twice is still one problem.
    """
    errors: dict[str, AvailabilityError] = {}
    for event in events or []:
        if not event.is_availability_error or event.reason_code in errors:
            continue
        seen = dict(event.what_we_saw)
        errors[event.reason_code] = AvailabilityError(
            reason_code=event.reason_code,
            reach_source=str(seen.pop("reach_source", "")),
            reach_target=str(seen.pop("reach_target", "")),
            message=event.event,
            remediation=event.remediation,
            what_we_saw=seen,
        )
    return list(errors.values())


# The executor reports its own sshd's host key and the validator pins it to this address and port,
# so an untrusted key means a different sshd answered there: in practice the host's own sshd
# (a provider on Discord, 11 Oct 2026: the node SSH port was the host's SSH port). Firewall advice
# misleads. The key is re-read from the miner every cycle, so a recreated executor (new key, same
# port) fails one check and then passes. A repeat usually means the port; rarely the executor's
# sshd still serves a key it no longer reports (host-key files rotated without a reload).
SSH_HOST_KEY_MISMATCH_REMEDIATION = (
    "If this repeats every check, the SSH server on this port is not presenting the host key the "
    "executor reports. Usually another SSH server answers the port (the host's own sshd, or a "
    "port forward to another machine): set the node SSH port (and the public SSH port forward, if "
    "any) to a port that reaches the executor container, not the host's SSH port, then re-run "
    "`lium mine`. If the port already reaches the executor, restart the executor container so its "
    "SSH server loads the key it reports. A single failure while the executor container was being "
    "recreated clears by itself on the next check."
)


def build_ssh_unreachable_event(
    *, executor_uuid: str, host: str, port: int | None, error: str, host_key_mismatch: bool = False
) -> ValidationEvent:
    return build_availability_event(
        code=AvailabilityErrorCode.EXECUTOR_SSH_UNREACHABLE,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.EXECUTOR_SSH,
        event_text="Validator cannot open SSH to this node",
        impact="The node is hidden from the market and cannot take new rentals until a check succeeds.",
        remediation=SSH_HOST_KEY_MISMATCH_REMEDIATION
        if host_key_mismatch
        else (
            "Check that sshd on the node accepts the validator on its management port, "
            "and that no firewall or rate limit rejects the connection. While the source pin is on, the "
            "validator's keys log in only from the validator's addresses, so a relay, tunnel or Docker "
            "userland-proxy in front of sshd makes every login fail; with the pin off it does not. If your "
            "host NATs, relays or proxies inbound SSH, set EXECUTOR_SSH_SOURCE_PIN=false and "
            "EXECUTOR_SSH_SOURCE_LIMITS=false in the executor .env and recreate the executor container "
            "(in ~/compute-subnet/neurons/executor: docker compose up -d --force-recreate; a plain "
            "docker compose up -d or docker restart keeps the old .env values)."
        ),
        what_we_saw={
            "executor_uuid": executor_uuid,
            "ssh_host": host,
            "ssh_port": port,
            # The node's own sshd writes this text, and the provider portal renders it, so the
            # node is not allowed to store a reading of any length it likes.
            "error": error[:MAX_PEER_TEXT_LENGTH],
        },
    )


def build_rented_executor_not_listed_event(
    *, executor_uuid: str, host: str, port: int | None, miner_hotkey: str
) -> ValidationEvent:
    """DAH-3558: a rented node the miner left out of its answer to the wave.

    No pipeline runs for a node the miner does not list, so without this event the wave writes
    nothing about it. This event is the wave's record: the backend lists the executor as rented,
    the miner did not return it. Why the miner left it out is the miner's business (it may drop
    a node before it ever tries to reach it), so the text says only that.
    """
    return build_availability_event(
        code=AvailabilityErrorCode.RENTED_EXECUTOR_NOT_LISTED,
        reach_source=ReachSource.MINER,
        reach_target=ReachTarget.EXECUTOR_API,
        event_text="Rented node missing from the miner's answer",
        impact=(
            "Score 0 for this cycle; the node is hidden from the market until a cycle lists it "
            "again. The backend's staleness sweep reads this row as the node not answering."
        ),
        remediation=(
            "The miner did not return this node in its answer to the validator. Check that the "
            "node is up and that the miner lists it."
        ),
        what_we_saw={
            "executor_uuid": executor_uuid,
            "executor_ip_address": host,
            "executor_port": port,
            "miner_hotkey": miner_hotkey,
        },
    )


# The executor's answer to an upload signed more than UPLOAD_NONCE_MAX_AGE_SECONDS (600) away from its own clock.
STALE_UPLOAD_NONCE = "Stale upload nonce"
# The executor's answer when it does not know the key that signed the request, as outdated node software does.
UNKNOWN_VALIDATOR_KEY = "Invalid validator signature"
# The miner writes a node's answer as "HTTP <status>: <text>". The executor serves POST /upload_ssh_key at its root
# and never answers it 404, so a 404 comes from some other server on that address and port, not from the executor.
NO_EXECUTOR_API_ANSWER = "HTTP 404:"


def build_executor_unreachable_by_miner_event(
    *, executor_uuid: str, miner_hotkey: str, refusal: str | None = None
) -> ValidationEvent:
    """An unrented node the miner lists for this validator and could not reach this wave.

    The miner's answer carries the node's id in ``known_executor_ids`` and not in ``executors``:
    it tried to install the validator's key and the node did not take it. Without this event the
    wave writes nothing and the node only "stops reporting". The miner sends no address for it.

    ``refusal`` is the node's own answer when it did answer and turned the key down
    (``refused_executors``): the node is reachable, so the event names the answer, and for a stale
    nonce the node's clock (22 Nov: 14 refusals were read as "could not reach"). A 404 is no refusal: no
    executor served the request, so the event says so instead of pointing at the executor's log. Same
    code and score: the node still took no key.
    """
    if refusal is not None and refusal.startswith(NO_EXECUTOR_API_ANSWER):
        return build_availability_event(
            code=AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER,
            reach_source=ReachSource.MINER,
            reach_target=ReachTarget.EXECUTOR_API,
            event_text="Miner reached this node's address, but no executor answered there",
            impact="Score 0 for this cycle; the node is hidden from the market until a cycle installs the key.",
            remediation=(
                "The request never reached the executor (HTTP 404 to /upload_ssh_key), so its log shows nothing: "
                "the address and port the miner has for this node point at something else. Compare the node's "
                "registered IP and port with the port the executor container publishes (`EXTERNAL_PORT` in `.env`; "
                "`docker ps` shows it), and check that any router port forward leads to this machine."
            ),
            what_we_saw={"executor_uuid": executor_uuid, "miner_hotkey": miner_hotkey, "node_answer": refusal},
        )
    if refusal is not None:
        if STALE_UPLOAD_NONCE in refusal:
            remediation = (
                "The node's clock is more than 10 minutes off, so it reads the validator's signed request as "
                "stale. Turn on time sync on the machine (`timedatectl set-ntp true`, or chrony/ntpd) and check "
                "that `timedatectl status` shows the clock synchronized."
            )
        elif UNKNOWN_VALIDATOR_KEY in refusal:
            remediation = (
                "The node software is too old to know this validator. Run this once on the machine, with your own path "
                "if it is different: `cd ~/compute-subnet/neurons/executor && git pull && docker compose pull "
                "watchtower && docker compose up -d watchtower`. The node software then updates itself; pods keep "
                "running."
            )
        else:
            remediation = (
                f"The executor answered: {refusal}. Its log has the cause: run "
                "`docker logs --tail 200 executor-executor-1` on the machine and look for /upload_ssh_key."
            )
        return build_availability_event(
            code=AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER,
            reach_source=ReachSource.MINER,
            reach_target=ReachTarget.EXECUTOR_API,
            event_text="Miner reached this node, but the node refused the validator's key",
            impact="Score 0 for this cycle; the node is hidden from the market until a cycle installs the key.",
            remediation=remediation,
            what_we_saw={"executor_uuid": executor_uuid, "miner_hotkey": miner_hotkey, "node_answer": refusal},
        )
    return build_availability_event(
        code=AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER,
        reach_source=ReachSource.MINER,
        reach_target=ReachTarget.EXECUTOR_API,
        event_text="Miner could not reach this node to install the validator's key",
        impact="Score 0 for this cycle; the node is hidden from the market until a cycle reaches it.",
        remediation=(
            "Nothing answered at the IP and port registered for this node. On the machine, `docker ps` must show the "
            "executor container up and publishing the registered port (`EXTERNAL_PORT` in `.env`). Then run "
            "`curl -i http://<registered IP>:<registered port>/` from another machine: any HTTP answer, even an "
            "error, means the port is open; no answer means the IP is wrong, or a firewall or a missing router port "
            "forward blocks it."
        ),
        what_we_saw={"executor_uuid": executor_uuid, "miner_hotkey": miner_hotkey},
    )


def is_our_own_outage(unreachable_count: int, checked_count: int) -> bool:
    """True when so much of one cycle failed at the connect that the validator is the suspect.

    One node that refuses SSH is the node's problem. Most of a cycle refusing at once is ours —
    our egress, our DNS, our keys — and hiding the whole market over it is worse than listing a
    node nobody can reach for one more cycle. The backend's hourly sweep guards `active` the
    same way (DAH-2658).

    A cycle with only a few nodes is exempt: there the share carries no signal, and a validator
    that small cannot empty the market anyway.
    """
    if checked_count < SMALLEST_FLEET_THAT_CAN_SHOW_AN_OUTAGE:
        return False
    return unreachable_count / checked_count > FLEET_SHARE_THAT_MEANS_OUR_OWN_OUTAGE


def _is_the_validators_own_reading(job_result: JobResult, count_kept: bool = False) -> bool:
    """False for a result the validator wrote without contacting the node.

    A RENTED_EXECUTOR_NOT_LISTED row (DAH-3558) is the miner's answer, not a connect the validator
    made, so it says nothing about our egress, DNS or keys: it is left out of the outage ratio on
    both sides, and the silencer leaves it alone. A wave-wide drop by one miner would otherwise
    read as our outage and silence real SSH failures on the rest of the cycle.
    """
    errors = job_result.availability_errors
    if errors is None:
        # a run that reached the node but keeps the stored list (it stopped before the hold re-reads) still read it.
        # Counted only at cycle end (count_kept): in the early tally it would make the share look trusted during our
        # own outage, and a node published early stays hidden after the cycle
        return count_kept and job_result.reached_the_node
    return not errors or any(error.get("reach_source") != ReachSource.MINER for error in errors)


def _checked_and_unreachable(
    job_results: list[JobResult], count_kept: bool = False
) -> tuple[list[JobResult], list[JobResult]]:
    """The two sides of the outage share: the validator's own readings, and those that failed at the connect."""
    checked_results = [result for result in job_results if _is_the_validators_own_reading(result, count_kept)]
    # the node's own faults are never our outage: not counted in the share
    unreachable_results = [
        result
        for result in checked_results
        if any(not _is_the_nodes_own_fault(error) for error in result.availability_errors or [])
    ]
    return checked_results, unreachable_results


def _has_a_finding(errors: list[dict] | None) -> bool:
    """An entry the node takes only once free is no finding of this cycle: a list of only those must never replace the
    stored list (DAH-8541)."""
    return any(error.get(APPLIES_WHEN_FREE) is not True for error in errors or [])


def silence_availability_errors_on_our_own_outage(job_results: list[JobResult]) -> int:
    """Report nothing about reachability when the cycle looks like our own outage.

    Returns how many results were silenced, so the caller can log it; 0 means the cycle is
    trusted and every result keeps what it found. Only the validator's own readings count and
    are silenced (``_is_the_validators_own_reading``).
    """
    checked_results, unreachable_results = _checked_and_unreachable(job_results, count_kept=True)
    if not is_our_own_outage(len(unreachable_results), len(checked_results)):
        return 0
    for result in checked_results:
        # None means "this cycle did not check": the backend leaves the stored errors alone.
        # The node's own faults stay, the node stays hidden.
        own_fault_entries = [
            error for error in result.availability_errors or [] if _is_the_nodes_own_fault(error)
        ]
        result.availability_errors = own_fault_entries if _has_a_finding(own_fault_entries) else None
    return len(checked_results)


class RunningOutageTally:
    """DAH-5635: one cycle's outage share so far, fed each miner's results as its job returns.

    An unrented node that failed is published at once, not after the slowest miner in the fleet,
    but only while the share so far is trusted: at least SMALLEST_FLEET_THAT_CAN_SHOW_AN_OUTAGE
    checked results, and not what ``silence_availability_errors_on_our_own_outage`` would call
    our own outage. A result from another job_batch_id is ignored. The cycle starts a fresh one.
    """

    def __init__(
        self, job_batch_id: str, rented_executor_ids: frozenset[str] = frozenset(), rollout_digest: str | None = None
    ):
        self.job_batch_id = job_batch_id
        # DAH-6951: the executor image digest the rollout tracker knew at cycle start; a registry digest other than
        # it means a push landed in this cycle and its end opens a rollout window. None: no digest to compare with,
        # or the tracker would open no window on a push this cycle (one opened too recently, or grace off)
        self.rollout_digest = rollout_digest
        self.rollout_began = False
        # the backend's rented list at cycle start: a failure is built before the result knows its rentals
        self.rented_executor_ids = rented_executor_ids
        # each node's newest reading, so an express check of a node the wave has counted replaces it
        self._is_unreachable_by_node: dict[NodeOfMiner, bool] = {}
        self._newest_run_id_by_node: dict[NodeOfMiner, int] = {}
        # nodes published early this cycle
        self.published_early: set[NodeOfMiner] = set()

    @property
    def checked_count(self) -> int:
        return len(self._is_unreachable_by_node)

    @property
    def unreachable_count(self) -> int:
        return sum(self._is_unreachable_by_node.values())

    def add(
        self, job_results: list[JobResult], miner_hotkey: str, *, include_rented: bool = False
    ) -> list[JobResult]:
        """Count one miner's results; return those that may be published now (none while the share is untrusted)."""
        checked, unreachable = _checked_and_unreachable(
            [
                result
                for result in job_results
                if result.job_batch_id == self.job_batch_id and not self._is_older_than_counted(result, miner_hotkey)
            ]
        )
        for is_unreachable, results in ((False, checked), (True, unreachable)):
            for result in results:
                node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
                self._is_unreachable_by_node[node] = is_unreachable
                if result.run_id is not None:
                    self._newest_run_id_by_node[node] = result.run_id
        if self.checked_count < SMALLEST_FLEET_THAT_CAN_SHOW_AN_OUTAGE or is_our_own_outage(
            self.unreachable_count, self.checked_count
        ):
            return []
        # DAH-5635: a rented node the wave checked waits for the cycle, so its pod's reboot streak counts once
        return [
            result
            for result in checked
            if _has_a_finding(result.availability_errors)
            and not result.is_successful
            and (
                include_rented
                or not (result.is_rented or str(result.executor_info.uuid).lower() in self.rented_executor_ids)
            )
        ]

    def _is_older_than_counted(self, result: JobResult, miner_hotkey: str) -> bool:
        node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
        return result.run_id is not None and result.run_id < self._newest_run_id_by_node.get(node, 0)

    def restore_published_early(
        self, job_results: list[JobResult], published_before: dict[str, list[dict]], miner_hotkey: str
    ) -> None:
        """After the cycle-end silencer fired: a node published early gets back the list the last cycle
        published for it (published_before), so a node hidden before this cycle stays hidden and one
        listed is listed again. None (stored errors left alone, the early ones included) when this
        process has not published it yet. The silencer's GPU-fault entries stay on top.
        """
        for result in job_results:
            uuid = str(result.executor_info.uuid)
            if NodeOfMiner.of(miner_hotkey, uuid) not in self.published_early:
                continue
            before = published_before.get(uuid.lower())
            if before is None:
                continue
            kept = result.availability_errors or []
            result.availability_errors = kept + [error for error in before if error not in kept]


# DAH-5395: the failure reasons that hide the node at once. Any other failed run keeps the backend's usual rule.
# RENTAL_PROBE_NOT_YET_PROVEN (DAH-7044): a node is first listed by a rental probe that passed.
# EXECUTOR_IMAGE_UNOFFICIAL: only a free node fails it (a rented one passes), and it must take no new rental until the
# image can be confirmed; the backend's own rule takes a free node off only for an outdated image.
REASONS_THAT_HIDE_AT_ONCE = frozenset(
    {
        "EXECUTOR_IMAGE_UNOFFICIAL",
        "GPU_DETAILS_MISMATCH",
        "GPU_UUID_CHANGED",
        "LOGIN_USER_NOT_ROOT",
        "NVLINK_FAULT",
        "NVIDIA_DRIVER_BELOW_MINIMUM",
        "RECLAIMABLE_SECURE_REJECTED",
        "RENTAL_PROBE_NOT_YET_PROVEN",
    }
)


# runs that stop before the checks that re-read the stored restrictions: [] would clear what those checks keep
# (DAH-6546: a pod left unread after a GPU-set move stops the run, and its rerun looks again; DAH-7050: a library
# mismatch not confirmed)
# (DAH-7044: an unreadable rental-probe record, or a probe the validator cannot run for a reason on its own side,
# neither lists an unproven node nor hides a proven one)
# (GPU_FOREIGN_PROCESS: the GPU usage check is fatal and runs before the later checks re-read the stored holds)
# (GPU_LOST_CARDS_WITHHELD: a pod's new cards withheld stops the run where an unread pod does)
# (GPU_REANCHOR_REFUSED: a refused re-anchor stops the run before the stored checks)
REASONS_THAT_KEEP_STORED = frozenset(
    {
        "GPU_FOREIGN_PROCESS",
        "GPU_LOST_CARDS_WITHHELD",
        "GPU_LOST_POD_UNREAD",
        "GPU_REANCHOR_REFUSED",
        "NVML_DIGEST_UNREAD",
        "RENTAL_PROBE_PROOF_UNREADABLE",
        "RENTAL_PROBE_NOT_RUN_ON_VALIDATOR",
    }
)


# A check that could not read the state its availability error depends on: an empty list would clear an error it may
# still hold, so a run with one of these and no error of its own keeps what the backend stored, passing or not.
REASONS_STATE_UNREAD = frozenset({"CONTAINER_OUTBOUND_STATE_UNREAD"})


def run_availability_errors(ok: bool, events: list[ValidationEvent]) -> list[dict] | None:
    """The availability errors a run sends: its own, plus the failed check's entry. A run ended by a reason in
    REASONS_THAT_KEEP_STORED, or with an event in REASONS_STATE_UNREAD, sends None when it found none, so the backend
    keeps what it stored."""
    failed = failed_check_event(ok, events)
    errors = [e.model_dump(mode="json") for e in availability_errors([*events, failed] if failed else events)]
    if not ok and events and events[-1].reason_code in REASONS_THAT_KEEP_STORED:
        return errors or None
    if any(e.reason_code in REASONS_STATE_UNREAD for e in events):
        return errors or None
    return errors


def is_partial_report(result: JobResult) -> bool:
    """The backend's test for a report whose list replaces only the reason codes it carries (its
    is_partial_availability_report): a run ended by a reason in REASONS_THAT_KEEP_STORED, or an unscored run whose
    own session closed in the port check."""
    event = result.validation_event
    if event is None:
        return False
    return event.reason_code in REASONS_THAT_KEEP_STORED or (
        result.scored_at is None
        and event.check_id == "executor.validate.port_connectivity"
        and event.reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"
    )


def _is_image_hold(error: dict) -> bool:
    return (error.get("what_we_saw") or {}).get("failed_reason") == "EXECUTOR_IMAGE_UNOFFICIAL"


def list_after_report(
    sent: list[dict], before: list[dict] | None, partial: bool, *, image_read: bool = True
) -> list[dict] | None:
    """The node's list on the backend after this report, which is what the outage restore puts back. A partial
    report keeps the last list's entries for every reason code it does not carry; with no last list known, the
    backend's list is unknown (None)."""
    after = list(sent)
    if partial:
        if before is None:
            return None
        codes = {error.get("reason_code") for error in sent}
        after.extend(error for error in before if error.get("reason_code") not in codes)
    if not image_read and not any(_is_image_hold(error) for error in after):
        after.extend(error for error in before or [] if _is_image_hold(error))
    return after


def failed_check_event(ok: bool, events: list[ValidationEvent]) -> ValidationEvent | None:
    """The availability entry for a run ended by a reason in REASONS_THAT_HIDE_AT_ONCE, else None.

    The backend hides the node on it and lists it again on the next cycle that sends an empty list.
    A run that already raised an availability error gets none, so nothing is doubled.
    """
    if ok or not events or any(e.is_availability_error for e in events):
        return None
    last_event = events[-1]
    if last_event.reason_code not in REASONS_THAT_HIDE_AT_ONCE:
        return None
    return build_availability_event(
        code=AvailabilityErrorCode.VERIFICATION_FAILED,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.NODE,
        event_text="The node failed a verification check",
        impact="Hidden and takes no new rentals until a check passes; a rental already on it is not touched",
        remediation=f"{last_event.remediation} The node is listed again on the first check that passes.".lstrip(),
        what_we_saw={"failed_check": last_event.check_id, "failed_reason": last_event.reason_code},
    )
