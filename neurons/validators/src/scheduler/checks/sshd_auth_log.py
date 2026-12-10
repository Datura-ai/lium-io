from dataclasses import dataclass

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.sshd_auth_log import ReadSshdAuthLog
from scheduler.targets import Node
from services.task.messages import SshdAuthLogMessages


@dataclass(frozen=True)
class AuthLogCursor:
    miner_hotkey: str
    address: str
    port: int | None
    boot_id: str
    inode: int
    offset: int


class SshdAuthLogCheck(Check):
    name = "sshd_auth_log"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = AuthLogCursor

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadSshdAuthLog()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Only complete lines on a contiguous snapshot advance the scheduler's own position.
        node, previous = check_input.target, check_input.memory
        log = check_input.readings[ReadSshdAuthLog]
        identity = (node.miner_hotkey, node.public_address, node.executor_port, log.boot_id, log.inode)
        offsets = [log.start_offset, *(line.end_offset for line in log.lines)]
        if any(right <= left for left, right in zip(offsets, offsets[1:])):
            return Decision(Verdict.UNKNOWN, reason="invalid_log_offsets", next_memory=previous)
        position = 0
        if previous:
            old_identity = (previous.miner_hotkey, previous.address, previous.port, previous.boot_id, previous.inode)
            if old_identity == identity:
                position = previous.offset
            elif old_identity[:4] == identity[:4]:
                return Decision(Verdict.UNKNOWN, reason="unconfirmed_log_rotation", next_memory=previous)
        if position not in offsets:
            return Decision(Verdict.UNKNOWN, reason="log_gap", next_memory=previous)
        count = sum(line.nonblank for line in log.lines if line.end_offset > position)
        return Decision(Verdict.OK, reason=SshdAuthLogMessages.LOGINS.reason, evidence={"login_count": count},
                        next_memory=AuthLogCursor(*identity, offsets[-1]))
