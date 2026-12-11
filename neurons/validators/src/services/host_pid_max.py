"""The executor host's kernel.pid_max, as the rental create and the validation both read it (DAH-7041).

The create refuses a rental when the host's pid_max is unusable (docker_service `HOST_READ_PID_MAX_STEP`): with no
safe pids limit a tenant fork bomb starves the host's sshd/dockerd. HostPidMaxCheck reads the same file with the same
parser and threshold, so a node the create would refuse on every rent is not listed in the first place.
"""

import uuid

from core.config import settings

from services.const import SECONDS_PER_BLOCK

READ_HOST_PID_MAX_COMMAND = "cat /proc/sys/kernel/pid_max"
# HostPidMaxCheck's record of a refused node, and of the last usable value a node answered (DAH-7721: the create
# takes the latter when its own read gets no answer, since a read with no answer says nothing about the setting)
UNUSABLE_KEY_PREFIX = "host_pid_max_unusable"
ANSWERED_KEY_PREFIX = "host_pid_max_answered"
# about two validation reads of a node: a job cycle is BLOCKS_FOR_JOB blocks (15 min) and a node is read about every
# second cycle, so the record outlives one missed read and no more
ANSWERED_TTL_SECONDS = 4 * settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK
# Floor for a rental container's pids.max when it is clamped to a low host kernel.pid_max: a value
# of 0 or below would read as "unlimited" to Docker, so never emit one.
MIN_RENTAL_PIDS_LIMIT = 512
# what a miss keeps of the host's answer for the log: enough to tell a banner from an empty read
_OUTPUT_KEPT_CHARS = 80


def parse_host_pid_max(exit_status: int | None, stdout: str | None) -> tuple[int | None, str]:
    """(pid_max, "") for a usable answer, else (None, why). Only for a read the host answered (an exit status)."""
    if exit_status != 0:
        return None, f"exit status {exit_status}"
    try:
        value = int((stdout or "").strip())
    except (TypeError, ValueError):
        return None, f"unparsable output {(stdout or '')[:_OUTPUT_KEPT_CHARS]!r}"
    if value <= 0:
        return None, "not positive"
    return value, ""


def canonical_executor_id(value: str) -> str:
    # one record per machine: a miner resending the uuid in another case or form must not find no refusal
    # (lio#2626 canonicalizes it where the miner's answer is parsed; this key does not rely on that)
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        return value


def unusable_key(miner_hotkey: str, executor_uuid: str) -> str:
    # executor uuids are unique only within a miner
    return f"{UNUSABLE_KEY_PREFIX}:{miner_hotkey}:{canonical_executor_id(executor_uuid)}"


def answered_key(miner_hotkey: str, executor_uuid: str) -> str:
    return f"{ANSWERED_KEY_PREFIX}:{miner_hotkey}:{canonical_executor_id(executor_uuid)}"


def pid_max_refused(host_pid_max: int | None) -> bool:
    """True when the create refuses: the pids limit is on and the host PID margin cannot be guaranteed."""
    return settings.RENTAL_PIDS_LIMIT_PER_CPU > 0 and (
        host_pid_max is None or host_pid_max - settings.RENTAL_PIDS_LIMIT_HOST_MARGIN < MIN_RENTAL_PIDS_LIMIT
    )
