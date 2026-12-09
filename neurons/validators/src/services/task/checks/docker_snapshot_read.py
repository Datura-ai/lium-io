"""Reading the cycle's typed docker snapshot for the checks that used to read Docker themselves.

`MachineSpecScrapeCheck` collects `liumd collect docker` once per cycle when
`VALIDATOR_LIUMD_DOCKER` or `LIUMD_DOCKER_SHADOW_ENABLED` is on, and stores the answer's envelope
on `ContextState.docker_snapshot`. A consumer reads a fact here; None means the snapshot was not
collected, so the caller keeps its SSH read.
"""

from __future__ import annotations

from typing import Any

from ..pipeline import Context


def docker_snapshot(ctx: Context) -> dict[str, Any] | None:
    """The typed docker snapshot collected this cycle, or None when it was not collected."""
    collected = ctx.state.docker_snapshot
    if not isinstance(collected, dict):
        return None
    snapshot = collected.get("snapshot")
    return snapshot if isinstance(snapshot, dict) else None


def containers(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    rows = snapshot.get("containers")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def self_container(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The container the collection ran in, when the daemon's cgroup named it."""
    wanted = snapshot.get("self_container_id")
    if not isinstance(wanted, str) or not wanted:
        return {}
    return next((row for row in containers(snapshot) if row.get("id") == wanted), {})
