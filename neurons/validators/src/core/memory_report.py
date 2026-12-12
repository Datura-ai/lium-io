"""Names what grows in the connector's memory (DAH-8165, diagnostic only).

The connector's memory climbs about 10 MiB an hour from its start until the pod's limit ends it, and neither its log
rates nor a read of the code name the structure that grows. Every REPORT_SECONDS this logs the process's resident size,
the interpreter's allocated blocks, the live task count and the object types with the most live instances, and which of
them grew most since the last report, with the resident-size and allocated-block deltas. Reading it:
- a gc-tracked type that keeps growing names the leak;
- allocated blocks growing with flat tracked counts is an untracked Python allocation (a dict or list of only str,
  bytes or ints, and the strings themselves), still Python's, not a native library's;
- resident size growing with flat allocated blocks and flat counts points below Python (a native library).
"""

import asyncio
import gc
import logging
import os
import sys
from collections import Counter

from core.utils import _m, get_extra_info

logger = logging.getLogger(__name__)

MEMORY_REPORT_EVENT = "[memory] Connector memory report"
REPORT_SECONDS = 900
TOP_TYPES = 15


def _resident_bytes() -> int | None:
    try:
        with open("/proc/self/statm") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def count_types() -> Counter[str]:
    """Live gc-tracked objects by type (containers and class instances, where a leak is held)."""
    return Counter(f"{type(o).__module__}.{type(o).__qualname__}" for o in gc.get_objects())


def report(previous: Counter[str] | None, current: Counter[str], last: dict | None = None) -> dict:
    """One report; ``last`` is the previous report, for the resident-size and allocated-block deltas."""
    summary = {
        "rss_bytes": _resident_bytes(),
        "allocated_blocks": sys.getallocatedblocks(),
        "tasks": len(asyncio.all_tasks()),
        "objects": sum(current.values()),
        "top_types": current.most_common(TOP_TYPES),
    }
    if previous is not None:
        grown = current.copy()
        grown.subtract(previous)
        summary["grew_most"] = [(t, n) for t, n in grown.most_common(TOP_TYPES) if n > 0]
    if last is not None:
        summary["allocated_blocks_delta"] = summary["allocated_blocks"] - last["allocated_blocks"]
        if summary["rss_bytes"] is not None and last["rss_bytes"] is not None:
            summary["rss_delta_bytes"] = summary["rss_bytes"] - last["rss_bytes"]
    return summary


async def run_memory_report() -> None:
    """Logs a report every REPORT_SECONDS until cancelled; a failed report is logged and the next one still runs."""
    previous = last = None
    while True:
        await asyncio.sleep(REPORT_SECONDS)
        try:
            current = count_types()
            summary = report(previous, current, last)
            logger.info(_m(MEMORY_REPORT_EVENT, extra=get_extra_info(summary)))
        except Exception:
            # a MemoryError from the walk near the pod's limit must not end the report for the pod's life, unseen
            logger.exception("[memory] Connector memory report failed; the next one still runs")
            continue
        previous, last = current, summary
