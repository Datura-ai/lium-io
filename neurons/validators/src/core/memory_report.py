"""Names what grows in the connector's memory (DAH-8165, diagnostic only).

The connector's memory climbs about 10 MiB an hour from its start until the pod's limit ends it, and neither its log
rates nor a read of the code name the structure that grows. Every REPORT_SECONDS this logs the process's resident size,
the interpreter's allocated blocks, the live task count and the object types with the most live instances, and which of
them grew most since the last report: a type that keeps growing names the leak, and resident size growing with flat
counts points below Python (a native library).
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


def report(previous: Counter[str] | None, current: Counter[str]) -> dict:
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
    return summary


async def run_memory_report() -> None:
    """Logs a report every REPORT_SECONDS until cancelled."""
    previous = None
    while True:
        await asyncio.sleep(REPORT_SECONDS)
        current = count_types()
        logger.info(_m(MEMORY_REPORT_EVENT, extra=get_extra_info(report(previous, current))))
        previous = current
