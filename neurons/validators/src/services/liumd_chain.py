"""The validator side of the answer chain.

The verifier lives in the native library. This module only passes the answer to it and maps the
returned reason to a short label; it does not contain the key derivation or the box opening.
"""

from __future__ import annotations

import ctypes
import json
import os
from typing import Any

CHAIN_VERSION = "lium-chain/1"

_CHAIN_LIB: Any = None
_CHAIN_LIB_CHECKED = False


def _chain_lib() -> Any:
    """The validator's library when it exports `verify_chain`; None for an older build."""
    global _CHAIN_LIB, _CHAIN_LIB_CHECKED
    if _CHAIN_LIB_CHECKED:
        return _CHAIN_LIB
    _CHAIN_LIB_CHECKED = True
    candidates = [
        os.environ.get("LIUMD_CHAIN_LIB"),
        os.path.join(os.path.dirname(__file__), "..", "..", "libverifyx.so"),
        "/usr/lib/libverifyx.so",
    ]
    for path in candidates:
        if not path or not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        if not hasattr(lib, "verify_chain"):
            continue
        lib.verify_chain.argtypes = [ctypes.c_char_p]
        lib.verify_chain.restype = ctypes.POINTER(ctypes.c_char)
        lib.str_del.argtypes = [ctypes.POINTER(ctypes.c_char)]
        lib.str_del.restype = None
        _CHAIN_LIB = lib
        return lib
    return None


def chain_problem(
    *, nonce: str, specs: Any, raw_steps: dict[str, Any], chain: Any
) -> str | None:
    """None when the library accepts every link; a short reason otherwise."""
    if not isinstance(chain, dict) or chain.get("version") != CHAIN_VERSION:
        return "chain_missing"
    lib = _chain_lib()
    if lib is None:
        return "chain_lib_missing"
    document = {"nonce": nonce, "specs": specs, "steps": raw_steps, "chain": chain}
    pointer = lib.verify_chain(
        json.dumps(document, separators=(",", ":"), default=str).encode()
    )
    if not pointer:
        return None
    try:
        return ctypes.string_at(pointer).decode("utf-8", errors="replace")[:100]
    finally:
        lib.str_del(pointer)


def compare_metrics(
    left: Any, right: Any, *, tolerance: float = 0.1
) -> tuple[bool, dict[str, Any]]:
    """Verdict-level comparison of two metric dicts: equal non-numeric fields, numbers within
    `tolerance` (relative, with a small absolute floor). Returns (match, differing fields)."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return left == right, {}
    diff: dict[str, Any] = {}
    for key in sorted(set(left) | set(right)):
        one, two = left.get(key), right.get(key)
        if isinstance(one, bool) or isinstance(two, bool):
            if one != two:
                diff[key] = [one, two]
        elif isinstance(one, (int, float)) and isinstance(two, (int, float)):
            if abs(one - two) > max(abs(one), abs(two)) * tolerance + 0.01:
                diff[key] = [one, two]
        elif one != two:
            diff[key] = [one, two]
    return not diff, diff


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
