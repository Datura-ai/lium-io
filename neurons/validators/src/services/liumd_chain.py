"""The validator side of the liumd chain: specs, matmul, VerifyX, sealed in order.

The wire document carries `chain.c0/c1/c2`. Each is AES-256-GCM over the canonical bytes of the
link it seals, under a key derived from the link before it. This module only recomputes the keys
and opens the boxes; it never runs the GPU work. A missing field, a wrong nonce, a reordered or
altered link fails here.

The canonical encoder is shared with liumd (`apps/liumd/crates/liumd-exec/src/chain.rs`): strings
are length-prefixed, object keys are sorted by their UTF-8 bytes, and floats are written at six
decimal places. JSON formatting is never hashed, so the two sides cannot drift on whitespace; the
fixed decimal avoids a one-ULP disagreement between JSON parsers on 17-digit decimals.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from collections.abc import Iterable
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CHAIN_VERSION = "lium-chain/1"
_GCM_NONCE_BYTES = 12


def canonical(value: Any) -> bytes:
    out: list[bytes] = []
    _write(value, out)
    return b"".join(out)


def _write(value: Any, out: list[bytes]) -> None:
    if value is None:
        out.append(b"n")
    elif value is True:
        out.append(b"t")
    elif value is False:
        out.append(b"f")
    elif isinstance(value, int):
        out.append(f"i{value};".encode())
    elif isinstance(value, float):
        out.append(f"f{value:.6f};".encode())
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        out.append(f"s{len(raw)}:".encode())
        out.append(raw)
    elif isinstance(value, (list, tuple)):
        out.append(f"a{len(value)}[".encode())
        for item in value:
            _write(item, out)
        out.append(b"]")
    elif isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: str(item[0]).encode("utf-8"))
        out.append(f"o{len(items)}{{".encode())
        for key, item in items:
            raw_key = str(key).encode("utf-8")
            out.append(f"s{len(raw_key)}:".encode())
            out.append(raw_key)
            _write(item, out)
        out.append(b"}")
    else:
        raise TypeError(f"chain canonical value is {type(value).__name__}")


def _key(label: str, parts: Iterable[bytes]) -> bytes:
    digest = hashlib.sha256()
    digest.update(label.encode())
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()


def _gcm_nonce(label: str, nonce: str) -> bytes:
    return _key("lium-chain/gcm", (label.encode(), nonce.encode()))[:_GCM_NONCE_BYTES]


def _seal(key: bytes, nonce: bytes, plain: bytes) -> str:
    return AESGCM(key).encrypt(nonce, plain, None).hex()


def _open(key: bytes, nonce: bytes, blob: str) -> bytes:
    return AESGCM(key).decrypt(nonce, bytes.fromhex(blob), None)


def _step_bytes(raw_steps: dict[str, Any], name: str) -> bytes:
    return canonical(raw_steps.get(name))


_CHAIN_LIB: Any = None
_CHAIN_LIB_CHECKED = False


def _chain_lib() -> Any:
    """The validator's library, when it exports `verify_chain`; None for an older build."""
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


def _lib_problem(document: dict[str, Any]) -> str | None:
    lib = _chain_lib()
    if lib is None:
        return _python_problem(
            nonce=document["nonce"],
            specs=document.get("specs"),
            raw_steps=document["steps"],
            chain=document.get("chain"),
        )
    pointer = lib.verify_chain(json.dumps(document, separators=(",", ":"), default=str).encode())
    if not pointer:
        return None
    try:
        return ctypes.string_at(pointer).decode("utf-8", errors="replace")[:100]
    finally:
        lib.str_del(pointer)


def chain_problem(*, nonce: str, specs: Any, raw_steps: dict[str, Any], chain: Any) -> str | None:
    """None when every link opens and matches; a short reason otherwise."""
    return _lib_problem({"nonce": nonce, "specs": specs, "steps": raw_steps, "chain": chain})


def _python_problem(*, nonce: str, specs: Any, raw_steps: dict[str, Any], chain: Any) -> str | None:
    if not isinstance(chain, dict):
        return "chain_missing"
    if chain.get("version") != CHAIN_VERSION:
        return "chain_version"
    c0, c1, c2 = chain.get("c0"), chain.get("c1"), chain.get("c2")
    if not all(isinstance(value, str) and value for value in (c0, c1, c2)):
        return "chain_incomplete"

    p0 = canonical(specs)
    k0 = _key("lium-chain/1/0", (nonce.encode(), p0))
    try:
        if _open(k0, _gcm_nonce("c0", nonce), c0) != p0:
            return "c0_mismatch"
    except (InvalidTag, ValueError, TypeError):
        return "c0_invalid"

    p1 = _step_bytes(raw_steps, "matmul")
    k1 = _key("lium-chain/1/1", (nonce.encode(), k0, c0.encode(), p1))
    try:
        if _open(k1, _gcm_nonce("c1", nonce), c1) != p1:
            return "c1_mismatch"
    except (InvalidTag, ValueError, TypeError):
        return "c1_invalid"

    p2 = _step_bytes(raw_steps, "verifyx")
    k2 = _key("lium-chain/1/2", (nonce.encode(), k1, c1.encode(), p2))
    try:
        if _open(k2, _gcm_nonce("c2", nonce), c2) != p2:
            return "c2_mismatch"
    except (InvalidTag, ValueError, TypeError):
        return "c2_invalid"
    return None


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
