from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import re
import secrets
import shlex
import time
from dataclasses import replace
from functools import cache
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from core.config import settings
from core.utils import _m
from services.gpu_spec_table import H100_PCIE, H100_SXM, is_sxm_on_pcie_adapter, normalize_gpu_model
from services.redis_service import (
    GPU_ANCHOR_HOLDERS_BUILT,
    GPU_ANCHOR_HOLDERS_BUILT_KEY,
    GPU_ANCHOR_KEY,
    GPU_IDENTITY_HW_KEY,
    GPU_IDENTITY_ID_KEY,
    GPU_IDENTITY_PIN_TTL_SECONDS,
    GPU_IDENTITY_UUID_KEY,
    VERIFIED_JOB_COUNT_KEY,
    ReadChanged,
    RedisWrites,
    _proof,
    pin_spellings,
    placeholder_uuid,
    anchor_holder,
    anchor_uuids,
    gpu_anchor_holder_key,
    gpu_identity_attested_key,
    gpu_identity_pass_key,
    gpu_uuid_key,
    holder_executor,
    holder_still_held,
    verified_record_version_key,
)

from ..messages import GpuAttestationIdentityMessages as Msg, render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental, reported_gpu_uuids
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# "NVIDIA Device Identity CA", the self-signed P-384 root every Hopper/Blackwell device certificate chains to.
# Published by NVIDIA as verifier_device_root.pem:
# https://github.com/NVIDIA/nvtrust/blob/main/guest_tools/gpu_verifiers/local_gpu_verifier/src/verifier/certs/verifier_device_root.pem
NVIDIA_DEVICE_ROOT_PEM = Path(__file__).resolve().parents[2] / "assets" / "nvidia_device_identity_ca.pem"

NONCE_BYTES = 32
# The report is the SPDM 1.1 GET_MEASUREMENTS request (version, code, param1, param2, nonce[32], slot) followed
# by the response; the response ends in a raw r||s ECDSA P-384 signature over everything before it.
SPDM_REQUEST_NONCE = slice(4, 4 + NONCE_BYTES)
SPDM_REQUEST_LENGTH = 37
SIGNATURE_BYTES = 96
# Root, "NVIDIA <chip> Identity", "NVIDIA <chip> Provisioner ICA": the cert NVIDIA's provisioner signs at
# manufacture is the 4th from the root ("GH100 A01 GSP BROM"), keyed by the GPU's fused identity key. The
# leaf below it is derived from the firmware measurements, so it changes with firmware and is not an identity.
DEVICE_CERT_FROM_ROOT = 4

ATTEST_MARKER = "--gpu-attest--"
# Runs in the executor container (python3 + libnvidia-ml.so.1 ship there: NVIDIA_DRIVER_CAPABILITIES=all).
# Struct layouts are nvml.h's nvmlConfComputeGpuCertificate_t / nvmlConfComputeGpuAttestationReport_t (R535+) and
# nvmlPciInfo_t. Serial, VBIOS, board part and PCI bus id are read first, so a host that cannot attest still reports them.
# With Confidential Computing off NVIDIA's own tools refuse to attest, so expect a non-zero rc there.
_ATTEST_CODE = f"""
import base64, ctypes, json, sys
n = bytes.fromhex(sys.argv[1]); out = []; b64 = lambda a, k: base64.b64encode(bytes(a[:k])).decode()
class C(ctypes.Structure):
    _fields_ = [("cs", ctypes.c_uint), ("acs", ctypes.c_uint), ("c", ctypes.c_ubyte * 0x1000), ("ac", ctypes.c_ubyte * 0x1400)]
class R(ctypes.Structure):
    _fields_ = [("cec", ctypes.c_uint), ("rs", ctypes.c_uint), ("cecs", ctypes.c_uint), ("n", ctypes.c_ubyte * 32),
                ("r", ctypes.c_ubyte * 0x2000), ("cecr", ctypes.c_ubyte * 0x1000)]
class P(ctypes.Structure):
    _fields_ = [("legacy", ctypes.c_char * 16), ("ids", ctypes.c_uint * 5), ("busId", ctypes.c_char * 32)]
try:
    lib = ctypes.CDLL("libnvidia-ml.so.1"); assert lib.nvmlInit_v2() == 0
    cnt = ctypes.c_uint(); lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
    for i in range(cnt.value):
        h = ctypes.c_void_p(); u = ctypes.create_string_buffer(96); g = {{}}; out.append(g)
        try:
            lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)); lib.nvmlDeviceGetUUID(h, u, 96); g["uuid"] = u.value.decode()
            for k, fn, size in (("serial", "nvmlDeviceGetSerial", 30), ("vbios", "nvmlDeviceGetVbiosVersion", 32), ("board_part", "nvmlDeviceGetBoardPartNumber", 80)):
                b = ctypes.create_string_buffer(size); g[k] = b.value.decode() if getattr(lib, fn)(h, b, size) == 0 else None
            p = P(); g["pci"] = p.busId.decode() if lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(p)) == 0 else None
            c = C(); g["cert_rc"] = lib.nvmlDeviceGetConfComputeGpuCertificate(h, ctypes.byref(c))
            if g["cert_rc"] == 0:
                r = R(); ctypes.memmove(r.n, n, 32); g["report_rc"] = lib.nvmlDeviceGetConfComputeGpuAttestationReport(h, ctypes.byref(r))
                g["chain"] = b64(c.ac, c.acs)
                if g["report_rc"] == 0: g["report"] = b64(r.r, r.rs)
        except Exception as e:
            g["error"] = repr(e)[:200]
except Exception as e:
    out.append({{"error": repr(e)[:200]}})
print("{ATTEST_MARKER}" + json.dumps(out))
"""
ATTEST_TIMEOUT_SECONDS = 60
KEY_UUID = GPU_IDENTITY_UUID_KEY  # GPU UUID -> device identity
KEY_IDENTITY = GPU_IDENTITY_ID_KEY  # device identity -> GPU UUID, across executors and hotkeys
KEY_TTL_SECONDS = GPU_IDENTITY_PIN_TTL_SECONDS
# Fallback for cards that cannot attest. All of it is NVML text: a root provider who fakes every field
# consistently passes. It catches the inconsistent fakes (a swap that keeps the serial, one host listing a
# model mix); only attestation (CC mode) is an anchor the host cannot fake.
KEY_HW = GPU_IDENTITY_HW_KEY  # GPU UUID -> {name, capacity, serial, vbios, pci, board_part}
KEY_SERIAL = "gpu_identity:serial"  # board serial -> GPU UUID, across executors and hotkeys
KEY_HOST = "gpu_identity:host"  # executor address:port -> {uuids, slots}
# a cycle whose decided keys change before every commit is left unread: no pass mark
IDENTITY_READ_ATTEMPTS = 3
# A new set of cards becomes the node's anchor (GpuFingerprintCheck) only without these (an attested card known under
# another UUID, or a UUID now on another attested card) and with no card another node's anchor holds (the GPU anchor
# index in redis_service). Refused in every mode: only attestation is evidence the host cannot fake. The NVML-only
# findings (serial_moved, hardware_changed_under_uuid) fail the node only under the enforcement setting, as any finding.
REANCHOR_REFUSING_FINDINGS = {"identity_moved", "identity_changed"}

# ECC on/off moves the reported total by ~6%; a different model moves it far more.
CAPACITY_TOLERANCE = 0.10
# compared lowercased and without spaces: NVML's and the tools' "no serial" words, bracketed or repeated; a serial of
# one repeated character is filler too
NO_SERIAL = re.compile(r"(?:n/a|notsupported|notavailable|none|unknown|\[|\])*")
# These fields a real swap or a model spoof would have to keep; VBIOS and driver change on legit updates.
PINNED_HW_FIELDS = ("name", "capacity", "serial")
SWAP_FINDINGS = {"identity_moved", "serial_moved", "uuids_changed_same_slots"}


class AttestationInvalid(ValueError):
    """The evidence is present but does not verify: a forged or replayed report, or a chain not from NVIDIA."""


class AnchorIndexBuilding(ReadChanged):
    """The GPU anchor index is still being built by another task: a validator-side state, so the run's verdict is
    withheld (VALIDATOR_REDIS_UNAVAILABLE) rather than scored against the node."""


def build_attest_command(nonce: bytes) -> str:
    return f"python3 -c {shlex.quote(_ATTEST_CODE)} {nonce.hex()}"


@cache
def nvidia_root() -> x509.Certificate:
    return x509.load_pem_x509_certificate(NVIDIA_DEVICE_ROOT_PEM.read_bytes())


def verify_gpu_evidence(chain_pem: bytes, report: bytes, nonce: bytes, root: x509.Certificate) -> dict:
    """Verify one GPU's evidence off the host; return its stable identity.

    The chain must end in `root` (compared by key, not by the host's copy), every cert must be signed by the
    next, the report must carry our nonce and be signed by the chain's leaf key. Raises AttestationInvalid.
    """
    try:
        chain = x509.load_pem_x509_certificates(chain_pem)
    except ValueError as exc:
        raise AttestationInvalid(f"chain_unparsable: {exc}") from exc
    if len(chain) < DEVICE_CERT_FROM_ROOT:
        raise AttestationInvalid(f"chain_too_short: {len(chain)}")
    spki = serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    if chain[-1].public_key().public_bytes(*spki) != root.public_key().public_bytes(*spki):
        raise AttestationInvalid("chain_not_nvidia_root")
    try:
        for cert, issuer in zip(chain, chain[1:]):
            cert.verify_directly_issued_by(issuer)
        chain[-1].verify_directly_issued_by(root)
    except (ValueError, TypeError, InvalidSignature) as exc:
        raise AttestationInvalid(f"chain_signature: {exc!r}"[:200]) from exc

    if len(report) <= SPDM_REQUEST_LENGTH + SIGNATURE_BYTES:
        raise AttestationInvalid(f"report_too_short: {len(report)}")
    if report[SPDM_REQUEST_NONCE] != nonce:
        raise AttestationInvalid("report_nonce_mismatch")
    sig = report[-SIGNATURE_BYTES:]
    half = SIGNATURE_BYTES // 2
    der = encode_dss_signature(int.from_bytes(sig[:half], "big"), int.from_bytes(sig[half:], "big"))
    leaf_key = chain[0].public_key()
    if not isinstance(leaf_key, ec.EllipticCurvePublicKey):
        raise AttestationInvalid("leaf_key_not_ec")
    try:
        leaf_key.verify(der, report[:-SIGNATURE_BYTES], ec.ECDSA(hashes.SHA384()))
    except InvalidSignature as exc:
        raise AttestationInvalid("report_signature") from exc

    device = chain[-DEVICE_CERT_FROM_ROOT]
    serial = device.subject.get_attributes_for_oid(x509.oid.NameOID.SERIAL_NUMBER)
    common_name = device.subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
    return {
        "identity": hashlib.sha256(device.public_key().public_bytes(*spki)).hexdigest()[:32],
        "device_serial": serial[0].value if serial else None,
        "device_cn": common_name[0].value if common_name else None,
    }


def parse_attest_output(stdout: str) -> list[dict]:
    _, marker, payload = (stdout or "").rpartition(ATTEST_MARKER)
    if not marker:
        raise ValueError("Missing GPU attestation marker")
    rows = json.loads(payload.strip().partition("\n")[0])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a list of GPU attestation records")
    for row in rows:
        if any(
            row.get(key) is not None and not isinstance(row[key], str)
            for key in ("uuid", "serial", "vbios", "board_part", "pci", "chain", "report", "error")
        ):
            raise ValueError("Invalid GPU attestation field")
    return rows


def _text(raw) -> str | None:
    return raw.decode() if isinstance(raw, bytes) else raw


def _serial(hw: dict) -> str | None:
    serial = (hw.get("serial") or "").strip()
    compact = "".join(serial.split()).lower()
    return None if NO_SERIAL.fullmatch(compact) or len(set(compact)) == 1 else serial


def hw_changes(previous: dict, current: dict, sxm_on_pcie_adapter: bool = False) -> list[str]:
    """The pinned fields a UUID changed; a field unknown on either side is not compared. On an SXM-on-PCIe adapter
    build (DAH-5677) the H100 SXM name and the H100 PCIe name it is listed under are the same card (DAH-5684): a pin
    written as H100 PCIe before the driver name was pinned still matches."""
    changed = []
    for name in PINNED_HW_FIELDS:
        old, new = previous.get(name), current.get(name)
        if name == "serial":
            old, new = _serial(previous), _serial(current)
        if old in (None, "") or new in (None, ""):
            continue
        if name == "name" and sxm_on_pcie_adapter and {normalize_gpu_model(old), normalize_gpu_model(new)} <= {
            H100_SXM,
            H100_PCIE,
        }:
            continue
        if name == "capacity":
            if abs(float(old) - float(new)) > CAPACITY_TOLERANCE * max(float(old), float(new)):
                changed.append(name)
        elif name == "name":
            # pins written before a name was listed hold the raw driver name; the same card under its listed name
            if normalize_gpu_model(old) != normalize_gpu_model(new):
                changed.append(name)
        elif old != new:
            changed.append(name)
    return changed


def _slot(pci, name) -> str:
    return f"{pci}|{normalize_gpu_model(name) or name}"


def host_slots(hw_by_uuid: dict[str, dict]) -> list[str]:
    """PCI bus id + model per card: what stays when a host renames its cards. Empty unless every card has a bus id."""
    slots = [_slot(hw.get("pci"), hw.get("name")) for hw in hw_by_uuid.values()]
    return sorted(slots) if hw_by_uuid and all(hw.get("pci") for hw in hw_by_uuid.values()) else []


def stored_slots(previous_host: dict) -> list[str]:
    """The stored host's slots with each model under its listed name, as host_slots gives them now."""
    return sorted(_slot(*slot.split("|", 1)) for slot in previous_host.get("slots") or [])


def vbios_below(seen, minimum: str) -> bool | None:
    """Whether `seen` is below `minimum`, comparing the dotted hex fields in order; an "XX" field in `minimum` matches
    any value and the comparison goes on. None when `seen` does not parse as the same number of hex fields."""
    try:
        fields = [int(f, 16) for f in seen.strip().split(".")]
    except (AttributeError, ValueError):
        return None
    floor = minimum.split(".")
    if len(fields) != len(floor):
        return None
    for got, need in zip(fields, floor):
        if need.upper() == "XX":
            continue
        if got != int(need, 16):
            return got < int(need, 16)
    return False


def cc_vbios_findings(hw_by_uuid: dict[str, dict], rows: list[dict], minimums: dict[str, str]) -> dict[str, dict]:
    """Per GPU of a multi-GPU node in Confidential Computing mode: a B200/B300 (any model in `minimums`) whose VBIOS
    is below NVIDIA's minimum VBIOS for CC in R595 ("below") or does not parse ("unparseable"). NVML hands out a card's
    CC certificate only with CC on, so one card with cert_rc 0 marks the node as CC."""
    if len(hw_by_uuid) < 2 or not any(row.get("cert_rc") == 0 for row in rows):
        return {}
    found = {}
    for gpu_uuid, hw in hw_by_uuid.items():
        name = hw.get("name") or ""
        minimum = next((m for model, m in minimums.items() if re.search(rf"\b{re.escape(model)}\b", name)), None)
        if minimum and (below := vbios_below(hw.get("vbios"), minimum)) is not False:
            found[gpu_uuid] = {
                "name": name,
                "vbios": hw.get("vbios"),
                "minimum": minimum,
                "status": "below" if below else "unparseable",
            }
    return found


# the faults a check names when it keeps new cards from the backend because new_cards_withheld says so: the identity
# check refuses them, or could not judge them (its record unreadable, or no time left in the cycle)
FAULT_CARDS_WITHHELD = "cards_withheld"
FAULT_IDENTITY_UNREAD = "identity_unread"
# cycle time kept after the judgement: the pod move's own kernel GPU read (with its reserve) and the report
JUDGE_RESERVE_SECONDS = 60
# a finding only this check's recording run clears (the host's stored UUIDs), never reached on a withheld cycle, so
# withholding on it alone would hold the cards for the key's whole lifetime; it never refuses an anchor either
CLEARED_ONLY_BY_RECORDING = {"uuids_changed_same_slots"}


def _listed(ctx: Context) -> str:
    return ",".join(sorted(set(reported_gpu_uuids(ctx))))


async def new_cards_withheld(ctx: Context) -> str | None:
    """The fault that keeps the cards this cycle lists from the backend as a rented pod's new ones, or None: this
    check, run as a re-anchor that records nothing, fails them (FAULT_CARDS_WITHHELD) or could not judge them
    (FAULT_IDENTITY_UNREAD). For the checks that run before this one (RentedGpuDropCheck, GpuLossHoldCheck,
    GpuFingerprintCheck): judged once per cycle (the verdict is kept on ctx for the others) and only within the
    task's time left, so a slow read withholds the cards instead of the deadline cancelling the cycle."""
    listed = _listed(ctx)
    judged_uuids = reported_gpu_uuids(ctx)
    rows = ((ctx.state.specs or {}).get("gpu") or {}).get("details") or []
    # the backend gets these rows: a partial scrape sets no UUID list, and a card outside the list is never judged
    if not judged_uuids or any(not isinstance(row, dict) or row.get("uuid") not in judged_uuids for row in rows):
        return FAULT_IDENTITY_UNREAD
    cached = ctx.gpu_cards_judged.get(listed)
    if isinstance(cached, str):
        return cached
    fault = FAULT_IDENTITY_UNREAD
    budget = task_seconds_left(ctx) - JUDGE_RESERVE_SECONDS
    try:
        if budget <= 0:
            raise TimeoutError
        async with asyncio.timeout(budget):
            if cached is not None:
                await ctx.services.redis.write_atomically(RedisWrites().unchanged(cached))
                return None
            check = GpuAttestationIdentityCheck(record=False)
            judged = await check.run(ctx.model_copy(update={"gpu_reanchor": True}))
        what = judged.event.what_we_saw or {}
        if not what.get("identity_unread"):
            # any failed verdict, not only a refusal, except one failed only on a finding a withheld cycle cannot clear
            failed_on = set(what.get("findings") or []) - CLEARED_ONLY_BY_RECORDING
            cleared_only = (
                judged.event.reason_code != Msg.REANCHOR_REFUSED.reason
                and judged.updates.get("cc_vbios_passed") is not False
                and not failed_on
            )
            if judged.passed or cleared_only:
                ctx.gpu_cards_judged[listed] = check.read
                return None
            fault = FAULT_CARDS_WITHHELD
    except Exception:  # noqa: BLE001 — no verdict is no clearance
        logger.warning(
            "identity judgement of the new GPU set failed", exc_info=True, extra={**ctx.default_extra, "budget": budget}
        )
    ctx.gpu_cards_judged[listed] = fault
    return fault


def _pin(stored: dict, prefix: str, gpu_uuid: str) -> str | None:
    return next((v for v in (stored[k] for k in pin_spellings(prefix, gpu_uuid)) if v), None)


def _claims_cards(ctx: Context, verified: dict | None) -> bool:
    """This cycle's set is about to become the node's anchor: a re-anchor, or a node with no anchor yet."""
    return ctx.gpu_reanchor or not (verified or {}).get(GPU_ANCHOR_KEY)


def _reanchor_refused(
    ctx: Context,
    placeholders: list[str],
    elsewhere: dict[str, str],
    findings: list[str],
    unread: bool,
    verified: dict | None,
) -> bool:
    """A filler UUID is refused on a re-anchor. A set about to be anchored is also refused when another node's anchor
    holds a card of it (`elsewhere`), or the record could not be read; a new set (ctx.gpu_reanchor) also on a finding
    that an attested card of it was seen before under another UUID, or that a UUID of it is now on another attested
    card, and a first anchor on the former. `verified` is the node's own record as the check read it."""
    return (
        (ctx.gpu_reanchor and bool(placeholders))
        or (_claims_cards(ctx, verified) and bool(elsewhere or unread))
        or (ctx.gpu_reanchor and bool(REANCHOR_REFUSING_FINDINGS & set(findings)))
        # a first anchor too, when the card it attests is pinned under another UUID: the attestation proves it is that
        # card (a UUID string alone proves nothing, so a first anchor listing a pinned UUID coexists)
        or (_claims_cards(ctx, verified) and "identity_moved" in findings)
    )


def _with_board_part_numbers(ctx: Context, hw_by_uuid: dict[str, dict]) -> dict:
    """The state update that sends each GPU's board part number with the GPU details."""
    gpu = (ctx.state.specs or {}).get("gpu")
    if not isinstance(gpu, dict) or not isinstance(gpu.get("details"), list):
        return {}
    # lium-platform drops this key until ReportedGpuDetail declares it (lium-platform#4929), so it can be sent first.
    details = [
        # NVML reports success with an empty string on a card without one
        {**detail, "board_part_number": hw_by_uuid[detail["uuid"]]["board_part"] or None}
        if isinstance(detail, dict) and str(detail.get("uuid")) in hw_by_uuid
        else detail
        for detail in gpu["details"]
    ]
    return {"state": replace(ctx.state, specs={**ctx.state.specs, "gpu": {**gpu, "details": details}})}


class GpuAttestationIdentityCheck:
    """Pin each GPU to the identity NVIDIA signed into the card (DAH-4551).

    The UUIDs the scrape reports come from NVML on the host, which a root provider can fake (a shim
    nvidia-smi, a preloaded libnvidia-ml). On Hopper and Blackwell the card holds an NVIDIA-provisioned
    identity key: the validator sends a fresh nonce, the card signs a report over it, and the validator checks
    the chain to NVIDIA's pinned root and the signature itself. The host can still choose which UUID it pairs
    with a card, so the pairing is pinned both ways in Redis: a UUID may not change identity, an identity may
    not change UUID (on any executor or hotkey), and two UUIDs of one node may not present the same card.

    With Confidential Computing off NVML refuses to attest, so on most bare-metal hosts this logs
    GPU_ATTESTATION_UNAVAILABLE and passes. Shadow by default: findings are warning events and the node
    passes. Under GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED a mismatch or forged evidence fails the node
    (not fatal with a live rental, as HardwareIdentityCheck). Unavailable evidence never fails it, except a
    UUID that attested before and now does not (a downgrade), which counts as a mismatch.

    Fallback for every card (most hosts run with CC off): per UUID the scrape's model and memory plus NVML's
    serial, VBIOS, board part and PCI bus id are pinned. A UUID whose model, memory or serial changes, a host
    listing several models, a serial under a second UUID, or a host whose every UUID is new while its slots
    (bus id + model) are the same, is a finding. VBIOS changes are recorded only (legit updates). A root
    provider can fake all of these consistently: this catches inconsistent fakes, it is not proof.

    In every mode, a set about to become the node's anchor (a re-anchor by GpuFingerprintCheck, or a first anchor) fails
    with GPU_REANCHOR_REFUSED and keeps the old anchor when the record cannot be read; a re-anchor also when an attested card
    of it was seen before under another UUID, a UUID of it is now on another attested card, or it lists a filler UUID. When another node's
    anchor holds a card of it, it fails the same way under GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED; in shadow the
    refusal is logged, the score is kept, and the anchor write still never moves the anchor onto that card. Its
    judgement for the checks before it (new_cards_withheld) keeps a held card from the backend in every mode, and
    those checks fail on it in every mode. A holder holds while its own pass
    mark lasts (GPU_HOLDER_RELEASE_SECONDS). Pins are keyed by gpu_uuid_key (a pin from before under the listed
    spelling or under NVML's own is still read). Only this check's pass (with
    HardwareIdentityCheck's) lets ResultHandler save a re-anchor. Shadow observes a node's own cards; it never moves
    the anchor onto cards that fail these.

    On a multi-GPU node in CC mode, a B200/B300 whose VBIOS is below NVIDIA's minimum VBIOS for CC in R595
    (CC_VBIOS_MINIMUMS) is logged, and fails the node under CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED (on by default).
    """

    check_id = "gpu.validate.attestation_identity"
    # a replay would read the baseline the first run wrote and pass over the swap it found
    replays_after_session_drop = False
    fatal = True

    def __init__(self, record: bool = True):
        # record=False judges only (RentedGpuDropCheck, before this check's turn): no pin is written
        self.record = record
        self.read: dict[str, str | None] = {}

    async def run(self, ctx: Context) -> CheckResult:
        reported = sorted(set(reported_gpu_uuids(ctx)))
        nonce = secrets.token_bytes(NONCE_BYTES)
        rows: list[dict] = []
        # the host's answer never came back whole (an error, a timeout, output without the marker): the cards were not
        # read, which is not the same as cards that cannot attest, so the judgement clears none of them
        attest_unread = False
        if ctx.ssh is not None and reported:
            try:
                res = await asyncio.wait_for(ctx.ssh.run(build_attest_command(nonce)), timeout=ATTEST_TIMEOUT_SECONDS)
                rows = parse_attest_output(res.stdout)
            except Exception as exc:
                attest_unread = True
                logger.warning("gpu attestation read failed: %s", repr(exc)[:500], extra=ctx.default_extra)

        verified: dict[str, dict] = {}
        unavailable: dict[str, str] = {}
        invalid: dict[str, str] = {}
        by_uuid = {row.get("uuid"): row for row in rows if row.get("uuid")}
        for gpu_uuid in reported:
            row = by_uuid.get(gpu_uuid)
            if row is None:
                attest_unread = True
                unavailable[gpu_uuid] = "not_listed"
                continue
            if type(row.get("cert_rc")) is not int or (row["cert_rc"] == 0 and (
                type(row.get("report_rc")) is not int or not row.get("chain")
                or (row["report_rc"] == 0 and not row.get("report"))
            )):
                attest_unread = True
            if not row.get("chain") or not row.get("report"):
                unavailable[gpu_uuid] = row.get("error") or f"cert_rc={row.get('cert_rc')},report_rc={row.get('report_rc')}"
                continue
            try:
                verified[gpu_uuid] = verify_gpu_evidence(
                    base64.b64decode(row["chain"]), base64.b64decode(row["report"]), nonce, nvidia_root()
                )
            except (AttestationInvalid, binascii.Error) as exc:
                invalid[gpu_uuid] = str(exc)[:200]

        sxm_on_pcie_adapter = is_sxm_on_pcie_adapter(ctx.state.specs or {})
        hw_by_uuid: dict[str, dict] = {}
        for detail in ctx.state.gpu_details or []:
            gpu_uuid = detail.get("uuid")
            if gpu_uuid in reported:
                row = by_uuid.get(gpu_uuid) or {}
                hw_by_uuid[gpu_uuid] = {
                    # the driver's name, not the listed one: an HGX board that loses NVLink for a cycle is listed as
                    # H100 PCIe then (DAH-5677), and a pin of that name would flag the board once NVLink is back
                    "name": H100_SXM if sxm_on_pcie_adapter else detail.get("name"),
                    "capacity": detail.get("capacity"),
                    **{k: row.get(k) for k in ("serial", "vbios", "pci", "board_part")},
                }

        findings: list[str] = []
        if invalid:
            findings.append("attestation_invalid")
        identities = [v["identity"] for v in verified.values()]
        if len(set(identities)) != len(identities):
            findings.append("one_card_under_several_uuids")
        if len({gpu_uuid_key(u) for u in reported}) != len(reported):
            findings.append("duplicate_uuid")  # one UUID in two spellings: two cards would share its pins
        if len({hw["name"] for hw in hw_by_uuid.values() if hw.get("name")}) > 1:
            findings.append("mixed_models_one_host")
        serials = [_serial(hw) for hw in hw_by_uuid.values() if _serial(hw)]
        if len(set(serials)) != len(serials):
            findings.append("one_serial_under_several_uuids")

        cc_vbios = cc_vbios_findings(hw_by_uuid, rows, settings.CC_VBIOS_MINIMUMS)
        cc_vbios_fails = settings.CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED and any(
            v["status"] == "below" for v in cc_vbios.values()
        )

        placeholders = [u for u in reported if placeholder_uuid(u)]
        slots = host_slots(hw_by_uuid)
        host_key = f"{KEY_HOST}:{ctx.executor.address}:{ctx.executor.port}"
        own = anchor_holder(ctx.miner_hotkey, str(ctx.executor.uuid))
        decided = list(findings)
        own_record = ctx.verified  # read again below with every key the decision uses; this one if that read fails
        # a card is held against another hotkey only for the same physical card: the host picks the UUID it shows
        attested_ids = {gpu_uuid_key(u): v["identity"] for u, v in verified.items()}
        for _ in range(IDENTITY_READ_ATTEMPTS):
            findings = list(decided)
            moved: dict[str, str] = {}
            # attested findings, recorded when seen: a later NVML entry for the same card in `moved` must not hide them
            attested_findings: set[str] = set()
            changed: dict[str, list[str]] = {}
            elsewhere: dict[str, str] = {}  # GPU UUID -> the other executor whose anchor holds it
            holders_seen: dict[str, str | None] = {}  # GPU UUID -> the anchor index's holder as read here
            pins: dict = {}  # per-card pin key -> [value read here, value to write]
            unread = False  # the record could not be read: nothing above says whether the cards are held elsewhere
            try:
                redis = ctx.services.redis
                # Every read in one MGET: each call holds the validator-wide Redis lock, and one call per key
                # left a multi-GPU node waiting minutes behind the other jobs (p90 186 s, 20 Oct).
                # the node's own record decides the pass mark below: its version is read here, before the record
                keys = [
                    host_key,
                    GPU_ANCHOR_HOLDERS_BUILT_KEY,
                    verified_record_version_key(own),
                    gpu_identity_attested_key(own),
                ]
                for gpu_uuid in reported:
                    keys += pin_spellings(KEY_UUID, gpu_uuid)
                    keys.append(gpu_anchor_holder_key(gpu_uuid))
                    if identity := verified.get(gpu_uuid, {}).get("identity"):
                        keys.append(f"{KEY_IDENTITY}:{identity}")
                    if hw := hw_by_uuid.get(gpu_uuid):
                        keys += pin_spellings(KEY_HW, gpu_uuid)
                        if serial := _serial(hw):
                            keys.append(f"{KEY_SERIAL}:{serial}")
                stored = dict(zip(keys, (_text(v) for v in await redis.mget(keys))))
                if stored[GPU_ANCHOR_HOLDERS_BUILT_KEY] != GPU_ANCHOR_HOLDERS_BUILT:
                    # an index still being built may miss a card's holder: no claim is cleared on it
                    if settings.DRY_RUN or not await redis.backfill_gpu_anchor_holders():
                        raise AnchorIndexBuilding("GPU anchor index is being built")
                    held_keys = [gpu_anchor_holder_key(u) for u in reported]
                    stored.update(zip(held_keys, (_text(v) for v in await redis.mget(held_keys))))
                    stored[GPU_ANCHOR_HOLDERS_BUILT_KEY] = GPU_ANCHOR_HOLDERS_BUILT
                holders_seen = {gpu_uuid_key(u): stored[gpu_anchor_holder_key(u)] for u in reported}
                foreign = {u: h for u in reported if (h := holders_seen[gpu_uuid_key(u)]) and h != own}
                if not foreign:
                    own_record = json.loads((await redis.hmget(VERIFIED_JOB_COUNT_KEY, [own]))[0] or "{}")
                else:
                    others = sorted(set(foreign.values()))
                    pass_keys = [gpu_identity_pass_key(h) for h in others]
                    attested_keys = [gpu_identity_attested_key(h) for h in others]
                    version_keys = [verified_record_version_key(h) for h in others]
                    marks = [_text(v) for v in await redis.mget(pass_keys + attested_keys + version_keys)]
                    # decided on too: a pass or record (by its version key, read before the record, so a write between
                    # the two changes it) changed before the commit re-runs the decision
                    stored.update(zip(pass_keys + attested_keys + version_keys, marks))
                    passes = dict(zip(others, marks[: len(others)]))
                    attested = dict(zip(others, marks[len(others) : 2 * len(others)]))
                    own_raw, *raw_records = await redis.hmget(
                        VERIFIED_JOB_COUNT_KEY, [own, *others]
                    )
                    own_record = json.loads(own_raw or "{}")
                    records = {h: json.loads(r or "{}") for h, r in zip(others, raw_records)}
                    anchored = set(anchor_uuids(own_record))
                    for gpu_uuid, holder in foreign.items():
                        # an entry whose record no longer anchors the card holds nothing, and a card of this node's own
                        # anchor is its own: never a claim (the anchor write never takes it either)
                        card = gpu_uuid_key(gpu_uuid)
                        if (
                            card in anchor_uuids(records[holder])
                            and card not in anchored
                            and holder_still_held(
                                holder, passes[holder], own, card, attested[holder], attested_ids.get(card)
                            )
                        ):
                            elsewhere[gpu_uuid] = holder_executor(holder)
                for gpu_uuid in reported:
                    pinned = _pin(stored, KEY_UUID, gpu_uuid)
                    identity = verified.get(gpu_uuid, {}).get("identity")
                    if pinned and identity and pinned != identity:
                        moved[gpu_uuid] = "uuid_changed_identity"
                        attested_findings.add("identity_changed")
                    elif pinned and (gpu_uuid in unavailable or gpu_uuid in invalid):
                        moved[gpu_uuid] = "attested_before_unavailable_now"
                        attested_findings.add("identity_changed")
                    if identity:
                        owner = stored[f"{KEY_IDENTITY}:{identity}"]
                        if owner and gpu_uuid_key(owner) != gpu_uuid_key(gpu_uuid):
                            moved[gpu_uuid] = f"identity_was_under:{owner}"
                            attested_findings.add("identity_moved")
                    hw = hw_by_uuid.get(gpu_uuid)
                    if hw:
                        previous_hw = _pin(stored, KEY_HW, gpu_uuid)
                        if previous_hw and (fields := hw_changes(json.loads(previous_hw), hw, sxm_on_pcie_adapter)):
                            changed[gpu_uuid] = fields
                        if serial := _serial(hw):
                            owner = stored[f"{KEY_SERIAL}:{serial}"]
                            if owner and gpu_uuid_key(owner) != gpu_uuid_key(gpu_uuid):
                                moved.setdefault(gpu_uuid, f"serial_was_under:{owner}")
                                findings.append("serial_moved")
                previous_host = stored[host_key]
                previous_host = json.loads(previous_host) if previous_host else None
                if (
                    previous_host
                    and slots
                    and stored_slots(previous_host) == slots
                    and not set(previous_host.get("uuids") or []) & set(reported)
                    and not all(_serial(hw) for hw in hw_by_uuid.values())
                ):
                    # every UUID new, same models in the same slots, no serials to tell the cards apart: renamed cards.
                    # With a real serial on every card, a known card under a new UUID is serial_moved; none moved means
                    # a different card set (e.g. a VM moved to new hardware), so it is re-pinned below.
                    findings.append("uuids_changed_same_slots")
                if "identity_moved" in attested_findings:
                    findings.append("identity_moved")  # the attested card under a new UUID: a swap
                if "identity_changed" in attested_findings:
                    findings.append("identity_changed")  # the UUID now on another card, or gone dark
                if changed:
                    findings.append("hardware_changed_under_uuid")
                # proof of holding: each attested card with its identity, never one whose pin is on another card
                proof = {gpu_uuid_key(u): v["identity"] for u, v in verified.items() if u not in moved}
                # the pass mark and proof that keep the node holding its cards are not written here: the anchor write
                # renews them, in its own transaction, only when this check and HardwareIdentityCheck both passed
                writes = RedisWrites()
                # an own proof entry this cycle's verified identity contradicts proves nothing: dropped here, in the
                # watched read's transaction, so a later check failing the cycle (no record write) cannot keep it.
                # Nothing is renewed: the other entries keep their expiries, the key its TTL
                own_proof_key = gpu_identity_attested_key(own)
                own_proof = stored[own_proof_key]
                contradicted = {u for u, i in _proof(own_proof, time.time()).items() if attested_ids.get(u, i) != i}
                if contradicted:
                    writes.set(
                        own_proof_key,
                        json.dumps({u: e for u, e in json.loads(own_proof).items() if u not in contradicted}),
                        keepttl=True,
                    )
                # a node under a finding cannot rewrite its per-card pins, nor can a set the anchor write refuses (a filler
                # UUID, or a card another node holds, in shadow too): its pins would land on the holder's card. The pins
                # are handed to the anchor write (key -> [as read here, new value]), which commits them only with a
                # passing anchor: a cycle a later check fails leaves none that would refuse another node's valid anchor
                if not findings and not _reanchor_refused(
                    ctx, placeholders, elsewhere, findings, unread=False, verified=own_record
                ):
                    for gpu_uuid, v in verified.items():
                        pins[f"{KEY_UUID}:{gpu_uuid_key(gpu_uuid)}"] = v["identity"]
                        pins[f"{KEY_IDENTITY}:{v['identity']}"] = gpu_uuid_key(gpu_uuid)
                    for gpu_uuid, hw in hw_by_uuid.items():
                        pins[f"{KEY_HW}:{gpu_uuid_key(gpu_uuid)}"] = json.dumps(hw)
                        if serial := _serial(hw):
                            pins[f"{KEY_SERIAL}:{serial}"] = gpu_uuid_key(gpu_uuid)
                    pins = {k: [stored.get(k), v] for k, v in pins.items()}
                if (
                    slots
                ):  # always: a whole-set change is reported once, not on every cycle for the TTL
                    writes.set(
                        host_key,
                        json.dumps({"uuids": reported, "slots": slots}),
                        ex=KEY_TTL_SECONDS,
                    )
                # committed only while every key decided on above still holds what was read; a change since (another
                # node's pin, serial, hardware or holder entry) re-runs the read and the decision. A judgement
                # (record=False) writes nothing, and its verdict too stands only on a read that still holds
                if not self.record or settings.DRY_RUN:
                    writes = RedisWrites()
                await redis.write_atomically(writes.unchanged(stored))
                if not self.record:
                    self.read = stored
            except AnchorIndexBuilding:
                if _claims_cards(ctx, own_record):
                    raise
                unread = True
            except ReadChanged as exc:
                logger.warning(
                    _m("gpu identity keys changed before the write, deciding again", extra={**ctx.default_extra, "error": str(exc)})
                )
                continue
            except Exception:
                unread = True
                logger.warning("gpu identity record unavailable", exc_info=True, extra=ctx.default_extra)
            break
        else:
            # the keys kept changing under every read: a validator Redis fault, so the run's verdict is withheld
            raise ReadChanged(f"the identity check's keys kept changing: {IDENTITY_READ_ATTEMPTS} reads")

        if cc_vbios:
            logger.warning(
                _m(
                    "CC multi-GPU node: GPU VBIOS below NVIDIA's minimum or unparseable",
                    extra={**ctx.default_extra, "cc_vbios": cc_vbios, "enforced": cc_vbios_fails},
                )
            )

        enforce = settings.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED
        findings = list(dict.fromkeys(findings))
        what = {
            "verified": verified,
            "unavailable": unavailable,
            "invalid": invalid,
            "moved": moved,
            "hardware_changed": changed,
            "hardware": hw_by_uuid,
            "findings": findings,
            "enforced": enforce,
            **({"identity_unread": True} if unread or attest_unread else {}),
            **({"cc_vbios": cc_vbios} if cc_vbios else {}),
        }
        # non-fatal on a live rental, so calculate_scores reads this flag to zero the score
        cc_updates = {"cc_vbios_passed": False} if cc_vbios_fails else {}
        # the judgement for the checks before this one (record=False) withholds held cards in every mode
        held = elsewhere if enforce or not self.record else {}
        # shadow keeps the score of a set refused only for cards another node holds, but its specs are still withheld
        shadow_refused = {}
        if (
            elsewhere
            and not held
            and _reanchor_refused(ctx, placeholders, elsewhere, findings, unread, own_record)
            and not _reanchor_refused(ctx, placeholders, {}, findings, unread, own_record)
        ):
            logger.warning(
                "shadow, score not changed: re-anchor would be refused, GPUs anchored by another node %s",
                elsewhere,
                extra=ctx.default_extra,
            )
            what["card_hold_shadow"] = sorted(elsewhere)
            shadow_refused = {"gpu_set_refused": True}
        if _reanchor_refused(ctx, placeholders, held, findings, unread, own_record):
            if elsewhere:
                logger.warning("re-anchor refused: GPUs anchored by another node %s", elsewhere, extra=ctx.default_extra)
            # the other node's id stays in the log: the event reaches the provider
            what["refused"] = {
                "placeholder_uuids": placeholders,
                "listed_by_another_node": sorted(elsewhere),
                # refused for the held cards alone: new_cards_withheld hands them to the checks as hold_withheld_cards
                "hold_only": not _reanchor_refused(ctx, placeholders, {}, findings, unread, own_record),
            }
            event = render_message(Msg.REANCHOR_REFUSED, ctx=ctx, check_id=self.check_id, what=what)
            # the anchor stays on the node's own cards (gpu_reanchor off), so it is held until they are back
            return CheckResult(
                passed=False,
                event=event,
                fatal=not has_live_rental(ctx),
                updates={
                    "gpu_reanchor": False,
                    "gpu_attestation_identity_passed": False,
                    "gpu_set_refused": True,
                    **cc_updates,
                },
            )
        # this cycle's set may become the anchor (with HardwareIdentityCheck's pass too), unless its cards changed
        # holder before the write
        cleared = {}
        if not unread and not attest_unread:
            cleared = {
                "gpu_anchor_holders_seen": holders_seen,
                "gpu_attested_identities": proof,
                "gpu_claimed_identities": attested_ids,
                **({"gpu_identity_pins": pins} if self.record and pins else {}),
                **({"gpu_reanchor_identity_cleared": True} if ctx.gpu_reanchor else {}),
            }
        board_parts = _with_board_part_numbers(ctx, hw_by_uuid)
        if findings:
            if cc_vbios_fails and not enforce:  # identity is shadow-only here: lead with the enforced VBIOS finding
                template = Msg.CC_VBIOS_BELOW_MINIMUM
            elif SWAP_FINDINGS & set(findings):
                template = Msg.SWAPPED
            elif {"attestation_invalid", "one_card_under_several_uuids", "identity_changed"} & set(findings):
                template = Msg.MISMATCH
            else:
                template = Msg.INCONSISTENT
            event = render_message(
                template,
                ctx=ctx,
                check_id=self.check_id,
                impact=None if enforce or cc_vbios_fails else "Shadow observation only: score was NOT changed",
                what=what,
            )
            passed = not (enforce or cc_vbios_fails)
            updates = {
                **({"gpu_attestation_identity_passed": False} if enforce else {}),
                **cc_updates,
                **(cleared if passed else {}),
                **shadow_refused,
                **board_parts,
            }
            return CheckResult(passed=passed, event=event, fatal=not has_live_rental(ctx), updates=updates)
        if cc_vbios_fails:
            event = render_message(Msg.CC_VBIOS_BELOW_MINIMUM, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(
                passed=False,
                event=event,
                fatal=not has_live_rental(ctx),
                updates={**cc_updates, **shadow_refused, **board_parts},
            )
        template = Msg.OK if verified and not unavailable else Msg.UNAVAILABLE
        return CheckResult(
            passed=True,
            event=render_message(template, ctx=ctx, check_id=self.check_id, what=what),
            updates={**cleared, **shadow_refused, **board_parts},
        )
