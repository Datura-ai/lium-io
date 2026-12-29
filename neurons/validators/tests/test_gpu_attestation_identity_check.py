"""DAH-4551 - GpuAttestationIdentityCheck: NVIDIA chain + nonce-bound report verified off the host, UUID<->identity pins."""
from __future__ import annotations

import base64
import dataclasses
import datetime
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.x509.oid import NameOID
from neurons.validators.src.services.task.checks.gpu_attestation_identity import (
    ATTEST_MARKER,
    AttestationInvalid,
    GpuAttestationIdentityCheck,
    build_attest_command,
    cc_vbios_findings,
    nvidia_root,
    parse_attest_output,
    vbios_below,
    verify_gpu_evidence,
)
from neurons.validators.src.services.task.messages import GpuAttestationIdentityMessages as Msg
from core.utils import JSONFormatter
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from services.redis_service import gpu_anchor_holder_key
from services.task.score_calculator import calculate_scores

from tests.helpers import build_services, build_state, default_executor

MODULE = "neurons.validators.src.services.task.checks.gpu_attestation_identity"
FIXTURES = Path(__file__).parent / "fixtures"
MINIMUMS = {"B200": "97.00.E4.00.XX", "B300": "97.10.64.00.XX"}


# --- NVIDIA's own published sample (nvtrust local_gpu_verifier/src/verifier/samples), checked against the pinned root


def _sample():
    chain = (FIXTURES / "nvidia_hopper_cert_chain.pem").read_bytes()
    report = bytes.fromhex((FIXTURES / "nvidia_hopper_attestation_report.hex").read_text().strip())
    return chain, report, report[4:36]


def test_nvidia_sample_verifies_against_pinned_root():
    chain, report, nonce = _sample()
    got = verify_gpu_evidence(chain, report, nonce, nvidia_root())
    assert got["device_cn"] == "GH100 A01 GSP BROM"
    assert got["device_serial"] == "41431D480FE5E87274"
    assert len(got["identity"]) == 32


def test_nvidia_sample_replayed_under_another_nonce_is_rejected():
    chain, report, _ = _sample()
    with pytest.raises(AttestationInvalid, match="report_nonce_mismatch"):
        verify_gpu_evidence(chain, report, b"\x00" * 32, nvidia_root())


def test_nvidia_sample_with_a_changed_byte_is_rejected():
    chain, report, nonce = _sample()
    tampered = report[:100] + bytes([report[100] ^ 1]) + report[101:]
    with pytest.raises(AttestationInvalid, match="report_signature"):
        verify_gpu_evidence(chain, tampered, nonce, nvidia_root())


# --- synthetic chains: root -> identity -> provisioner ICA -> device -> leaf, all P-384 like NVIDIA's


def _cert(name, key, issuer_name, issuer_key):
    now = datetime.datetime(2025, 1, 1)
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer_name)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=3650))
        .sign(issuer_key, hashes.SHA384())
    )


class FakeCa:
    def __init__(self):
        self.root_key = ec.generate_private_key(ec.SECP384R1())
        self.root = _cert("Test Device Identity CA", self.root_key, "Test Device Identity CA", self.root_key)
        self.ica_keys = [ec.generate_private_key(ec.SECP384R1()) for _ in range(2)]
        self.icas = [
            _cert("Test Identity", self.ica_keys[0], "Test Device Identity CA", self.root_key),
            _cert("Test Provisioner ICA", self.ica_keys[1], "Test Identity", self.ica_keys[0]),
        ]

    def card(self):
        device_key = ec.generate_private_key(ec.SECP384R1())
        leaf_key = ec.generate_private_key(ec.SECP384R1())
        device = _cert("GH100 A01 GSP BROM", device_key, "Test Provisioner ICA", self.ica_keys[1])
        leaf = _cert("GH100 A01 GSP FMC LF", leaf_key, "GH100 A01 GSP BROM", device_key)
        pem = b"".join(c.public_bytes(serialization.Encoding.PEM) for c in [leaf, device, *reversed(self.icas), self.root])
        return SimpleNamespace(pem=pem, leaf_key=leaf_key)


def _report(card, nonce, signer=None):
    body = bytes([0x11, 0xE0, 0x01, 0xFF]) + nonce + b"\x00" + bytes([0x11, 0x60]) + b"measurements" * 4
    r, s = decode_dss_signature((signer or card.leaf_key).sign(body, ec.ECDSA(hashes.SHA384())))
    return body + r.to_bytes(48, "big") + s.to_bytes(48, "big")


def _row(gpu_uuid, card, nonce, **kw):
    return {
        "uuid": gpu_uuid,
        "cert_rc": 0,
        "report_rc": 0,
        "chain": base64.b64encode(card.pem).decode(),
        "report": base64.b64encode(_report(card, nonce, **kw)).decode(),
    }


def test_chain_from_another_root_is_rejected():
    ca, other = FakeCa(), FakeCa()
    card = ca.card()
    nonce = b"\x01" * 32
    with pytest.raises(AttestationInvalid, match="chain_not_nvidia_root"):
        verify_gpu_evidence(card.pem, _report(card, nonce), nonce, other.root)


def test_report_signed_by_a_key_outside_the_chain_is_rejected():
    ca = FakeCa()
    card = ca.card()
    nonce = b"\x02" * 32
    with pytest.raises(AttestationInvalid, match="report_signature"):
        verify_gpu_evidence(card.pem, _report(card, nonce, signer=ec.generate_private_key(ec.SECP384R1())), nonce, ca.root)


def _ctx(context_factory, ca, rows_for, *, gpus=("GPU-a",), redis=None, rented=False, details=None, specs=None):
    """`rows_for(nonce)` is what the host prints for the validator's nonce (the last arg of the command)."""

    async def run(cmd, *args, **kwargs):
        nonce = bytes.fromhex(cmd.rsplit(" ", 1)[1])
        return SimpleNamespace(exit_status=0, stdout=ATTEST_MARKER + json.dumps(rows_for(nonce)) + "\n", stderr="")

    executor = default_executor()
    rented_data = (
        RentedExecutorsResponse(
            executors={
                executor.uuid: RentedExecutor(
                    miner_hotkey="miner-hotkey",
                    executor_ip_address=executor.address,
                    executor_ip_port=str(executor.port),
                    pods=[RentedPod(pod_id="pod-1", container_name="pod_p1")],
                )
            }
        )
        if rented
        else None
    )
    services = build_services(redis=redis) if redis is not None else build_services()
    return context_factory(
        state=build_state(
            gpu_uuids=",".join(gpus),
            rented_data=rented_data,
            gpu_details=details if details is not None else [{"uuid": u, "name": "H100", "capacity": 81559} for u in gpus],
            **({"specs": specs} if specs is not None else {}),
        ),
        ssh=SimpleNamespace(run=run),
        services=services,
        executor=executor,
    )


async def _run(ctx, ca, enforce, enforce_cc_vbios=False, anchor=False):
    with patch(f"{MODULE}.settings") as s, patch(f"{MODULE}.nvidia_root", return_value=ca.root):
        s.DRY_RUN = False
        s.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED = enforce
        s.CC_VBIOS_MINIMUMS = MINIMUMS
        s.CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED = enforce_cc_vbios
        result = await GpuAttestationIdentityCheck().run(ctx)
    if anchor:
        await _anchor_write(ctx, result)
    return result


def _service():
    """RedisService on a fake server: the anchor write needs its transaction."""
    from tests.test_verified_job_anchor_record import _redis_service

    return _redis_service()


async def _anchor_write(ctx, result):
    """On a pass, the record write ResultHandler makes after the pipeline: it takes the cards' index entries."""
    service = ctx.services.redis
    if not result.passed:
        return
    hotkey, executor = ctx.miner_hotkey, str(ctx.executor.uuid)
    record = await service.get_verified_job_info(hotkey, executor, hotkey) or {}
    await service.set_verified_job_info(
        hotkey, executor, prev_info={**record, "uuids": ""} if ctx.gpu_reanchor else record,
        uuids=ctx.state.gpu_uuids or "",
        holders_seen=result.updates.get("gpu_anchor_holders_seen"),
        attested=result.updates.get("gpu_attested_identities"),
        claimed=result.updates.get("gpu_claimed_identities"),
        pins=result.updates.get("gpu_identity_pins"),
    )


@pytest.mark.asyncio
async def test_verified_cards_pass_and_are_pinned(context_factory):
    ca = FakeCa()
    a, b = ca.card(), ca.card()
    service = _service()
    ctx = _ctx(
        context_factory, ca, lambda n: [_row("GPU-a", a, n), _row("GPU-b", b, n)], gpus=("GPU-a", "GPU-b"), redis=service
    )
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason
    assert set(result.event.what_we_saw["verified"]) == {"GPU-a", "GPU-b"}
    # the check pins nothing itself: a cycle a later check fails (failed write, reset) leaves no pin behind
    assert not await service.redis.get("gpu_identity:uuid:gpu-a")
    hotkey, executor = ctx.miner_hotkey, str(ctx.executor.uuid)
    pins = result.updates["gpu_identity_pins"]
    await service.set_verified_job_info(
        hotkey, executor, success=False, uuids="GPU-a,GPU-b", holders_seen=result.updates["gpu_anchor_holders_seen"],
        pins=pins,
    )
    await service.clear_verified_job_info(hotkey, executor, holders_seen=result.updates["gpu_anchor_holders_seen"])
    assert not await service.redis.get("gpu_identity:uuid:gpu-a")
    # the passing anchor write commits them in its own transaction
    await _anchor_write(ctx, result)
    assert await service.redis.get("gpu_identity:uuid:gpu-a")
    assert await service.redis.ttl("gpu_identity:uuid:gpu-a") > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix, newer, binding, read",
    [
        # another node's pass pinned the same identity elsewhere between this check's read and its anchor write
        ("gpu_identity:id:", "gpu-other", True, False),
        # handed as read already: the write judges the pin against what it would bind, not against the read
        ("gpu_identity:id:", "gpu-other", True, True),
        # a newer reading of the same card (a VBIOS update) landed in between: not a binding, so the claim stands
        ("gpu_identity:hw:", '{"vbios": "newer"}', False, False),
    ],
)
# a re-anchor on a cycle a later check failed (failed write, reset) moves the anchor too: same recheck
@pytest.mark.parametrize("write", ["pass", "failed", "reset"])
async def test_a_pin_changed_since_the_check_read_it(context_factory, prefix, newer, binding, read, write):
    ca = FakeCa()
    a = ca.card()
    service = _service()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", a, n)], redis=service)
    result = await _run(ctx, ca, enforce=True)
    changed_key = next(k for k in result.updates["gpu_identity_pins"] if k.startswith(prefix))
    await service.redis.set(changed_key, newer)
    hotkey, executor = ctx.miner_hotkey, str(ctx.executor.uuid)
    seen, pins = result.updates["gpu_anchor_holders_seen"], result.updates["gpu_identity_pins"]
    if read:
        pins = {**pins, changed_key: [newer, pins[changed_key][1]]}
    if write == "reset":
        lost = await service.clear_verified_job_info(
            hotkey, executor, reanchor_uuids=ctx.state.gpu_uuids, holders_seen=seen, pins=pins
        )
    else:
        lost = await service.set_verified_job_info(
            hotkey, executor, prev_info={}, success=write == "pass", uuids=ctx.state.gpu_uuids,
            holders_seen=seen, pins=pins,
        )
    # the changed pin is never overwritten
    assert await service.redis.get(changed_key) == newer.encode()
    if write != "pass":
        # only a passing write commits pins; the anchor follows the binding recheck
        assert not await service.redis.get("gpu_identity:uuid:gpu-a")
        assert lost is binding
        assert bool((await service.get_verified_job_info(hotkey, executor, hotkey) or {}).get("uuids")) is not binding
        return
    if binding:
        # the claim is lost: no pin, no anchor and no index entry for this node
        assert lost is True
        assert not await service.redis.get("gpu_identity:uuid:gpu-a")
        assert not (await service.get_verified_job_info(hotkey, executor, hotkey) or {}).get("uuids")
        assert not await service.redis.get(gpu_anchor_holder_key("GPU-a"))
    else:
        # the anchor and the binding pins are written as on any pass
        assert lost is False
        assert await service.redis.get("gpu_identity:uuid:gpu-a")
        assert (await service.get_verified_job_info(hotkey, executor, hotkey) or {}).get("uuids")
        assert await service.redis.get(gpu_anchor_holder_key("GPU-a"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key, value, claimed, shadow, strict",
    [
        ("gpu_identity:id:card-y", "gpu-b", {"gpu-a": "card-y"}, False, False),
        ("gpu_identity:uuid:gpu-a", "card-x", {"gpu-a": "card-y"}, True, False),
        ("gpu_identity:uuid:gpu-a", "card-x", {}, True, False),
        ("gpu_identity:uuid:gpu-a", "card-y", {"gpu-a": "card-y"}, True, True),
        ("gpu_identity:uuid:gpu-b", "card-x", {"gpu-a": "card-y"}, True, True),
        ("gpu_identity:uuid:gpu-b", "card-x", {}, True, True),
    ],
)
@pytest.mark.parametrize("write", ["pass", "failed", "reset", "reanchor"])
@pytest.mark.parametrize("enforce", [False, True])
async def test_an_anchor_handed_no_pins_still_meets_the_binding(key, value, claimed, shadow, strict, write, enforce):
    service = _service()
    if write == "reanchor":
        await service.set_verified_job_info("hk", "ex", uuids="GPU-z", holders_seen={})
    await service.redis.set(key, value)
    taken = strict if enforce or write == "reanchor" else shadow

    with patch("services.redis_service.settings.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", enforce):
        if write in {"reset", "reanchor"}:
            lost = await service.clear_verified_job_info("hk", "ex", reanchor_uuids="GPU-a", holders_seen={}, claimed=claimed)
        else:
            lost = await service.set_verified_job_info(
                "hk", "ex", prev_info={}, success=write == "pass", uuids="GPU-a", holders_seen={}, claimed=claimed
            )

    assert lost is (not taken)
    anchor = (await service.get_verified_job_info("hk", "ex", "hk") or {}).get("uuids") or ""
    assert anchor == ("GPU-a" if taken else "GPU-z" if write == "reanchor" else "")
    assert bool(await service.redis.get(gpu_anchor_holder_key("GPU-a"))) is taken
    assert await service.redis.get(key) == value.encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_a_contradicted_proof_entry_is_dropped_by_the_check_when_a_later_check_ends_the_cycle(
    context_factory, enforce
):
    from services.redis_service import anchor_holder, gpu_identity_attested_key, gpu_identity_pass_key

    ca = FakeCa()
    a, b, c = ca.card(), ca.card(), ca.card()
    service = _service()
    gpus = ("GPU-a", "GPU-b")
    first = _ctx(context_factory, ca, lambda n: [_row("GPU-a", a, n), _row("GPU-b", b, n)], gpus=gpus, redis=service)
    assert (await _run(first, ca, enforce=enforce, anchor=True)).passed is True
    holder = anchor_holder(first.miner_hotkey, str(first.executor.uuid))
    proof_key = gpu_identity_attested_key(holder)
    before = json.loads(await service.redis.get(proof_key))
    ttl = await service.redis.ttl(proof_key)
    pass_mark = await service.redis.get(gpu_identity_pass_key(holder))
    assert set(before) == {"gpu-a", "gpu-b"}
    # the next cycle verifies another card under GPU-b, then a later check raises: no record write follows
    again = _ctx(context_factory, ca, lambda n: [_row("GPU-a", a, n), _row("GPU-b", c, n)], gpus=gpus, redis=service)
    await _run(again, ca, enforce=enforce)
    # the contradicted entry is gone; nothing renewed: the other entry keeps its expiry, the key its TTL
    assert json.loads(await service.redis.get(proof_key)) == {"gpu-a": before["gpu-a"]}
    assert 0 < await service.redis.ttl(proof_key) <= ttl
    assert await service.redis.get(gpu_identity_pass_key(holder)) == pass_mark


@pytest.mark.asyncio
async def test_an_eight_gpu_node_reads_and_writes_in_three_redis_round_trips(context_factory):
    # Each Redis call waits on the validator-wide lock; one per key kept multi-GPU nodes minutes in this check.
    # Counted on FakeRedis, where write_atomically is one call; the real write adds its WATCH and re-read, which hold
    # no validator-wide lock. The cards' pins are the anchor write's, after the pipeline. The keys, the node's own
    # record (after its version, which the write watches), the write.
    ca = FakeCa()
    gpus = tuple(f"GPU-{i}" for i in range(8))
    cards = {g: ca.card() for g in gpus}
    redis = build_services().redis
    ctx = _ctx(context_factory, ca, lambda n: [_row(g, cards[g], n) for g in gpus], gpus=gpus, redis=redis)
    redis.store["gpu_anchor:holders_built"] = "1"  # the one-time index build is past
    result = await _run(ctx, ca, enforce=True)
    assert result.event.reason_code == Msg.OK.reason
    assert redis.calls == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_uuid_moved_to_another_card_fails_only_when_enforced(context_factory, enforce):
    ca = FakeCa()
    first, second = ca.card(), ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", first, n)], redis=_service())
    assert (await _run(ctx, ca, enforce, anchor=True)).passed is True

    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", second, n)], redis=ctx.services.redis)
    result = await _run(ctx, ca, enforce)
    assert result.passed is (not enforce)
    assert result.event.reason_code == Msg.MISMATCH.reason
    assert result.event.what_we_saw["moved"] == {"GPU-a": "uuid_changed_identity"}
    assert result.updates == (
        {"gpu_attestation_identity_passed": False}
        if enforce
        # in shadow the moved card is no proof of holding (its UUID's pin is on another card), yet its verified
        # identity still goes to the anchor write, which compares a claim on another hotkey's card with it
        else {
            "gpu_anchor_holders_seen": {"gpu-a": "miner-hotkey:executor-123"},
            "gpu_attested_identities": {},
            "gpu_claimed_identities": {"gpu-a": _identity(ca, second)},
        }
    )


@pytest.mark.asyncio
async def test_card_re_added_under_a_swapped_uuid_is_flagged(context_factory):
    ca = FakeCa()
    card = ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", card, n)], redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True

    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-z", card, n)], gpus=("GPU-z",), redis=ctx.services.redis)
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is False
    assert result.event.what_we_saw["moved"] == {"GPU-z": "identity_was_under:gpu-a"}  # pins hold the card key


@pytest.mark.asyncio
async def test_an_attested_card_under_a_new_uuid_is_recorded_when_its_serial_moved_too(context_factory):
    """The serial finding on the same card is recorded beside the attested one, never in its place."""
    ca = FakeCa()
    card = ca.card()
    serial = {"serial": "1650123456789"}
    ctx = _ctx(context_factory, ca, lambda n: [{**_row("GPU-a", card, n), **serial}], redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True

    ctx = _ctx(
        context_factory, ca, lambda n: [{**_row("GPU-z", card, n), **serial}], gpus=("GPU-z",), redis=ctx.services.redis
    )
    result = await _run(ctx, ca, enforce=False)
    assert {"identity_moved", "serial_moved"} <= set(result.event.what_we_saw["findings"])
    assert result.event.what_we_saw["moved"] == {"GPU-z": "identity_was_under:gpu-a"}


@pytest.mark.asyncio
async def test_a_first_anchor_on_an_attested_card_pinned_under_another_uuid_is_refused_in_shadow_mode(context_factory):
    """A node with no anchor yet claims its whole set: an attested conflict refuses it in every mode, as a re-anchor."""
    ca = FakeCa()
    card = ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", card, n)], redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True

    # node B, no anchor yet, attests the same card under another UUID
    result = await _claim(context_factory, ca, "GPU-z", ctx.services.redis, reanchor=False, enforce=False, card=card)
    assert "identity_moved" in result.event.what_we_saw["findings"]
    assert _refused(result) and result.passed is False
    assert "gpu_anchor_holders_seen" not in result.updates


@pytest.mark.asyncio
async def test_one_card_answering_for_two_uuids_is_flagged(context_factory):
    ca = FakeCa()
    card = ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", card, n), _row("GPU-b", card, n)], gpus=("GPU-a", "GPU-b"))
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is False
    assert "one_card_under_several_uuids" in result.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_forged_report_is_flagged_and_not_pinned(context_factory):
    ca = FakeCa()
    card = ca.card()
    forger = ec.generate_private_key(ec.SECP384R1())
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", card, n, signer=forger)])
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["attestation_invalid"]
    assert await ctx.services.redis.get("gpu_identity:uuid:gpu-a") is None


@pytest.mark.asyncio
async def test_cc_off_host_is_unavailable_and_passes_even_enforced(context_factory):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [{"uuid": "GPU-a", "cert_rc": 3}])  # NVML_ERROR_NOT_SUPPORTED
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is True
    assert result.event.reason_code == Msg.UNAVAILABLE.reason
    assert result.event.what_we_saw["unavailable"] == {"GPU-a": "cert_rc=3,report_rc=None"}


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
async def test_attested_card_going_dark_is_a_downgrade(context_factory, rented):
    ca = FakeCa()
    card = ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", card, n)], redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True

    ctx = _ctx(context_factory, ca, lambda n: [{"uuid": "GPU-a", "cert_rc": 3}], redis=ctx.services.redis, rented=rented)
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is False
    assert result.fatal is (not rented)
    assert result.event.what_we_saw["moved"] == {"GPU-a": "attested_before_unavailable_now"}


def test_host_script_runs_and_reports_no_nvml_as_a_row():
    # this box has no libnvidia-ml: the script must still print one parseable row, not crash
    out = subprocess.run(build_attest_command(b"\x03" * 32), shell=True, capture_output=True, text=True, timeout=30)
    rows = parse_attest_output(out.stdout)
    assert len(rows) == 1 and "error" in rows[0]


# --- fallback: NVML serial / VBIOS / PCI slot plus the scrape's model and memory, for cards that cannot attest


def _hw(gpu_uuid, serial=None, vbios="96.00.74.00.01", pci=None):
    return {"uuid": gpu_uuid, "cert_rc": 3, "serial": serial, "vbios": vbios, "pci": pci, "board_part": "900-21010"}


async def _twice(context_factory, first, second, **kw):
    """Run a clean first cycle, then `second`; each is (rows, gpus, details)."""
    ca = FakeCa()
    rows, gpus, details = first
    specs = kw.pop("specs", None)
    first_specs, second_specs = specs if isinstance(specs, tuple) else (specs, specs)
    ctx = _ctx(context_factory, ca, lambda n: rows, gpus=gpus, details=details, specs=first_specs, redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True
    rows, gpus, details = second
    ctx = _ctx(
        context_factory, ca, lambda n: rows, gpus=gpus, details=details, redis=ctx.services.redis, specs=second_specs
    )
    return await _run(ctx, ca, **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_same_serial_under_a_new_uuid_is_a_swap(context_factory, enforce):
    result = await _twice(
        context_factory,
        ([_hw("GPU-a", serial="1650123456789")], ("GPU-a",), None),
        ([_hw("GPU-z", serial="1650123456789")], ("GPU-z",), None),
        enforce=enforce,
    )
    assert result.passed is (not enforce)
    assert result.event.reason_code == Msg.SWAPPED.reason
    assert result.event.what_we_saw["moved"] == {"GPU-z": "serial_was_under:gpu-a"}


@pytest.mark.asyncio
async def test_every_uuid_new_in_the_same_slots_is_a_swap(context_factory):
    # consumer cards report no serial: the PCI slots + model set is what stays
    result = await _twice(
        context_factory,
        ([_hw("GPU-a", pci="00000000:17:00.0"), _hw("GPU-b", pci="00000000:65:00.0")], ("GPU-a", "GPU-b"), None),
        ([_hw("GPU-y", pci="00000000:17:00.0"), _hw("GPU-z", pci="00000000:65:00.0")], ("GPU-y", "GPU-z"), None),
        enforce=True,
    )
    assert result.passed is False
    assert result.event.reason_code == Msg.SWAPPED.reason
    assert result.event.what_we_saw["findings"] == ["uuids_changed_same_slots"]
    # different physical cards in the same slots look identical here, so the message must not claim "same cards"
    assert "same cards" not in result.event.event


@pytest.mark.asyncio
@pytest.mark.parametrize("second_name", ["H100", "H200"], ids=["passes", "passes with a shadow finding"])
@pytest.mark.parametrize("no_board_part", [None, ""])
async def test_the_board_part_number_goes_out_with_the_gpu_details(context_factory, second_name, no_board_part):
    ca = FakeCa()
    names = {"GPU-a": "H100", "GPU-b": second_name}
    details = [{"uuid": uuid, "name": name, "capacity": 81559} for uuid, name in names.items()]
    ctx = _ctx(
        context_factory,
        ca,
        lambda n: [_hw("GPU-a"), {**_hw("GPU-b"), "board_part": no_board_part}],
        gpus=("GPU-a", "GPU-b"),
        details=details,
        specs={"os": "Ubuntu", "gpu": {"count": 2, "details": details}},
        redis=_service(),
    )

    result = await _run(ctx, ca, enforce=False)

    assert result.passed is True
    assert bool(result.event.what_we_saw["findings"]) is (second_name == "H200")
    sent = [{**details[0], "board_part_number": "900-21010"}, {**details[1], "board_part_number": None}]
    assert result.updates["state"].specs == {"os": "Ubuntu", "gpu": {"count": 2, "details": sent}}


@pytest.mark.asyncio
async def test_a_backend_without_the_board_part_field_reads_the_details_as_before(context_factory):
    from pydantic import BaseModel

    # Like lium-platform's ReportedGpuDetail until lium-platform#4929: an undeclared key is ignored, not refused.
    class BackendDetail(BaseModel):
        uuid: str

    ca = FakeCa()
    specs = {"gpu": {"details": [{"uuid": "GPU-a"}]}}
    ctx = _ctx(context_factory, ca, lambda n: [_hw("GPU-a")], specs=specs, redis=_service())

    result = await _run(ctx, ca, enforce=False)

    [sent] = result.updates["state"].specs["gpu"]["details"]
    assert sent["board_part_number"] == "900-21010"
    assert BackendDetail(**sent).model_dump() == {"uuid": "GPU-a"}


A_SLOTS = ("00000000:17:00.0", "00000000:65:00.0")


def _set(uuids, serials=(None, None)):
    return [_hw(u, serial=s, pci=p) for u, s, p in zip(uuids, serials, A_SLOTS)], tuple(uuids), None


async def _cycles(context_factory, *cycles):
    """Run each (rows, gpus, details) cycle on one Redis; return every result."""
    ca, redis, results = FakeCa(), _service(), []
    for rows, gpus, details in cycles:
        ctx = _ctx(context_factory, ca, lambda n, rows=rows: rows, gpus=gpus, details=details, redis=redis)
        results.append(await _run(ctx, ca, enforce=True, anchor=True))
    return results


@pytest.mark.asyncio
async def test_whole_set_change_is_reported_once_then_the_new_set_is_the_baseline(context_factory):
    first, changed, again = await _cycles(
        context_factory, _set(("GPU-a", "GPU-b")), _set(("GPU-y", "GPU-z")), _set(("GPU-y", "GPU-z"))
    )
    assert first.passed is True
    assert changed.event.what_we_saw["findings"] == ["uuids_changed_same_slots"]
    assert again.passed is True
    assert again.event.what_we_saw["findings"] == []


@pytest.mark.asyncio
async def test_new_set_with_all_new_serials_in_the_same_slots_is_not_a_swap(context_factory):
    results = await _cycles(
        context_factory,
        _set(("GPU-a", "GPU-b"), ("1650000000001", "1650000000002")),
        _set(("GPU-y", "GPU-z"), ("1650000000003", "1650000000004")),
        _set(("GPU-p", "GPU-q"), ("1650000000005", "1650000000006")),
    )
    assert [r.passed for r in results] == [True, True, True]
    assert all(r.event.what_we_saw["findings"] == [] for r in results)


@pytest.mark.asyncio
async def test_new_uuids_keeping_the_serials_stay_flagged_every_cycle(context_factory):
    serials = ("1650000000001", "1650000000002")
    _, changed, again = await _cycles(
        context_factory, _set(("GPU-a", "GPU-b"), serials), _set(("GPU-y", "GPU-z"), serials), _set(("GPU-y", "GPU-z"), serials)
    )
    for result in (changed, again):
        assert result.passed is False
        assert result.event.reason_code == Msg.SWAPPED.reason
        assert "serial_moved" in result.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_whole_set_replaced_with_new_serials_is_re_pinned(context_factory):
    # a VM moved to other physical cards: every UUID new, same slots, every card a new real serial
    ca = FakeCa()
    old = [_hw("GPU-a", serial="1650000000001", pci="00000000:17:00.0"), _hw("GPU-b", serial="1650000000002", pci="00000000:65:00.0")]
    ctx = _ctx(context_factory, ca, lambda n: old, gpus=("GPU-a", "GPU-b"))
    assert (await _run(ctx, ca, enforce=True)).passed is True
    new = [_hw("GPU-y", serial="1650000000003", pci="00000000:17:00.0"), _hw("GPU-z", serial="1650000000004", pci="00000000:65:00.0")]
    redis = ctx.services.redis
    ctx = _ctx(context_factory, ca, lambda n: new, gpus=("GPU-y", "GPU-z"), redis=redis)
    assert (await _run(ctx, ca, enforce=True)).passed is True
    host = json.loads(await redis.get(f"gpu_identity:host:{ctx.executor.address}:{ctx.executor.port}"))
    assert host["uuids"] == ["GPU-y", "GPU-z"]


@pytest.mark.asyncio
async def test_replacing_one_failed_card_in_place_is_not_a_swap(context_factory):
    result = await _twice(
        context_factory,
        ([_hw("GPU-a", pci="00000000:17:00.0"), _hw("GPU-b", pci="00000000:65:00.0")], ("GPU-a", "GPU-b"), None),
        ([_hw("GPU-a", pci="00000000:17:00.0"), _hw("GPU-n", pci="00000000:65:00.0")], ("GPU-a", "GPU-n"), None),
        enforce=True,
    )
    assert result.passed is True


@pytest.mark.asyncio
async def test_one_host_listing_several_models_is_inconsistent(context_factory):
    ca = FakeCa()
    gpus = ("GPU-a", "GPU-b", "GPU-c")
    details = [
        {"uuid": "GPU-a", "name": "H100", "capacity": 81559},
        {"uuid": "GPU-b", "name": "A100", "capacity": 81920},
        {"uuid": "GPU-c", "name": "RTX 4090", "capacity": 24564},
    ]
    ctx = _ctx(context_factory, ca, lambda n: [_hw(u) for u in gpus], gpus=gpus, details=details)
    result = await _run(ctx, ca, enforce=True)
    assert result.passed is False
    assert result.event.reason_code == Msg.INCONSISTENT.reason
    assert result.event.what_we_saw["findings"] == ["mixed_models_one_host"]


@pytest.mark.asyncio
async def test_uuid_changing_model_across_cycles_is_inconsistent(context_factory):
    result = await _twice(
        context_factory,
        ([_hw("GPU-a")], ("GPU-a",), [{"uuid": "GPU-a", "name": "H100", "capacity": 81559}]),
        ([_hw("GPU-a")], ("GPU-a",), [{"uuid": "GPU-a", "name": "H200", "capacity": 143771}]),
        enforce=True,
    )
    assert result.passed is False
    assert result.event.reason_code == Msg.INCONSISTENT.reason
    assert result.event.what_we_saw["hardware_changed"] == {"GPU-a": ["name", "capacity"]}


RAW_NAME, LISTED_NAME = "NVIDIA RTX PRO 5000 72GB Blackwell", "NVIDIA RTX PRO 5000 Blackwell"


def _named(uuids, name):
    rows, gpus, _ = _set(uuids)
    return rows, gpus, [{"uuid": u, "name": name, "capacity": 73000} for u in uuids]


@pytest.mark.asyncio
async def test_cards_pinned_under_the_raw_driver_name_pass_under_the_listed_name(context_factory):
    # pins written before a naming rule hold the raw driver name; the same cards listed under its model are no change
    results = await _cycles(
        context_factory,
        _named(("GPU-a", "GPU-b"), RAW_NAME),
        _named(("GPU-a", "GPU-b"), LISTED_NAME),
        _named(("GPU-a", "GPU-b"), LISTED_NAME),
    )
    assert [r.passed for r in results] == [True, True, True]
    assert all(r.event.what_we_saw["findings"] == [] for r in results)
    assert all(r.event.what_we_saw["hardware_changed"] == {} for r in results)


@pytest.mark.asyncio
async def test_every_uuid_new_in_slots_pinned_under_the_raw_name_is_a_swap(context_factory):
    _, changed = await _cycles(
        context_factory, _named(("GPU-a", "GPU-b"), RAW_NAME), _named(("GPU-y", "GPU-z"), LISTED_NAME)
    )
    assert changed.passed is False
    assert changed.event.what_we_saw["findings"] == ["uuids_changed_same_slots"]


ADAPTER_SPECS = {
    "gpu": {"count": 2, "details": [{"name": "NVIDIA H100 80GB HBM3"}] * 2},
    "interconnect": {"nvlink": False, "nvlink_pairs": 0},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("specs", "passed"), [(ADAPTER_SPECS, True), (None, False)])
async def test_an_adapter_build_listed_as_h100_pcie_is_not_a_hardware_change(context_factory, specs, passed):
    # DAH-5684: the DAH-5677 rename of an SXM-on-PCIe adapter build flagged every such card as changed hardware
    gpus = ("GPU-a", "GPU-b")
    result = await _twice(
        context_factory,
        ([_hw(u) for u in gpus], gpus, [{"uuid": u, "name": "NVIDIA H100 80GB HBM3", "capacity": 81559} for u in gpus]),
        ([_hw(u) for u in gpus], gpus, [{"uuid": u, "name": "NVIDIA H100 PCIe", "capacity": 81559} for u in gpus]),
        enforce=True,
        specs=specs,
    )
    assert result.passed is passed
    assert bool(result.event.what_we_saw["hardware_changed"]) is not passed


@pytest.mark.asyncio
async def test_an_hgx_board_back_from_a_cycle_without_nvlink_is_not_a_hardware_change(context_factory):
    # DAH-5684: the cycle without NVLink lists the board as H100 PCIe; its pin keeps the driver's H100 SXM name
    gpus = ("GPU-a", "GPU-b")
    hgx_specs = {**ADAPTER_SPECS, "interconnect": {"nvlink": True, "nvlink_pairs": 1}}
    result = await _twice(
        context_factory,
        ([_hw(u) for u in gpus], gpus, [{"uuid": u, "name": "NVIDIA H100 PCIe", "capacity": 81559} for u in gpus]),
        ([_hw(u) for u in gpus], gpus, [{"uuid": u, "name": "NVIDIA H100 80GB HBM3", "capacity": 81559} for u in gpus]),
        enforce=True,
        specs=(ADAPTER_SPECS, hgx_specs),
    )
    assert result.passed is True
    assert result.event.what_we_saw["hardware_changed"] == {}


@pytest.mark.asyncio
async def test_vbios_update_and_ecc_toggle_are_recorded_not_flagged(context_factory):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw("GPU-a", serial="1650123456789")], redis=_service())
    assert (await _run(ctx, ca, enforce=True, anchor=True)).passed is True
    redis = ctx.services.redis
    ctx = _ctx(
        context_factory,
        ca,
        lambda n: [_hw("GPU-a", serial="1650123456789", vbios="96.00.99.00.02")],
        details=[{"uuid": "GPU-a", "name": "H100", "capacity": 79647}],  # ECC on: ~2.3% less
        redis=redis,
    )
    result = await _run(ctx, ca, enforce=True, anchor=True)
    assert result.passed is True
    assert result.event.reason_code == Msg.UNAVAILABLE.reason
    assert json.loads(await redis.get("gpu_identity:hw:gpu-a"))["vbios"] == "96.00.99.00.02"


# --- multi-GPU CC needs NVIDIA's minimum VBIOS on B200/B300 (R595 Trusted Computing release notes, MPT CC table)


@pytest.mark.parametrize(
    ("seen", "minimum", "expected"),
    [
        ("97.00.C5.00.2D", "97.00.E4.00.XX", True),  # the reported node
        ("97.00.E4.00.00", "97.00.E4.00.XX", False),  # at the minimum, any last field
        ("97.00.e4.00.ff", "97.00.E4.00.XX", False),
        ("97.00.F0.00.01", "97.00.E4.00.XX", False),
        ("97.10.63.00.99", "97.10.64.00.XX", True),
        ("98.00.00.00.00", "97.10.64.00.XX", False),
        ("garbage", "97.00.E4.00.XX", None),
        ("97.00.E4", "97.00.E4.00.XX", None),
        (None, "97.00.E4.00.XX", None),
        ("97.00.E4.00.00", "97.XX.E5.00.00", True),  # an XX field before the last one is skipped, not the end
    ],
)
def test_vbios_below(seen, minimum, expected):
    assert vbios_below(seen, minimum) is expected


def _b200(gpu_uuid, vbios, cert_rc=0):
    return {"uuid": gpu_uuid, "cert_rc": cert_rc, "vbios": vbios}


def _hw_of(rows, name="NVIDIA B200"):
    return {r["uuid"]: {"name": name, "vbios": r["vbios"]} for r in rows}


def test_cc_vbios_flags_b200_and_b300_below_the_minimum():
    rows = [_b200("GPU-a", "97.00.C5.00.2D"), _b200("GPU-b", "97.00.E4.00.01")]
    assert cc_vbios_findings(_hw_of(rows), rows, MINIMUMS) == {
        "GPU-a": {"name": "NVIDIA B200", "vbios": "97.00.C5.00.2D", "minimum": "97.00.E4.00.XX", "status": "below"}
    }
    rows = [_b200("GPU-a", "97.10.50.00.01"), _b200("GPU-b", "97.10.64.00.01")]
    assert set(cc_vbios_findings(_hw_of(rows, "NVIDIA B300 SXM6 AC"), rows, MINIMUMS)) == {"GPU-a"}


def test_cc_vbios_skips_cc_off_single_gpu_and_other_models():
    old = [_b200("GPU-a", "97.00.C5.00.2D"), _b200("GPU-b", "97.00.C5.00.2D")]
    cc_off = [{**r, "cert_rc": 3} for r in old]
    assert cc_vbios_findings(_hw_of(cc_off), cc_off, MINIMUMS) == {}
    assert cc_vbios_findings(_hw_of(old[:1]), old[:1], MINIMUMS) == {}  # single-GPU CC is not multi-GPU
    assert cc_vbios_findings(_hw_of(old, "NVIDIA H200"), old, MINIMUMS) == {}
    assert cc_vbios_findings(_hw_of(old, "NVIDIA GB200"), old, MINIMUMS) == {}


def test_cc_vbios_unparseable_is_reported_not_raised():
    rows = [_b200("GPU-a", None), _b200("GPU-b", "n/a")]
    found = cc_vbios_findings(_hw_of(rows), rows, MINIMUMS)
    assert {v["status"] for v in found.values()} == {"unparseable"}


def _cc_b200_ctx(context_factory, ca, vbios, rented=False):
    gpus = ("GPU-a", "GPU-b")
    cards = {g: ca.card() for g in gpus}
    details = [{"uuid": g, "name": "NVIDIA B200", "capacity": 183359} for g in gpus]
    return _ctx(
        context_factory,
        ca,
        lambda n: [{**_row(g, cards[g], n), "vbios": vbios, "board_part": "900-21010"} for g in gpus],
        gpus=gpus,
        details=details,
        specs={"gpu": {"details": details}},
        rented=rented,
    )


@pytest.mark.asyncio
async def test_cc_vbios_below_minimum_is_only_logged_with_its_flag_off(context_factory, caplog):
    ca = FakeCa()
    ctx = _cc_b200_ctx(context_factory, ca, "97.00.C5.00.2D")
    with caplog.at_level("WARNING", logger=MODULE):
        result = await _run(ctx, ca, enforce=True, enforce_cc_vbios=False)
    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason
    assert set(result.event.what_we_saw["cc_vbios"]) == {"GPU-a", "GPU-b"}
    record = next(r for r in caplog.records if "VBIOS" in r.getMessage())
    payload = json.loads(JSONFormatter(include_validator_hotkey=False).format(record))  # what operators see
    assert payload["extra"]["cc_vbios"] == result.event.what_we_saw["cc_vbios"]
    assert payload["extra"]["enforced"] is False


def _scorable(ctx):
    """Unrelated score gates satisfied: no price cap to hit, and an idle node needs a verifyx EMA."""
    state = dataclasses.replace(ctx.state, specs={"network": {"ema_verifyx_download_speed": 500.0}})
    return ctx.model_copy(update={"state": state, "executor": ctx.executor.model_copy(update={"price_per_gpu": None})})


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("enforce_cc", [False, True])
@pytest.mark.parametrize("identity_finding", [False, True])
async def test_cc_vbios_below_minimum_fails_only_under_its_flag(
    context_factory, rented, enforce, enforce_cc, identity_finding
):
    ca = FakeCa()
    ctx = _cc_b200_ctx(context_factory, ca, "97.00.C5.00.2D", rented=rented)
    if identity_finding:  # another node's card already pinned under GPU-a: identity_changed
        await ctx.services.redis.set("gpu_identity:uuid:GPU-a", "another-card")
    result = await _run(ctx, ca, enforce, enforce_cc_vbios=enforce_cc)
    details = result.updates["state"].specs["gpu"]["details"]
    assert [d["board_part_number"] for d in details] == ["900-21010", "900-21010"]
    expected_failure = enforce_cc or (enforce and identity_finding)
    assert result.passed is (not expected_failure)
    if expected_failure:
        assert result.fatal is (not rented)
    if enforce_cc and not enforce:  # the enforced finding leads; identity observations stay in what
        assert result.event.reason_code == Msg.CC_VBIOS_BELOW_MINIMUM.reason
        assert result.event.what_we_saw["findings"] == (["identity_changed"] if identity_finding else [])
    scored = _scorable(ctx.model_copy(update=result.updates))
    assert calculate_scores(scored, rented=rented)[0] == (0.0 if expected_failure else 1.0)


@pytest.mark.asyncio
async def test_cc_vbios_at_minimum_passes_under_its_flag(context_factory):
    ca = FakeCa()
    ok = await _run(
        _cc_b200_ctx(context_factory, ca, "97.00.E4.00.2D"),
        ca,
        enforce=False,
        enforce_cc_vbios=True,
    )
    assert (
        ok.passed is True
        and set(ok.updates)
        <= {"gpu_anchor_holders_seen", "gpu_attested_identities", "gpu_claimed_identities", "gpu_identity_pins", "state"}
        and "cc_vbios" not in ok.event.what_we_saw
    )


# --- a new GPU set is anchored only on an identity that can be real, in shadow too


FILLER = "GPU-11111111-1111-1111-1111-111111111111"
OLD = "GPU-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
NEW = "GPU-5d6e7f80-9a1b-4c2d-8e3f-4a5b6c7d8e9f"


def _reanchoring(ctx, **update):
    return ctx.model_copy(update={"gpu_reanchor": True, **update})


async def _shadow_cycle(context_factory, ca, gpu_uuid, serial, redis=None, *, reanchor=True, executor=None, anchor=False):
    ctx = _ctx(context_factory, ca, lambda n: [_hw(gpu_uuid, serial=serial)], gpus=(gpu_uuid,), redis=redis)
    update = {"executor": executor} if executor else {}
    ctx = _reanchoring(ctx, **update) if reanchor else ctx.model_copy(update=update)
    return ctx, await _run(ctx, ca, enforce=False, anchor=anchor)


def _refused(result):
    return (
        result.passed is False
        and result.event.reason_code == Msg.REANCHOR_REFUSED.reason
        and result.updates["gpu_reanchor"] is False
        and result.updates["gpu_attestation_identity_passed"] is False
        and result.updates["gpu_set_refused"] is True
    )


@pytest.mark.asyncio
async def test_a_filler_uuid_is_refused_in_shadow(context_factory):
    _, result = await _shadow_cycle(context_factory, FakeCa(), FILLER, "1650000000001")
    assert _refused(result)
    assert result.event.what_we_saw["refused"]["placeholder_uuids"] == [FILLER]


@pytest.mark.asyncio
@pytest.mark.parametrize("anchor", ["", FILLER, "other-node"])
@pytest.mark.parametrize("enforce", [False, True])
async def test_a_filler_uuid_keeps_its_score_without_a_reanchor(context_factory, anchor, enforce):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(FILLER)], gpus=(FILLER,))
    if anchor == "other-node":
        await _anchored(ctx.services.redis, FILLER, executor="executor-456")
    elif anchor:
        await _anchored(ctx.services.redis, FILLER)

    result = await _run(ctx, ca, enforce)

    assert result.passed
    assert calculate_scores(_scorable(ctx.model_copy(update=result.updates)), rented=False)[0] > 0


@pytest.mark.asyncio
async def test_a_first_anchor_with_a_filler_holds_only_the_real_card(context_factory):
    ca = FakeCa()
    service = _service()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(NEW), _hw(FILLER)], gpus=(NEW, FILLER), redis=service)

    result = await _run(ctx, ca, enforce=True)
    assert "gpu_anchor_holders_seen" in result.updates
    await _anchor_write(ctx, result)

    assert await service.redis.get(gpu_anchor_holder_key(NEW)) == b"miner-hotkey:executor-123"
    assert await service.redis.get(gpu_anchor_holder_key(FILLER)) is None
    assert await service.redis.get(f"gpu_identity:hw:{NEW.lower()}")
    assert await service.redis.get(f"gpu_identity:hw:{FILLER.lower()}") is None


def _cleared_with_finding(result, finding):
    """A finding NVML alone reports (the host can fake it) is no refusal outside enforcement: the set may be anchored,
    and nothing it read is pinned."""
    return (
        result.passed is True
        and result.event.reason_code != Msg.REANCHOR_REFUSED.reason
        and result.updates.get("gpu_reanchor_identity_cleared") is True
        and finding in result.event.what_we_saw["findings"]
    )


HOUR, DAY = 3600, 24 * 3600


async def _anchored(
    redis,
    gpu_uuid,
    executor="executor-123",
    hotkey="miner-hotkey",
    passed_ago=0.0,
    anchored_at=None,
    attested=None,
):
    """`gpu_uuid` held by that node's anchor (its record anchors it, set at `anchored_at`, and the GPU anchor index
    names it; hotkey None: a record from before the per-hotkey key), its identity check last passed `passed_ago`
    seconds ago (None: no pass mark left, i.e. none within the release time), attesting the card with identity
    `attested` under the UUID when given."""
    import time

    holder = f"{hotkey}:{executor}" if hotkey else executor
    redis.store["gpu_anchor:holders_built"] = "1"
    for key in {
        gpu_uuid,
        gpu_uuid.lower(),
    }:  # the index key in the listed and in the lower-case spelling
        await redis.set(f"gpu_anchor:holder:{key}", holder)
    record = json.loads(await redis.hget("verified_job_counts", holder) or "{}")
    cards = {*filter(None, record.get("uuids", "").split(",")), gpu_uuid}
    record = {**record, "uuids": ",".join(sorted(cards)), **({"anchored_at": anchored_at} if anchored_at else {})}
    await redis.hset("verified_job_counts", holder, json.dumps(record))
    if passed_ago is None:
        await redis.delete(f"gpu_identity:pass:{holder}")
    else:
        await redis.set(f"gpu_identity:pass:{holder}", str(time.time() - passed_ago))
    if attested:
        await redis.set(f"gpu_identity:attested:{holder}", json.dumps({gpu_uuid.lower(): [attested, 4102444800]}))


def _identity(ca, card):
    """The identity NVIDIA's chain gives `card`, as the check derives it."""
    nonce = b"\x00" * 32
    return verify_gpu_evidence(card.pem, _report(card, nonce), nonce, ca.root)["identity"]


def _node_b(ctx):
    return ctx.executor.model_copy(update={"uuid": "executor-456", "address": "node-b.test"})


async def _claim(
    context_factory, ca, gpu_uuid, redis, *, reanchor=True, hotkey="miner-hotkey", enforce=False, card=None
):
    """Node B (executor-456, under `hotkey`) lists `gpu_uuid`: a re-anchor, or a first anchor (no anchor yet). With
    `card`, B attests that card under the UUID; else it attests nothing."""
    rows_for = (lambda n: [_row(gpu_uuid, card, n)]) if card else (lambda n: [_hw(gpu_uuid, serial="1650000000002")])
    ctx = _ctx(context_factory, ca, rows_for, gpus=(gpu_uuid,), redis=redis)
    ctx = ctx.model_copy(update={"executor": _node_b(ctx), "miner_hotkey": hotkey, "gpu_reanchor": reanchor})
    return await _run(ctx, ca, enforce=enforce)


@pytest.mark.asyncio
async def test_a_reanchor_onto_a_gpu_another_nodes_anchor_holds_is_refused_but_its_holder_is_not(context_factory):
    ca = FakeCa()
    holder, first = await _shadow_cycle(context_factory, ca, NEW, "1650000000002", reanchor=False)
    assert first.passed is True
    await _anchored(holder.services.redis, NEW)
    copied = await _claim(context_factory, ca, NEW, holder.services.redis, enforce=True)
    assert _refused(copied)
    assert copied.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]
    assert "executor-123" not in json.dumps(copied.event.what_we_saw)  # the other node's id stays in the log
    # a node copying the GPU never knocks out the node that holds it: its own cycles go on as before
    _, again = await _shadow_cycle(context_factory, ca, NEW, "1650000000002", holder.services.redis, reanchor=False)
    assert again.passed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_a_refused_claim_on_a_held_card_writes_no_identity_pins(context_factory, enforce):
    ca = FakeCa()
    redis = build_services().redis
    card = ca.card()
    await _anchored(redis, NEW, attested=_identity(ca, card))
    copied = await _claim(context_factory, ca, NEW, redis, enforce=enforce, card=card)
    if enforce:
        assert copied.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]
    pins = [k for k in redis.store if k.startswith(("gpu_identity:uuid:", "gpu_identity:id:"))]
    assert pins == []  # in shadow too, the claimant cannot pin its attestation onto the card another node holds


def _released(result):
    seen = result.updates.get("gpu_anchor_holders_seen", {})
    return result.passed is True and NEW.lower() in {u.lower() for u in seen}


def _shadowed(result):
    """Shadow: the refusal a held card would make is logged, the check passes and hands its holders on, and the set's
    specs are withheld (gpu_set_refused) as in enforcement."""
    return (
        _released(result)
        and result.event.what_we_saw.get("card_hold_shadow") == [NEW]
        and result.updates.get("gpu_set_refused") is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("reanchor", [True, False], ids=["reanchor", "first-anchor"])
@pytest.mark.parametrize(
    ("hotkey", "passed_ago", "attested", "released"),
    [
        # a holder rebooting inside the release time: its pass mark is still there, so the card stays held
        ("other-hotkey", 70 * 60, "same", False),
        # under another hotkey a listed UUID alone holds nothing: only a card the holder's last pass attested
        ("other-hotkey", 70 * 60, None, True),
        # nor does the UUID attested on another physical card: the host picks which UUID it shows with a card
        ("other-hotkey", 70 * 60, "other", True),
        # nor against a claimant that attests no card under the UUID: no identity to compare
        ("other-hotkey", 70 * 60, "claim-unattested", True),
        ("miner-hotkey", 10 * 60, None, False),
        ("miner-hotkey", 70 * 60, None, False),  # the holder's own hotkey has no shorter timer
        ("other-hotkey", None, "same", True),  # the pass mark ran out (GPU_HOLDER_RELEASE_SECONDS)
        ("miner-hotkey", None, None, True),
    ],
    ids=[
        "other-70m",
        "other-unattested",
        "other-card",
        "other-claim-unattested",
        "same-10m",
        "same-70m",
        "other-lapsed",
        "same-lapsed",
    ],
)
async def test_a_card_is_held_while_its_holders_pass_mark_lasts_and_released_once_it_runs_out(
    context_factory, enforce, reanchor, hotkey, passed_ago, attested, released
):
    ca = FakeCa()
    card = ca.card()
    redis = build_services().redis
    proof = {
        "same": _identity(ca, card),
        "claim-unattested": _identity(ca, card),
        "other": _identity(ca, ca.card()),
        None: None,
    }[attested]
    await _anchored(redis, NEW, hotkey=hotkey, passed_ago=passed_ago, attested=proof)
    result = await _claim(
        context_factory,
        ca,
        NEW,
        redis,
        reanchor=reanchor,
        enforce=enforce,
        card=None if attested == "claim-unattested" else card,  # NVML only: B attests nothing
    )
    if released:
        assert _released(result) and "card_hold_shadow" not in result.event.what_we_saw
        assert "gpu_set_refused" not in result.updates
    else:
        assert _refused(result) if enforce else _shadowed(result)


@pytest.mark.asyncio
async def test_the_pass_mark_and_attested_cards_are_written_only_by_the_passing_anchor_write(context_factory):
    from neurons.validators.src.services.redis_service import GPU_HOLDER_RELEASE_SECONDS

    ca = FakeCa()
    card = ca.card()
    service = _service()
    ctx = _ctx(
        context_factory, ca, lambda n: [_row(NEW, card, n), _hw(OLD, serial="1650000000002")], gpus=(NEW, OLD),
        redis=service,
    )
    result = await _run(ctx, ca, enforce=False)
    assert result.passed is True
    redis = service.redis
    # the check alone renews no hold: a cycle HardwareIdentityCheck (or any later check) fails renews none
    assert await redis.get("gpu_identity:pass:miner-hotkey:executor-123") is None
    assert await redis.get("gpu_identity:attested:miner-hotkey:executor-123") is None
    await _anchor_write(ctx, result)
    assert 0 < await redis.ttl("gpu_identity:pass:miner-hotkey:executor-123") <= GPU_HOLDER_RELEASE_SECONDS
    assert 0 < await redis.ttl("gpu_identity:attested:miner-hotkey:executor-123") <= GPU_HOLDER_RELEASE_SECONDS
    # only the card NVIDIA's chain verified: the NVML-only one holds nothing against another hotkey
    attested = {u: e[0] for u, e in json.loads(await redis.get("gpu_identity:attested:miner-hotkey:executor-123")).items()}
    assert attested == {NEW.lower(): _identity(ca, card)}
    assert result.updates["gpu_attested_identities"] == attested


@pytest.mark.asyncio
async def test_a_cycle_that_cannot_attest_an_anchored_card_keeps_that_cards_last_proof(context_factory):
    ca = FakeCa()
    a, b = ca.card(), ca.card()
    gpus = ("GPU-a", "GPU-b")
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", a, n), _row("GPU-b", b, n)], gpus=gpus, redis=_service())
    assert (await _run(ctx, ca, enforce=False, anchor=True)).passed is True
    redis = ctx.services.redis.redis
    key = "gpu_identity:attested:miner-hotkey:executor-123"
    before = json.loads(await redis.get(key))
    # the next cycle GPU-b answers NVML only: shadow mode passes it, and its last proof stays with its own expiry
    ctx = _ctx(context_factory, ca, lambda n: [_row("GPU-a", a, n), _hw("GPU-b")], gpus=gpus, redis=ctx.services.redis)
    assert (await _run(ctx, ca, enforce=False, anchor=True)).passed is True
    assert json.loads(await redis.get(key))["gpu-b"] == before["gpu-b"]


def test_the_release_time_outlasts_an_active_holders_longest_gap_between_passes_and_no_more():
    from neurons.validators.src.services.const import MAX_ROLLOUT_GRACE_CYCLES, SECONDS_PER_BLOCK
    from neurons.validators.src.services.redis_service import GPU_HOLDER_RELEASE_SECONDS

    from core.config import settings

    window = settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK
    # a rollout withholds up to MAX_ROLLOUT_GRACE_CYCLES cycles, and a pass can land at either end of a cycle
    assert GPU_HOLDER_RELEASE_SECONDS > (MAX_ROLLOUT_GRACE_CYCLES + 2) * window
    # an offline holder is released within that, not days later
    assert GPU_HOLDER_RELEASE_SECONDS <= (MAX_ROLLOUT_GRACE_CYCLES + 3) * window


@pytest.mark.asyncio
async def test_two_held_nodes_swapping_cards_are_both_refused_and_stay_refused(context_factory):
    ca = FakeCa()
    card_a, card_b = ca.card(), ca.card()
    redis = build_services().redis
    await _anchored(redis, OLD, hotkey="hotkey-a", passed_ago=0, attested=_identity(ca, card_a))
    await _anchored(redis, NEW, executor="executor-456", hotkey="hotkey-b", passed_ago=0, attested=_identity(ca, card_b))
    for _ in range(2):
        # each node now attests the other's proven card under the other's UUID
        a = _ctx(context_factory, ca, lambda n: [_row(NEW, card_b, n)], gpus=(NEW,), redis=redis)
        ra = await _run(_reanchoring(a, miner_hotkey="hotkey-a"), ca, enforce=True)
        b = _ctx(context_factory, ca, lambda n: [_row(OLD, card_a, n)], gpus=(OLD,), redis=redis)
        rb = await _run(_reanchoring(b, executor=_node_b(b), miner_hotkey="hotkey-b"), ca, enforce=True)
        assert _refused(ra) and _refused(rb)
        # refused nodes refresh no pass, but each stays the holder of its own anchored card for the release time
        await _anchored(redis, OLD, hotkey="hotkey-a", passed_ago=2 * HOUR)
        await _anchored(redis, NEW, executor="executor-456", hotkey="hotkey-b", passed_ago=2 * HOUR)


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("reanchor", [True, False], ids=["reanchor", "first-anchor"])
async def test_an_unreadable_record_refuses_the_claim_and_the_next_read_clears_it(context_factory, enforce, reanchor):
    redis = build_services().redis
    await _anchored(redis, NEW, hotkey="other-hotkey")
    mget = redis.mget

    async def down(keys):
        raise ConnectionError("redis down")

    redis.mget = down
    refused = await _claim(context_factory, FakeCa(), OLD, redis, reanchor=reanchor, enforce=enforce)
    assert _refused(refused) and refused.event.what_we_saw["identity_unread"] is True
    redis.mget = mget
    again = await _claim(context_factory, FakeCa(), OLD, redis, reanchor=reanchor, enforce=enforce)
    assert again.passed is True


@pytest.mark.asyncio
async def test_a_node_already_anchored_keeps_passing_while_its_record_is_unreadable(context_factory):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(OLD, serial="1650000000001")], gpus=(OLD,), redis=None)
    ctx.services.redis.failing = True
    result = await _run(ctx.model_copy(update={"verified": {"uuids": OLD}}), ca, enforce=True)
    assert result.passed is True and "gpu_reanchor_identity_cleared" not in result.updates


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "previous,serial,capacity,finding",
    [
        (OLD, "1650000000002", 81559, "serial_moved"),
        (NEW, "1650000000003", 81559, "hardware_changed_under_uuid"),
        (NEW, "1650000000002", 40960, "hardware_changed_under_uuid"),
    ],
)
async def test_a_reanchor_onto_a_uuid_seen_before_as_other_hardware_is_refused_only_under_enforcement(
    context_factory, previous, serial, capacity, finding
):
    ca = FakeCa()
    ctx, first = await _shadow_cycle(context_factory, ca, previous, "1650000000002", _service(), reanchor=False, anchor=True)
    assert first.passed is True
    details = [{"uuid": NEW, "name": "H100", "capacity": capacity}]
    again = _ctx(context_factory, ca, lambda n: [_hw(NEW, serial)], gpus=(NEW,), redis=ctx.services.redis, details=details)

    result = await _run(_reanchoring(again), ca, enforce=False)
    enforced = await _run(_reanchoring(again), ca, enforce=True)

    assert _cleared_with_finding(result, finding)
    assert enforced.passed is False and "gpu_reanchor_identity_cleared" not in enforced.updates


@pytest.mark.asyncio
async def test_a_reanchor_onto_a_uuid_that_attests_as_another_card_is_refused(context_factory):
    ca = FakeCa()
    first, second = ca.card(), ca.card()
    ctx = _ctx(context_factory, ca, lambda n: [_row(NEW, first, n)], gpus=(NEW,), redis=_service())
    assert (await _run(ctx, ca, enforce=False, anchor=True)).passed is True
    ctx = _ctx(context_factory, ca, lambda n: [_row(NEW, second, n)], gpus=(NEW,), redis=ctx.services.redis)
    result = await _run(_reanchoring(ctx), ca, enforce=False)
    assert _refused(result) and "identity_changed" in result.event.what_we_saw["findings"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_uuid",
    [
        "11111111-1111-1111-1111-111111111111",
        " GPU-11111111-1111-1111-1111-111111111111",
        "GPU-11111111-1111-1111-1111-111111111111 ",
        "GPU-11111111111111111111111111111111",
        "MIG-11111111-1111-1111-1111-111111111111",
        "MIG-GPU-ffffffff-ffff-ffff-ffff-ffffffffffff/1/0",
        "GPU-1111 1111-1111-1111-1111-111111111111",
        "GPU-MIG-11111111-1111-1111-1111-111111111111",
    ],
)
async def test_a_filler_uuid_in_any_form_is_refused(context_factory, gpu_uuid):
    _, result = await _shadow_cycle(context_factory, FakeCa(), gpu_uuid, "1650000000001")
    assert _refused(result)
    assert result.event.what_we_saw["refused"]["placeholder_uuids"] == [gpu_uuid]


@pytest.mark.asyncio
async def test_a_vm_restart_onto_other_real_cards_still_reanchors(context_factory):
    ca = FakeCa()
    ctx, first = await _shadow_cycle(context_factory, ca, OLD, "1650000000001", reanchor=False)
    assert first.passed is True
    await _anchored(ctx.services.redis, OLD)
    ctx, result = await _shadow_cycle(context_factory, ca, NEW, "1650000000009", ctx.services.redis)
    assert result.passed is True
    assert "gpu_reanchor" not in result.updates and result.updates["gpu_reanchor_identity_cleared"] is True
    assert result.updates["gpu_anchor_holders_seen"] == {NEW.lower(): None}


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize(
    "blank",
    [
        "", " [N/A] ", "n/a", " [n/a]", "not supported", "0000000000000", "00000000", "none", "Unknown", "N / A",
        "[Not Supported]", "Not Available", "N/A N/A",
    ],
)
async def test_blank_serials_on_two_nodes_never_match(context_factory, enforce, blank):
    ca = FakeCa()
    first = _ctx(context_factory, ca, lambda n: [_hw(OLD, serial=blank)], gpus=(OLD,))
    assert (await _run(first, ca, enforce=enforce)).passed is True
    other = first.executor.model_copy(update={"uuid": "executor-456", "address": "node-b.test"})
    ctx = _ctx(context_factory, ca, lambda n: [_hw(NEW, serial=blank)], gpus=(NEW,), redis=first.services.redis)
    result = await _run(_reanchoring(ctx, executor=other), ca, enforce=enforce)
    assert result.passed is True
    assert result.event.what_we_saw["moved"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
async def test_a_refused_reanchor_scores_zero_and_keeps_a_rental_running(context_factory, rented):
    ctx = _ctx(context_factory, FakeCa(), lambda n: [_hw(FILLER)], gpus=(FILLER,), rented=rented)
    result = await _run(_reanchoring(ctx), FakeCa(), enforce=False)
    assert _refused(result) and result.fatal is (not rented)
    assert calculate_scores(_scorable(ctx.model_copy(update=result.updates)), rented=rented)[0] == 0.0


# --- a node is its whole verified record (hotkey and executor id): an executor id alone is node-reported


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("reanchor", [True, False], ids=["reanchor", "first-anchor"])
async def test_the_same_executor_id_under_another_hotkey_is_another_node_its_holder_refuses(
    context_factory, enforce, reanchor
):
    ca = FakeCa()
    card = ca.card()
    redis = build_services().redis
    await _anchored(redis, NEW, executor="executor-456", hotkey="other-hotkey", passed_ago=0, attested=_identity(ca, card))
    result = await _claim(
        context_factory, ca, NEW, redis, reanchor=reanchor, hotkey="second-hotkey", enforce=enforce, card=card
    )
    if not enforce:
        assert _shadowed(result)
        return
    assert _refused(result) and "gpu_anchor_holders_seen" not in result.updates
    assert result.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]


@pytest.mark.asyncio
@pytest.mark.parametrize("reanchor", [True, False], ids=["reanchor", "first-anchor"])
async def test_a_holder_from_before_the_per_hotkey_key_holds_no_card_against_another_hotkey(context_factory, reanchor):
    from services.redis_service import VERIFIED_JOB_COUNT_KEY

    from tests.test_verified_job_anchor_record import _redis_service

    ca = FakeCa()
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, "executor-456", json.dumps({"count": 5, "uuids": NEW}))
    await service.backfill_gpu_anchor_holders()
    # another hotkey reporting the same executor id: a bare record holds no card
    other = await _claim(context_factory, ca, NEW, service, reanchor=reanchor, hotkey="any-hotkey")
    assert other.passed is True and not _refused(other)
    # a write that never read the bare holder this cycle still does not take its entry
    await service.set_verified_job_info("any-hotkey", "executor-456", uuids=NEW, holders_seen={})
    assert await service.redis.get(f"gpu_anchor:holder:{NEW.lower()}") == b"executor-456"
    # the hotkey the backend lists for it: the record and its index entries move to it, and it passes
    record = await service.get_verified_job_info("owner-hotkey", "executor-456", listed_owner_hotkey="owner-hotkey")
    assert await service.redis.get(f"gpu_anchor:holder:{NEW.lower()}") == b"owner-hotkey:executor-456"
    owner = _ctx(context_factory, ca, lambda n: [_hw(NEW, serial="1650000000002")], gpus=(NEW,), redis=service)
    owner = owner.model_copy(update={"executor": _node_b(owner), "miner_hotkey": "owner-hotkey", "verified": record})
    assert (await _run(owner, ca, enforce=True)).passed is True


# --- the node's own current anchor is never a claim, whoever the index names for its cards


async def _judge(ctx, ca, enforce=False):
    from neurons.validators.src.services.task.checks.gpu_attestation_identity import new_cards_withheld

    with patch(f"{MODULE}.settings") as s, patch(f"{MODULE}.nvidia_root", return_value=ca.root):
        s.DRY_RUN = False
        s.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED = enforce
        s.CC_VBIOS_MINIMUMS = MINIMUMS
        s.CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED = False
        return await new_cards_withheld(ctx)


@pytest.mark.asyncio
async def test_a_card_the_index_build_gave_to_another_record_never_holds_back_the_node_that_anchors_it(
    context_factory,
):
    ca = FakeCa()
    redis = build_services().redis
    await _anchored(redis, NEW, executor="executor-999", hotkey="other-hotkey", passed_ago=0)
    await redis.hset("verified_job_counts", "miner-hotkey:executor-123", json.dumps({"uuids": NEW}))
    ctx = _ctx(
        context_factory, ca, lambda n: [_hw(NEW, serial="1650000000002")], gpus=(NEW,), redis=redis
    )
    ctx = ctx.model_copy(update={"verified": {"uuids": NEW}})
    assert (await _run(ctx, ca, enforce=True)).passed is True
    assert await _judge(ctx, ca) is None


# --- an index entry whose record no longer anchors the card holds nothing


@pytest.mark.asyncio
async def test_an_index_entry_whose_record_moved_off_the_card_holds_nothing(context_factory):
    redis = build_services().redis
    await _anchored(redis, NEW, executor="executor-999", hotkey="other-hotkey", passed_ago=0)
    # that record re-anchored onto another card after its entry for NEW was written
    await redis.hset("verified_job_counts", "other-hotkey:executor-999", json.dumps({"uuids": OLD}))
    claim = await _claim(context_factory, FakeCa(), NEW, redis, hotkey="second-hotkey")
    assert claim.passed is True and claim.updates["gpu_anchor_holders_seen"] == {NEW.lower(): "other-hotkey:executor-999"}


@pytest.mark.asyncio
async def test_an_index_build_from_records_read_before_a_move_leaves_the_card_free_for_the_next_node(context_factory):
    import time
    from unittest.mock import AsyncMock

    from services.redis_service import VERIFIED_JOB_COUNT_KEY

    from tests.test_verified_job_anchor_record import _redis_service

    ca = FakeCa()
    service = _redis_service()
    await service.set_verified_job_info("hk", "exec-h", uuids=NEW, holders_seen={})
    snapshot = await service.redis.hgetall(VERIFIED_JOB_COUNT_KEY)
    record = await service.get_verified_job_info("hk", "exec-h")
    await service.set_verified_job_info(
        "hk", "exec-h", prev_info={**record, "uuids": ""}, uuids=OLD, holders_seen={OLD.lower(): None}
    )
    real = service.redis.hgetall
    service.redis.hgetall = AsyncMock(return_value=snapshot)  # the build read the records before the move
    await service.backfill_gpu_anchor_holders()
    service.redis.hgetall = real
    await service.redis.set("gpu_identity:pass:hk:exec-h", str(time.time()))  # its node keeps passing
    claim = await _claim(context_factory, ca, NEW, service, reanchor=False, hotkey="hk2", enforce=True)
    assert claim.passed is True
    await service.set_verified_job_info(
        "hk2", "executor-456", uuids=NEW, holders_seen=claim.updates["gpu_anchor_holders_seen"]
    )
    assert await service.redis.get(f"gpu_anchor:holder:{NEW.lower()}") == b"hk2:executor-456"


# --- a rename of the whole set in the same slots is cleared only by the recording check, which a withheld cycle
# --- never reaches, and never refuses an anchor: it alone never withholds the cards


@pytest.mark.asyncio
async def test_a_whole_set_renamed_in_the_same_slots_is_not_withheld_cycle_after_cycle(context_factory):
    ca = FakeCa()
    first = [_hw("GPU-a", pci=A_SLOTS[0]), _hw("GPU-b", pci=A_SLOTS[1])]
    ctx = _ctx(context_factory, ca, lambda n: first, gpus=("GPU-a", "GPU-b"))
    assert (await _run(ctx, ca, enforce=True)).passed is True  # pins the host's slots
    renamed = [_hw("GPU-y", pci=A_SLOTS[0]), _hw("GPU-z", pci=A_SLOTS[1])]
    for _ in range(3):
        cycle = _ctx(context_factory, ca, lambda n: renamed, gpus=("GPU-y", "GPU-z"), redis=ctx.services.redis)
        assert not await _judge(cycle, ca, enforce=True)


# --- the move-carrying checks judge the new cards once per cycle, within the task's time


@pytest.mark.asyncio
async def test_the_new_cards_are_judged_once_per_cycle(context_factory):
    ca = FakeCa()
    reads = []
    ctx = _ctx(context_factory, ca, lambda n: reads.append(n) or [_hw(FILLER)], gpus=(FILLER,))
    assert await _judge(ctx, ca) == "cards_withheld"
    # the later checks of the cycle get the cycle's context copied with their updates: the verdict is kept
    assert await _judge(ctx.model_copy(update={"gpu_reanchor": True}), ca) == "cards_withheld"
    assert await _judge(ctx.model_copy(update={"rented": True}), ca) == "cards_withheld"
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_a_judgement_that_would_pass_the_task_deadline_withholds_the_cards(context_factory):
    import asyncio
    import time

    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(NEW, serial="1650000000002")], gpus=(NEW,))

    async def hangs(cmd, *args, **kwargs):
        await asyncio.sleep(3600)

    # just past the reserve kept for the pod move's own kernel read and the report
    ctx = ctx.model_copy(update={"ssh": SimpleNamespace(run=hangs), "deadline_monotonic": time.monotonic() + 61.5})
    started = time.monotonic()
    assert await _judge(ctx, ca) == "identity_unread"
    assert time.monotonic() - started < 5  # cut at the budget, long before the task deadline cancels the cycle


@pytest.fixture(params=[
    ConnectionError(), TimeoutError(), "", ATTEST_MARKER, ATTEST_MARKER + "{", ATTEST_MARKER + "{}",
    ATTEST_MARKER + "[1]", ATTEST_MARKER + "[]", ATTEST_MARKER + json.dumps([{"uuid": NEW}]),
    ATTEST_MARKER + json.dumps([{"uuid": [NEW]}]),
])
def failed_attestation(request):
    answer = request.param
    run = AsyncMock(return_value=SimpleNamespace(exit_status=0, stdout=answer))
    if isinstance(answer, Exception):
        run.side_effect = answer
    return SimpleNamespace(run=run)


@pytest.mark.asyncio
async def test_new_cards_whose_attestation_read_failed_are_not_cleared(context_factory, failed_attestation):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [], gpus=(NEW,)).model_copy(update={"ssh": failed_attestation})

    assert await _judge(ctx, ca) == "identity_unread"


@pytest.mark.asyncio
@pytest.mark.parametrize("anchor,reanchor", [("", False), (NEW, False), (OLD, True)])
@pytest.mark.parametrize("enforce", [False, True])
async def test_a_reanchor_whose_attestation_read_failed_does_not_clear_the_new_cards(
    context_factory, anchor, reanchor, enforce, failed_attestation
):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [], gpus=(NEW,))
    ctx = ctx.model_copy(update={"verified": {"uuids": anchor}, "gpu_reanchor": reanchor, "ssh": failed_attestation})
    await ctx.services.redis.hset("verified_job_counts", "miner-hotkey:executor-123", json.dumps(ctx.verified))

    result = await _run(ctx, ca, enforce)

    assert result.event.what_we_saw["identity_unread"] is True
    assert not result.updates.keys() & {
        "gpu_anchor_holders_seen", "gpu_attested_identities", "gpu_claimed_identities",
        "gpu_identity_pins", "gpu_reanchor_identity_cleared",
    }


@pytest.mark.asyncio
async def test_dry_run_leaves_the_anchor_index_unbuilt(context_factory):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(NEW)], gpus=(NEW,))
    ctx = ctx.model_copy(update={"verified": {"uuids": NEW}})

    with patch(f"{MODULE}.settings.DRY_RUN", True):
        await GpuAttestationIdentityCheck().run(ctx)

    assert ctx.services.redis.store == {}


@pytest.mark.asyncio
async def test_a_node_keeping_its_anchor_passes_while_the_index_is_being_built(context_factory):
    ca = FakeCa()
    ctx = _ctx(context_factory, ca, lambda n: [_hw(NEW)], gpus=(NEW,))
    ctx.services.redis.store["gpu_anchor:holders_built"] = "building"

    result = await _run(ctx.model_copy(update={"verified": {"uuids": NEW}}), ca, enforce=True)

    assert result.passed and result.event.what_we_saw["identity_unread"]
    assert "gpu_anchor_holders_seen" not in result.updates


# --- a claim is cleared only on a complete anchor index


@pytest.mark.asyncio
@pytest.mark.parametrize("reanchor", [True, False], ids=["reanchor", "first-anchor"])
async def test_no_claim_is_cleared_while_the_anchor_index_is_still_being_built(context_factory, reanchor):
    from services.redis_service import ReadChanged

    redis = build_services().redis
    redis.store["gpu_anchor:holders_built"] = "building"  # another validator task is building it
    # a validator-side state, not the node's: the cycle's verdict is withheld (VALIDATOR_REDIS_UNAVAILABLE), never
    # scored as a refusal
    with pytest.raises(ReadChanged, match="being built"):
        await _claim(context_factory, FakeCa(), NEW, redis, reanchor=reanchor)
    ctx = _ctx(context_factory, FakeCa(), lambda n: [_hw(NEW, serial="1650000000002")], gpus=(NEW,), redis=redis)
    assert await _judge(ctx, FakeCa()) == "identity_unread"
    redis.store["gpu_anchor:holders_built"] = "1"
    assert (await _claim(context_factory, FakeCa(), NEW, redis, reanchor=reanchor)).passed is True


# --- only a passing verdict renews a holder's release clock


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["identity", "cc_vbios"])
async def test_failed_verdicts_never_renew_the_holders_pass_mark(context_factory, failure):
    ca = FakeCa()
    ctx = _cc_b200_ctx(context_factory, ca, "97.00.C5.00.2D")
    redis = ctx.services.redis
    for gpu_uuid in ("GPU-a", "GPU-b"):
        await _anchored(redis, gpu_uuid, passed_ago=13 * DAY)
    before = await redis.get("gpu_identity:pass:miner-hotkey:executor-123")
    await redis.set("gpu_identity:uuid:GPU-a", "another-card")  # identity_changed
    ctx = ctx.model_copy(update={"verified": {"uuids": "GPU-a,GPU-b"}})
    for _ in range(2):
        assert (await _run(ctx, ca, failure == "identity", enforce_cc_vbios=failure == "cc_vbios")).passed is False
    assert await redis.get("gpu_identity:pass:miner-hotkey:executor-123") == before
