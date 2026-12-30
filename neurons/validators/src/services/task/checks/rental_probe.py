from __future__ import annotations

import asyncio
import logging
import re
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import asyncssh
from core.docker_utils import DockerCommand, reports_missing_container
from datura.rental_egress import RULES_MISSING_STEP_DETAIL
from payload_models.payloads import (
    ContainerCreated,
    ContainerCreateRequest,
    ContainerDeleted,
    ContainerDeleteRequest,
    FailedContainerRequest,
    PayloadPortMapping,
)

from core.config import settings
from core.nvidia_driver import (
    branch_floor_hold_started,
    driver_below_listing_minimum,
    driver_below_minimum,
    parse_driver_version,
)
from core.utils import _m, get_extra_info
from services.container_cleanup import retained_volume_pod_ids
from services.node_check_locks import NodeOfMiner
from services.nvidia_devices import PROC_GPU_INFO_CMD, _parse_uuid_minor_csv
from services.redis_service import (
    RENTAL_PROBE_FAILED_PREFIX,
    RENTAL_PROBE_OK_PREFIX,
    RENTAL_PROBE_PODS_PREFIX,
    create_started_at_key,
)

from ...const import MIN_POD_PORT_COUNT, POD_CONTAINER_PREFIX
from ...node_host import node_ssh_connect, open_public_connection
from ..availability import APPLIES_WHEN_FREE, availability_errors, failed_check_event
from ..messages import NO_OUTBOUND_INTERNET_REMEDIATION, NO_TASK_TIME_REASONS, OutboundInternetMessages
from ..messages import RentalProbeMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context, updates_with_clear_verified_job_evidence
from .outbound_internet import EGRESS_PROBE_SCRIPT, parse_egress_probe
from .rental_owner import rental_of_this_node
from .rented_mid_cycle import renter_pod_created_since_cycle_start
from .ssh_identification import SSH_ID_LINE_MAX, is_ssh2_identification, read_ssh_identification
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# The steps a renter's first minute on a node goes through, in the order the probe runs them. The
# step that fails is what the portal shows the provider (`failed_step` in what_we_saw).
STEP_CONTAINER_START = "container_start"
STEP_SSHD_LISTEN = "sshd_listen"
STEP_SSH_LOGIN = "ssh_login"
STEP_GPU_COUNT = "gpu_count"
# the renter's `pip install`: resolve and fetch pypi.org from inside the container (NO_OUTBOUND_INTERNET)
STEP_EGRESS = "egress"
STEP_TEARDOWN = "teardown"

# create_container's failure_step values that fail before the validator has talked to the host over
# SSH. A failure there is the validator's (its Redis, its key, the attestation verifier, its own
# route to the host at `ssh_connect`), so the probe reaches no verdict about the node instead of
# penalising it. `cancelled_by_delete` is not positional: a delete_container for the same pod id cut
# the create short and removed the container itself.
_CREATE_STEPS_BEFORE_THE_HOST = frozenset(
    {
        "start",
        "prepare_request",
        "port_mapping",
        "validate_request",
        "pending_pod",
        "ssh_key_import",
        "attestation",
        "build_input_empty",
        "cancelled_by_delete",
        # renters got pods on the nodes whose probe create failed here on 21 Oct
        "ssh_connect",
    }
)
# docker_service.REGISTRY_ACCESS_UNCONFIRMED_STEP (a literal: docker_service imports this package). The image
# registry did not answer the digest ask (rate limit, outage, refusal): a third party's outcome, never the node's.
_REGISTRY_ACCESS_UNCONFIRMED_STEP = "registry_access_unconfirmed"

# create_container refusals whose verdict on the node is another check's, by (failure_step, step_detail): rules
# read back missing only stop new rentals until a later cycle reads them back, so the probe reaches no verdict.
# Any other failure at the same step (the rental network itself refused) stays the node's.
_CREATE_REFUSALS_JUDGED_ELSEWHERE = frozenset(
    {("rental_egress", RULES_MISSING_STEP_DETAIL), ("docker_run", RULES_MISSING_STEP_DETAIL)}
)

# What the provider is told for each failed step, in plain words. The mapped port is filled in.
_REMEDIATION_BY_STEP: dict[str, str] = {
    STEP_CONTAINER_START: (
        "The validator could not start a renter container on this node (create step: {create_step}). "
        "Check that Docker and the NVIDIA container runtime start a GPU container by hand, that the "
        "default renter image is present, that the executor's port range is free, and that sshd, the "
        "network and dockerd stay up so the validator's Docker connection over SSH does not drop."
    ),
    STEP_SSHD_LISTEN: (
        "The container started but sshd did not answer on port {port} within {deadline} s. "
        "Check that sshd starts inside the container (`docker logs <container>`), then the host "
        "firewall and Docker port publishing: the container's port 22 must be reachable from the "
        "internet on the mapped port."
    ),
    STEP_SSH_LOGIN: (
        "sshd answered on port {port} but the SSH login with the injected key was refused, or the "
        "connection kept dropping until the {deadline} s deadline. Check that the container's "
        "/root/.ssh/authorized_keys is written and that sshd inside the container allows public-key "
        "login as root."
    ),
    STEP_GPU_COUNT: (
        "The renter container started and SSH worked, but it could not use the {expected} GPU(s) this "
        "node advertises: `nvidia-smi -L` inside it must list them all, each one's /dev/nvidiaN device "
        "node must be present and each must work under CUDA as the listed model (its UUID, name and memory, "
        "a write and a kernel on it). Check the NVIDIA container runtime and "
        "`docker run --gpus all <image> sh -c 'nvidia-smi -L; ls /dev/nvidia*'` by hand."
    ),
    STEP_EGRESS: NO_OUTBOUND_INTERNET_REMEDIATION,
}

_SSHD_POLL_SECONDS = 2.0
_SSHD_CONNECT_TIMEOUT_SECONDS = 5
_SSHD_BANNER_TIMEOUT_SECONDS = 5
_SSH_LOGIN_TIMEOUT_SECONDS = 30
# waits between login attempts; the last value repeats until the deadline
_SSH_LOGIN_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0)
# the whole GPU check in the container (two nvidia-smi calls, the device nodes, a context and a write on
# every CUDA device, then PyTorch's import and a kernel on every device), not one call
_GPU_CHECK_TIMEOUT_SECONDS = 120
# NVML lists every card the driver knows, so `nvidia-smi -L` can name a card whose /dev/nvidiaN was never
# handed to the container; the renter gets only the cards it can open. The same session also prints the
# container's GPU device nodes, the kernel minors of its listed cards and what CUDA can do on each device.
_DEVICE_NODES_MARK = "--gpu-device-nodes--"
_GPU_MINORS_MARK = "--gpu-minors--"
_MIG_MODE_MARK = "--gpu-mig-mode--"
_CUDA_DEVICES_MARK = "--cuda-devices--"
# each GPU device node with its device number (hex major:minor): a card is counted by the number it opens,
# not by the node's name
_DEVICE_NODES_CMD = 'for f in /dev/nvidia[0-9]*; do [ -c "$f" ] && stat -Lc "%n %t:%T" "$f"; done 2>/dev/null; true'
_NVIDIA_MAJOR = 195
_NO_LIBCUDA = "libcuda.so.1 not found"
# A device count proves nothing about the devices: every CUDA device must report its UUID, name and memory,
# take a context and a 64 MiB write that reads back, and, where the image has PyTorch (what renters run),
# run a kernel there too. Prints `error <why>` when libcuda.so.1 cannot be loaded or the driver refuses,
# else `<source>\tcount\t<n>` and one `<source>\t<i>\tok\t<uuid>\t<MiB>\t<name>`,
# `<source>\t<i>\tbusy\t<uuid>\t<MiB>\t<name>` (identity read, but no memory free for the work) or
# `<source>\t<i>\terror\t<what>` line per device, source `cuda` (driver API) or `torch`.
_CUDA_DEVICES_PY = (
    "import ctypes\n"
    "try:\n"
    "    cuda = ctypes.CDLL('libcuda.so.1')\n"
    "except OSError:\n"
    f"    print('error {_NO_LIBCUDA}')\n"
    "    raise SystemExit(0)\n"
    "n = ctypes.c_int(0)\n"
    "rc = cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(n))\n"
    "if rc:\n"
    "    print(f'error {rc}')\n"
    "    raise SystemExit(0)\n"
    "print(f'cuda\\tcount\\t{n.value}', flush=True)\n"
    "class Fail(Exception):\n"
    "    rc = 0\n"
    "def call(fn, *args):\n"
    "    rc = getattr(cuda, fn)(*args)\n"
    "    if rc:\n"
    "        exc = Fail(f'{fn} {rc}')\n"
    "        exc.rc = rc\n"
    "        raise exc\n"
    "def uuid_text(raw):\n"
    "    h = bytes(raw).hex()\n"
    "    return f'GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}'\n"
    "SIZE = 1 << 26\n"
    "for i in range(n.value):\n"
    "    ctx = ctypes.c_void_p(0)\n"
    "    ident = None\n"
    "    try:\n"
    "        dev = ctypes.c_int(0)\n"
    "        call('cuDeviceGet', ctypes.byref(dev), i)\n"
    "        name = ctypes.create_string_buffer(256)\n"
    "        call('cuDeviceGetName', name, 256, dev)\n"
    "        mem = ctypes.c_size_t(0)\n"
    "        call('cuDeviceTotalMem_v2', ctypes.byref(mem), dev)\n"
    "        uid = (ctypes.c_ubyte * 16)()\n"
    "        call('cuDeviceGetUuid', uid, dev)\n"
    "        ident = (uuid_text(uid), str(mem.value >> 20), name.value.decode(errors='replace').strip())\n"
    "        call('cuCtxCreate_v2', ctypes.byref(ctx), 0, dev)\n"
    "        ptr = ctypes.c_uint64(0)\n"
    "        call('cuMemAlloc_v2', ctypes.byref(ptr), ctypes.c_size_t(SIZE))\n"
    "        pattern = 0x5A5A5A00 + i\n"
    "        call('cuMemsetD32_v2', ptr, ctypes.c_uint(pattern), ctypes.c_size_t(SIZE // 4))\n"
    "        back = (ctypes.c_uint32 * 1024)()\n"
    "        call('cuMemcpyDtoH_v2', back, ctypes.c_uint64(ptr.value + SIZE - 4096), ctypes.c_size_t(4096))\n"
    "        call('cuCtxSynchronize')\n"
    "        if any(v != pattern for v in back):\n"
    "            raise Fail('device memory did not read back what was written')\n"
    "        print('\\t'.join(('cuda', str(i), 'ok') + ident), flush=True)\n"
    "    except Fail as exc:\n"
    # CUDA_ERROR_OUT_OF_MEMORY on the context or the write: the device is who it says, its memory is taken
    "        if exc.rc == 2 and ident:\n"
    "            print('\\t'.join(('cuda', str(i), 'busy') + ident), flush=True)\n"
    "        else:\n"
    "            print(f'cuda\\t{i}\\terror\\t{exc}', flush=True)\n"
    "    finally:\n"
    "        if ctx.value:\n"
    "            cuda.cuCtxDestroy_v2(ctx)\n"
    "try:\n"
    "    import torch\n"
    "except Exception:\n"
    "    raise SystemExit(0)\n"
    # a CPU build, or one too old to report a device's UUID, is no reading
    "if not getattr(torch.version, 'cuda', None) or not hasattr(torch._C._CudaDeviceProperties, 'uuid'):\n"
    "    raise SystemExit(0)\n"
    "k = torch.cuda.device_count()\n"
    "print(f'torch\\tcount\\t{k}', flush=True)\n"
    "for i in range(k):\n"
    "    ident = None\n"
    "    try:\n"
    "        p = torch.cuda.get_device_properties(i)\n"
    "        raw = getattr(p.uuid, 'bytes', None)\n"
    "        u = uuid_text(raw) if raw else str(p.uuid)\n"
    "        u = u if u.startswith('GPU-') else f'GPU-{u}'\n"
    "        ident = (u, str(p.total_memory >> 20), p.name.strip())\n"
    "        x = torch.arange(1 << 20, device=f'cuda:{i}', dtype=torch.int64)\n"
    "        if int((x * 2).sum().item()) != (1 << 20) * ((1 << 20) - 1):\n"
    "            raise RuntimeError('a kernel returned a wrong result')\n"
    "        print('\\t'.join(('torch', str(i), 'ok') + ident), flush=True)\n"
    "    except Exception as exc:\n"
    "        if ident and 'out of memory' in str(exc).lower():\n"
    "            print('\\t'.join(('torch', str(i), 'busy') + ident), flush=True)\n"
    "            continue\n"
    "        print(f'torch\\t{i}\\terror\\t{type(exc).__name__}: {str(exc)[:60]}'.replace('\\n', ' '), flush=True)\n"
)
GPU_LIST_COMMAND = (
    f"nvidia-smi -L; rc=$?; echo {_DEVICE_NODES_MARK}; {_DEVICE_NODES_CMD}; "
    f"echo {_GPU_MINORS_MARK}; {PROC_GPU_INFO_CMD}; "
    f"echo {_MIG_MODE_MARK}; nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null; "
    # run with the image's CUDA_VISIBLE_DEVICES unset: an image default narrows nothing a renter can't undo
    f"echo {_CUDA_DEVICES_MARK}; env -u CUDA_VISIBLE_DEVICES python3 -c {shlex.quote(_CUDA_DEVICES_PY)} 2>/dev/null; exit $rc"
)
# getent's resolver timeouts plus the script's 10 s fetch
_EGRESS_TIMEOUT_SECONDS = 45
# create_container has its own bounded retries (a 90 s port-retry budget, SSH timeouts) but no overall
# deadline; the image is already on the host, so a create still running after this is a stuck host, and
# the run's outer timeout (JOB_TIME_OUT) must not be what ends it.
_CREATE_DEADLINE_SECONDS = 300
# the idleness re-read runs under the per-executor create lock; the lock's TTL (redis_service.py) covers
# this budget plus the create deadline, so a re-read that overruns it gives the lock back instead
_IDLENESS_REREAD_BUDGET_SECONDS = 30
# the executor task is cancelled at JOB_TIME_OUT - 120 (miner_service), and a cancel there drops the
# miner's whole result; a probe starts only while a stuck create plus a usual teardown still fit
_USUAL_TEARDOWN_SECONDS = 60
_MIN_TASK_SECONDS_LEFT = _CREATE_DEADLINE_SECONDS + _USUAL_TEARDOWN_SECONDS
# A node with a standing failure is probed on less time: only a passed probe clears the failure, and a
# node whose other checks take longer than JOB_TIME_OUT allows for a full create reserve was never
# probed again (8x B300, 25 Oct: ~470 s of checks, delisted after its fault was fixed). A probe that
# runs out of this time fails as the standing failure already does, so the shorter budget costs
# nothing. Passing probes took 155 s at most (Loki, 25 Oct; p95 66 s). 270 s still fits a create plus
# the 90 s sshd wait before the task cancel (review).
_MIN_TASK_SECONDS_LEFT_STANDING = 270
# the gate's reads can eat into the create's share; below this the probe would fail on our own budget
# and renew the hold, so the cycle reaches no verdict instead (review)
_MIN_CREATE_DEADLINE_SECONDS = 60
# the outer cap on delete_container (DAH-3467, review): a stop with its 30 s grace, a `rm -f` that
# outlives the Docker SDK's 60 s read timeout, the 60 s inspect window plus one 15 s inspect past
# it and six "volume is in use" retries 5 s apart come to about 190 s on the inspect-confirmed
# path; a stop that itself runs into the SDK's read timeout adds to that and stays under this cap,
# which is what ends a delete that is still slower (the probe then records "did not finish", and the
# by-name removals in _step_teardown run)
_TEARDOWN_DEADLINE_SECONDS = 300
# the two wipes of the volume's files around the SIGTERM grace (DAH-5101, up to 35 s each)
_WIPE_TEARDOWN_EXTRA_SECONDS = 120
# one shell command over the validation connection (the image check, the by-name removals)
_SHELL_COMMAND_TIMEOUT_SECONDS = 60
# every string copied out of the host into the event is bounded (PR_PROCESS §5)
_TAIL_CHARS = 600
_OUTPUT_SEP = " | output: "
_REDIS_LAST_OK_PREFIX = RENTAL_PROBE_OK_PREFIX
# the failed step of the last probe, standing until a probe passes (review: a skipped or inconclusive
# next cycle must not relist the node without a clean probe). It has no lifetime: a broken node relisted
# without a clean probe would fail a renter's pod first.
_REDIS_FAILED_PREFIX = RENTAL_PROBE_FAILED_PREFIX
# the OK stamp expires: a deregistered executor's stamp ages out, and an expired stamp only makes the
# probe run again on the next idle cycle
_REDIS_STAMP_TTL_SECONDS = 30 * 24 * 3600
# when a claimed card the all-cards work-proof refused last dropped the pass; lives one probe interval
_REDIS_CARD_REFUSAL_REVOKED_PREFIX = "rental_probe_card_refusal_revoked"
# that a probe has ever passed on the node (DAH-7044): kept apart from the interval stamp, which expires
# while a node stays rented and is cleared to re-run the probe; no lifetime, like the standing failure
_REDIS_PROVEN_PREFIX = "rental_probe_proven"
# A node whose probe has not passed for this many probe intervals and is skipped for a state of its own
# Docker is logged as RENTAL_PROBE_LONG_UNPROBED.
_LONG_UNPROBED_INTERVALS = 4


@dataclass
class _Step:
    name: str
    seconds: float
    ok: bool
    detail: str | None = None

    def as_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "step": self.name,
            "seconds": round(self.seconds, 2),
            "ok": self.ok,
        }
        if self.detail:
            record["detail"] = self.detail[-_TAIL_CHARS:]
        return record


@dataclass
class _ProbeOutcome:
    steps: list[_Step] = field(default_factory=list)
    failed_step: str | None = None
    # the create step create_container named when the container never started
    create_step: str | None = None
    ssh_port: int | None = None
    inconclusive_reason: str | None = None
    # A passed probe's teardown, left for RentalProbeCheck.run to start once the verdict is recorded
    teardown: Callable[[], Awaitable[None]] | None = None
    pod_id: str | None = None
    started_at: float = field(default_factory=time.time)


@dataclass
class _ProbeGate:
    """What `RentalProbeCheck._may_probe` hands the probe once every may-we-probe condition holds."""

    image_ref: str
    # held; `run` releases it after the probe (the probe itself releases it as soon as its create returns)
    create_lock: _CreateLock
    # the last probe's failed step, standing until a probe passes; None when there is none
    standing: _Failure | None
    # the fillers the backend listed under the lock, which the probe runs beside and leaves alone
    fillers_beside: frozenset[str] = frozenset()
    # volume_<pod_id> names the backend keeps without their container; the probe's create must not sweep them
    kept_volumes: frozenset[str] = frozenset()


class RentalProbeCheck:
    """Rent the idle node from the validator and prove a renter could use it (DAH-3436).

    Node 939b3e38 broke six renter pods in a row on 11 Sep (ports mapped, sshd never listened, the
    executor then reported offline) while every 15-minute check scored it 1.0: the checks prove the
    GPUs, the bandwidth and the filler, not the one thing a renter needs. This check starts the
    default renter image through `DockerService.create_container`, the path a renter's pod takes,
    with a probe-owned SSH key and the ports PortConnectivityCheck verified; waits for sshd's banner
    on the mapped port; logs in, retrying until the same RENTAL_PROBE_SSH_DEADLINE_SECONDS deadline;
    runs `nvidia-smi -L` and confirms the container can open every listed GPU (its device node, the CUDA
    device count); and tears the container down through `delete_container`. Each step is
    timed and lands in `what_we_saw["probe_steps"]`.

    A failed step zeroes the score and clears the verified job with reason code RENTAL_PROBE_FAILED
    and the step's name, the same mechanics as the GPU runtime quarantine in rental_verification.py.
    The failure stands until a probe passes: the failed step is kept in Redis, and every later cycle
    that reaches no verdict of its own (the node skipped for a filler or a missing image, an
    inconclusive probe, an unreadable input) fails the node again with that step, so a node is not
    relisted without a clean probe while Redis is readable (an unreadable Redis is logged and the cycle
    decides as if no failure stood, as every other unreadable input does). Only a rented node is left
    alone, whichever read says so (the cycle's snapshot, the re-read before the create, a renter's
    create holding the lock, a rental during the probe): the probe cannot run there and the renter's
    pod is the backend's to judge; the standing failure applies again once the node is idle. It runs
    again when the node is idle and the image is pulled (the interval stamp is written
    on success only). Otherwise the probe runs at most once per RENTAL_PROBE_INTERVAL_HOURS per
    executor. It never runs on a rented node, nor beside a filler unless told to (below): the
    start path sweeps `pod_*`/`filler_*` containers it was not told about and lifts GPU power
    caps. Before the container starts the probe takes the per-executor create lock a renter's
    create holds around
    `create_container` (RedisService.executor_create_exclusion) without waiting, skips the node when a
    renter holds it, and re-reads the node's idleness from the backend and this validator's pending-pod
    marks under the lock, not from the cycle-start snapshot; the lock is released as soon as the
    create returns. Anything the probe cannot read (backend, Redis) makes it skip or reach no verdict;
    it never penalises on missing data alone. A node with no passed probe on record is the exception:
    a cycle without a verdict hides it (RENTAL_PROBE_NOT_YET_PROVEN, score 0, nothing cleared), so a node
    is first listed by a probe that passed, never by a skip. A record that cannot be read scores nothing
    and leaves the listing as stored (RENTAL_PROBE_PROOF_UNREADABLE), as does a probe the validator cannot
    run for a reason on its own side (RENTAL_PROBE_NOT_RUN_ON_VALIDATOR: no default renter image for the
    GPU and driver, no input, no create lock, the node's image list unreadable, too little cycle time left).

    An idle node running a Lium filler is probed too, beside the filler rather than in its place:
    create_container is told `beside_fillers`, so it
    removes no `filler_*`, lifts no GPU power cap and reclaims no filler cache. The validator cannot
    stop a filler run in the backend, so removing the container would read as the provider killing
    it, and lifting a PEARL filler's cap is DAH-2356's hard-ban case.

    DAH-5244: a cycle whose port check was deferred for disk pressure (`ContextState.port_check_deferred`:
    the Docker root's sync stalls under a tenant's writes, so the port check republished its memory rather
    than start a container) is skipped here too, standing failure applied as for any other skip: the
    probe's create would wait in the same sync. The port check's bounded deferral streak ends in a real
    check, and the probe runs with it.
    """

    check_id = "executor.validate.rental_probe"
    # starts named containers / recovers the pod on the host: never replayed after a dropped session
    replays_after_session_drop = False
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        result = await self._probe_and_judge(ctx)
        # a skip or an inconclusive run also passes; only a probe that ran and passed carries the idle-check mark
        probe_passed = result.passed and result.updates.get("idle_check_passed") is True
        if probe_passed and _cycle_skipped_a_work_proof(ctx):
            # DAH-7730: the proofs the standing failure deferred run now, in the time the probe left, so a node whose
            # pass was dropped (a restart onto new GPUs) is listed this cycle instead of the next
            deferred = await _run_the_deferred_proofs(ctx, result)
            if deferred is not None:
                return deferred
        if result.passed and ctx.state.verifyx_skipped_for_standing_probe_failure:
            # VerifyX did not judge the node this cycle: it relists after the next cycle runs it
            return CheckResult(
                passed=False,
                event=render_message(
                    Msg.CYCLE_WITHOUT_VERIFYX, ctx=ctx, check_id=self.check_id, what=result.event.what_we_saw
                ),
                updates={"score": 0.0, "job_score": 0.0},
            )
        if result.passed and ctx.state.allcards_not_proven:
            # the all-cards work proof did not prove every card this cycle: it relists after a cycle that does
            return CheckResult(
                passed=False,
                event=render_message(
                    Msg.CYCLE_WITHOUT_ALLCARDS, ctx=ctx, check_id=self.check_id, what=result.event.what_we_saw
                ),
                updates={"score": 0.0, "job_score": 0.0},
            )
        return result

    async def _probe_and_judge(self, ctx: Context) -> CheckResult:
        gate = await self._may_probe(ctx)
        if isinstance(gate, CheckResult):
            return gate
        standing = gate.standing
        image_ref = gate.image_ref
        create_deadline = _create_deadline_seconds(ctx)
        if create_deadline < _MIN_CREATE_DEADLINE_SECONDS:
            await gate.create_lock.release(ctx)
            return self._inconclusive(
                ctx,
                "too little cycle time left for the create",
                steps=[],
                what={"create_deadline_seconds": int(create_deadline)},
                standing=standing,
                validator_side=True,
            )
        try:
            outcome = await _probe(
                ctx,
                image_ref,
                gate.create_lock,
                beside_fillers=bool(gate.fillers_beside),
                kept_volumes=gate.kept_volumes,
                create_deadline=create_deadline,
            )
        finally:
            await gate.create_lock.release(ctx)
        # `steps` is the pipeline's own per-check duration summary on the run's last event
        # (summarize_steps); the probe's records need their own key to survive it.
        what = {
            "executor_uuid": ctx.executor.uuid,
            "image": image_ref,
            "ssh_port": outcome.ssh_port,
            "probe_steps": [step.as_record() for step in outcome.steps],
            "probe_seconds_total": round(sum(step.seconds for step in outcome.steps), 2),
        }

        if outcome.inconclusive_reason:
            return self._inconclusive(
                ctx, outcome.inconclusive_reason, steps=outcome.steps, what=what, standing=standing
            )

        if outcome.failed_step is None:
            try:
                # run() drops this pass when VerifyX or the all-cards proof skipped the cycle; a stamp then would hold
                # the next full probe back a whole interval, so only a pass the cycle keeps is stamped
                # the proof is the pass itself: written either way, so a deferral does not repeat on the next cycle
                await _stamp_proven(ctx)
                if not _cycle_skipped_a_work_proof(ctx):
                    await _stamp_last_ok(ctx)
                await _clear_failure(ctx)
            finally:
                _teardown_after_verdict(ctx, outcome)
            return CheckResult(
                passed=True,
                event=render_message(Msg.PROBE_OK, ctx=ctx, check_id=self.check_id, what=what),
                # DAH-6784: the probe ran this cycle and its rental succeeded: the full check
                updates={"idle_check_passed": True},
            )

        # A renter may have taken the node while the probe ran: their create sweeps our container
        # away and a real rental is proof the node works. Never punish that race, and never
        # punish when the race cannot be ruled out.
        rented_meanwhile = await _rented_meanwhile(ctx, gate.fillers_beside, outcome.started_at)
        if rented_meanwhile is None:
            return self._inconclusive(
                ctx,
                "could not rule out a rental during the probe",
                steps=outcome.steps,
                what=what,
                standing=standing,
            )
        if rented_meanwhile:
            # rented: the standing failure is neither applied nor cleared (class docstring); a filler
            # that started during the probe is not a renter and carries it, as _busy_now's filler does
            return self._inconclusive(
                ctx,
                f"node was {rented_meanwhile} during the probe",
                steps=outcome.steps,
                what=what,
                standing=standing if rented_meanwhile == "given a filler" else None,
            )

        failure = _Failure(outcome.failed_step, outcome.create_step)
        what["failed_step"] = outcome.failed_step
        if outcome.create_step:
            what["create_step"] = outcome.create_step
        # a pass stamped earlier in the interval must not shield this failure, and the failure stands
        # until a probe passes (see _standing_failure)
        await _clear_last_ok(ctx)
        await _stamp_failure(ctx, failure)
        return self._failed(ctx, failure, what=what, ssh_port=outcome.ssh_port)

    async def _may_probe(self, ctx: Context) -> _ProbeGate | CheckResult:
        """May the probe run on this node now? The gate, or the verdict-less result that stops the cycle.

        In order: the standing failure, the cycle's skip reasons (rented, the port check deferred for
        disk pressure, interval), the validator's inputs, the node's driver against the network minimum (the node's
        side, before the image lookup), the default renter image and its presence on the node, the
        per-executor create lock, and the node's idleness re-read under that lock. A gate is returned
        with the lock held; every refusal after the lock was taken releases it first.
        """
        # the last probe's failed step, standing until a probe passes; None when there is none or
        # Redis could not be read (then this cycle behaves as if there were none, and logs why). A node
        # no probe has passed on yet stands the same way: it is first listed by a pass, not by a skip;
        # so does one whose pass record cannot be read (an unknown record is not a pass).
        standing = await _standing_failure(ctx) or await _unproven_standing(ctx)
        # a revoked pass with no image listed to re-prove it is not held (_held_unproven): clear it before any skip
        # below can carry it, so a port deferral or a short cycle does not hide the node either (review of lio#2515)
        unheld_revocation = standing is _PASS_REVOKED and not await _held_unproven(ctx)
        if unheld_revocation:
            standing = None

        skip_reason, skip_what = await _skip_reason(ctx, standing)
        if skip_reason == "rented":
            return self._skipped(ctx, skip_reason, skip_what)
        driver = _node_driver(ctx)
        minimum = await _driver_hold(ctx)
        if minimum == _IDLENESS_UNREAD:
            # a node hidden for its driver must not be listed again because one read failed: no score, the stored
            # listing stays (REASONS_THAT_KEEP_STORED)
            return self._not_run_on_validator(ctx, "could not confirm the node is idle for the driver hold")
        if minimum:
            # the node's own driver, the provider's to upgrade: a free node is held before any other skip, whatever
            # pass it has on record (a rented one was skipped above); the first cycle that finds it upgraded lists it
            return self._driver_below_minimum(ctx, driver, minimum)
        if skip_reason == _NETWORK_UNUSABLE and (standing is _NEVER_PASSED or standing is _PROOF_UNREADABLE):
            # RentalNetworkCheck already hides the node; no probe failed, so its score stays as it was
            return self._skipped(ctx, skip_reason, skip_what)
        if skip_reason:
            # the cycle's time is the validator's to budget (earlier checks leave room for an unproven node's probe,
            # has_standing_failure): a shortage says nothing about the node, so its stored listing stays
            return self._skipped(
                ctx, skip_reason, skip_what, standing=standing, validator_side=skip_reason == _TOO_LITTLE_TIME
            )

        missing = _missing_inputs(ctx)
        if missing:
            return self._inconclusive(
                ctx, f"validator has no {missing} for this executor", steps=[], standing=standing, validator_side=True
            )

        if minimum := driver_below_listing_minimum(driver):
            # before the hold of the floors starts: no default renter image runs below the minimum, and the image lookup's
            # empty answer would read as the validator's side ("nothing to do on the node")
            return self._skipped(
                ctx, f"NVIDIA driver {driver} is below the network minimum {minimum}", standing=standing
            )

        lookup = await _default_renter_image(ctx)
        image_ref = lookup.image_ref
        if image_ref is None:
            if unheld_revocation and lookup.none_listed:
                # no probe exists for this GPU and driver, so none can ever re-prove a revoked pass: holding the node
                # would hide it for good with nothing the provider can do (review of lio#2515). It is judged on the
                # rest of the cycle as before the revocation; the revocation stands, so the probe runs once an image
                # is listed for it. A lookup that failed or had no GPU or driver to ask with still holds it.
                return self._skipped(ctx, "no default renter image for this GPU and driver")
            return self._inconclusive(
                ctx, "no default renter image for this GPU and driver", steps=[], standing=standing, validator_side=True
            )
        image_present = await _image_present_on_host(ctx, image_ref)
        if image_present is None:
            if standing is None:
                await _log_if_long_unprobed(ctx, "could not read the node's image list")
            # the validator's own read got no answer (fleet-wide during our SSH outage): an unproven node keeps
            # its stored listing rather than a node-proven hold the outage silencer leaves in place
            return self._inconclusive(
                ctx,
                "could not read the node's image list",
                steps=[],
                what={"image": image_ref},
                standing=standing,
                validator_side=True,
            )
        if not image_present:
            # a pull would put minutes of Docker Hub traffic inside the validation cycle; the
            # cached-template check already reports a node that has not pre-pulled the image
            if standing is None:
                await _log_if_long_unprobed(ctx, "default renter image is not pulled on the node")
            return self._skipped(
                ctx,
                "default renter image is not pulled on the node",
                {"image": image_ref},
                standing=standing,
            )

        # Review: a renter's create holds the per-executor create lock around create_container. The
        # probe takes it without waiting (a renter never waits on the probe) and holds it until its own
        # create returns, so its sweep of pod_* containers cannot run beside a renter's create.
        create_lock = await _take_create_lock(ctx)
        if create_lock is None:
            return self._inconclusive(
                ctx, "could not take the node's create lock", steps=[], standing=standing, validator_side=True
            )
        if not create_lock.held:
            # a renter's create: rented, as far as the standing failure is concerned
            return self._skipped(ctx, _RENT_IN_PROGRESS)

        try:
            stop_result_or_idle = await self._idle_under_lock(ctx, standing)
        except BaseException:
            await create_lock.release(ctx)
            raise
        if isinstance(stop_result_or_idle, CheckResult):
            await create_lock.release(ctx)
            return stop_result_or_idle
        return _ProbeGate(
            image_ref=image_ref,
            create_lock=create_lock,
            standing=standing,
            fillers_beside=stop_result_or_idle.fillers_beside,
            kept_volumes=stop_result_or_idle.kept_volumes,
        )

    async def _idle_under_lock(self, ctx: Context, standing: _Failure | None) -> CheckResult | _BusyNow:
        """Re-read the node's idleness under the create lock; the result that stops the cycle,
        or the idle reading: the fillers the probe may run beside and the volumes it must keep.

        ctx.state.rented_data is the snapshot the cycle started from, minutes ago for the last check
        in the pipeline. create_container sweeps every pod_* container it is not told about, so the
        node must be idle NOW: a fresh backend read plus this validator's own pending-pod mark (a rent
        it is creating this moment). Unknown counts as busy.
        """
        reread_started = time.monotonic()
        now = await _busy_now(ctx)
        busy_now = now.busy
        if busy_now is None:
            return self._inconclusive(
                ctx, "could not confirm the node is idle", steps=[], standing=standing
            )
        if busy_now:
            return self._skipped(
                ctx, busy_now, standing=None if busy_now in _RENTED_NOW else standing
            )
        if time.monotonic() - reread_started > _IDLENESS_REREAD_BUDGET_SECONDS:
            # the lock's TTL would run out under the create; give it back rather than sweep late
            return self._inconclusive(
                ctx, "the idleness re-read overran its budget", steps=[], standing=standing
            )
        return now

    def _failed(
        self, ctx: Context, failure: _Failure, *, what: dict[str, Any], ssh_port: int | None
    ) -> CheckResult:
        event = render_message(
            OutboundInternetMessages.NO_OUTBOUND_INTERNET
            if failure.step == STEP_EGRESS
            else Msg.PROBE_FAILED,
            ctx=ctx,
            check_id=self.check_id,
            what=what,
            remediation=_remediation(
                failure, ssh_port=ssh_port, expected_gpus=_expected_gpu_count(ctx)
            ),
        )
        return CheckResult(
            passed=False,
            event=event,
            updates={
                "score": 0.0,
                "job_score": 0.0,
                "score_warning": f"Rental probe failed at {failure.step}",
                "clear_verified_job_info": True,
                "clear_verified_job_evidence": {
                    "reason_code": event.reason_code,
                    "check_id": self.check_id,
                    "failed_step": failure.step,
                    "create_step": failure.create_step,
                    "ssh_port": ssh_port,
                },
                # a rented node is left alone (class docstring): a rental placed after the reads above keeps
                # its node, the backend applies this reset only while no customer pod runs there
                "clear_verified_job_unrented_only": True,
            },
        )

    def _carried(
        self, ctx: Context, standing: _Failure, *, no_verdict: str, validator_side: bool = False
    ) -> CheckResult:
        """This cycle reached no verdict of its own and the last probe failed: fail the node again with
        that step (review). `no_verdict` is what this cycle would otherwise have reported."""
        if standing is _NEVER_PASSED and validator_side:
            # the probe could not start for a reason on the validator's side (no default renter image for the
            # GPU and driver, no input, no create lock, the node's image list unreadable, too little cycle time):
            # that says nothing about the node, so it is not hidden as
            # unproven; like an unreadable record, no score and the stored listing stays (review of lio#2442)
            return self._not_run_on_validator(ctx, no_verdict)
        unproven = standing is _NEVER_PASSED or standing is _PASS_REVOKED
        if unproven or standing is _PROOF_UNREADABLE:
            # nothing failed, so nothing is recorded or cleared. Never passed: the reason hides the node
            # (REASONS_THAT_HIDE_AT_ONCE) until its first pass. Unreadable: no score, and the backend keeps
            # the node's stored listing state (REASONS_THAT_KEEP_STORED), so an unproven node is not listed
            # by it and a proven one is not hidden by a Redis read failure.
            event = render_message(
                Msg.NOT_YET_PROVEN if unproven else Msg.PROOF_UNREADABLE,
                ctx=ctx,
                check_id=self.check_id,
                what={"executor_uuid": ctx.executor.uuid, "no_verdict_this_cycle": no_verdict},
            )
            # the hold travels with this result, not with where the run happens to end: an unproven node stays
            # hidden whatever the run reports after it (network figures included)
            hold = failed_check_event(False, [event]) if unproven else None
            return CheckResult(
                passed=False,
                event=event,
                updates={"score": 0.0, "job_score": 0.0},
                extra_events=[hold] if hold else [],
            )
        what: dict[str, Any] = {
            "executor_uuid": ctx.executor.uuid,
            "failed_step": standing.step,
            "standing_failure": True,
            "no_verdict_this_cycle": no_verdict,
        }
        if standing.create_step:
            what["create_step"] = standing.create_step
        return self._failed(ctx, standing, what=what, ssh_port=None)

    def _not_run_on_validator(self, ctx: Context, no_verdict: str) -> CheckResult:
        event = render_message(
            Msg.NOT_RUN_ON_VALIDATOR,
            ctx=ctx,
            check_id=self.check_id,
            what={"executor_uuid": ctx.executor.uuid, "no_verdict_this_cycle": no_verdict},
        )
        return CheckResult(passed=False, event=event, updates={"score": 0.0, "job_score": 0.0})

    def _driver_below_minimum(self, ctx: Context, driver: str, minimum: str) -> CheckResult:
        event = _driver_below_minimum_event(ctx, driver, minimum)
        # nothing failed on the probe, so its record is kept: the hold travels with this result
        return CheckResult(
            passed=False,
            event=event,
            updates={"score": 0.0, "job_score": 0.0},
            extra_events=[failed_check_event(False, [event])],
        )

    def _skipped(
        self,
        ctx: Context,
        reason: str,
        what: dict[str, Any] | None = None,
        *,
        standing: _Failure | None = None,
        validator_side: bool = False,
    ) -> CheckResult:
        if standing is not None:
            return self._carried(ctx, standing, no_verdict=f"skipped: {reason}", validator_side=validator_side)
        event = render_message(
            Msg.SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what={"executor_uuid": ctx.executor.uuid, "reason": reason, **(what or {})},
        )
        return CheckResult(passed=True, event=event)

    def _inconclusive(
        self,
        ctx: Context,
        reason: str,
        *,
        steps: list[_Step],
        what: dict[str, Any] | None = None,
        standing: _Failure | None = None,
        validator_side: bool = False,
    ) -> CheckResult:
        if standing is not None:
            return self._carried(
                ctx, standing, no_verdict=f"inconclusive: {reason}", validator_side=validator_side
            )
        event = render_message(
            Msg.INCONCLUSIVE,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "executor_uuid": ctx.executor.uuid,
                "reason": reason,
                "probe_steps": [step.as_record() for step in steps],
                **(what or {}),
            },
        )
        return CheckResult(passed=True, event=event)


# _driver_hold's answer for a node below the minimum whose idleness could not be read: neither held nor listed
_IDLENESS_UNREAD = "idleness unread"


async def _driver_hold(ctx: Context) -> str | None:
    """The version a node below the minimum NVIDIA driver must reach, when the hold of the floors has started and the
    node is idle right now; _IDLENESS_UNREAD when that cannot be read; else None. The cycle's rental snapshot is minutes old,
    so idleness is re-read fresh: a node rented since, or being rented, is never held, which would score its rental
    zero."""
    if not branch_floor_hold_started() or not (minimum := driver_below_minimum(_node_driver(ctx))):
        return None
    busy = (await _busy_now(ctx)).busy
    if busy is None:
        return _IDLENESS_UNREAD
    # a renter's create that started and finished between the backend read and the pending-pod read leaves only its
    # durable create stamp (review of lio#2745); an unreadable stamp may hide one, so it is not "no rent"
    if busy:
        return None
    created = await renter_pod_created_since_cycle_start(ctx, unread=_IDLENESS_UNREAD)
    if created == _IDLENESS_UNREAD:
        return _IDLENESS_UNREAD
    return None if created else minimum


def with_the_hold_when_free(ctx: Context, checks: list, errors: list[dict] | None) -> list[dict] | None:
    """The list a run sends, plus the driver hold a node below the minimum takes once free, marked APPLIES_WHEN_FREE
    (DAH-8541), when the run did not hold it: a rented node is never held by the probe (its rental would score zero).
    The entry
    rides only on a list the run sends: None (an early stop) keeps the stored list, which holds the entry from the
    last run that sent one, and every hold only a later check re-reads."""
    if errors is None or not any(isinstance(check, RentalProbeCheck) for check in checks):
        return errors
    driver = _node_driver(ctx)
    if not branch_floor_hold_started() or not (minimum := driver_below_minimum(driver)):
        return errors
    # not the cycle-start snapshot: a node found idle on the fresh re-read already carries the hold itself, and one
    # rented since the snapshot carries none, so whatever lacks it takes the marked entry
    held = Msg.DRIVER_BELOW_MINIMUM.reason
    if any((error.get("what_we_saw") or {}).get("failed_reason") == held for error in errors):
        return errors
    event = _driver_below_minimum_event(ctx, driver, minimum)
    hold = availability_errors([failed_check_event(False, [event])])[0].model_dump(mode="json")
    # the probe event a free node gets is never sent for a rented one: the entry carries its version and fix
    hold["what_we_saw"] |= {"driver": driver, "required": minimum}
    hold["remediation"] = (
        f"Wait until every rental on the node ends: the reboot a driver upgrade needs stops every pod on the host. "
        f"{event.remediation}"
    )
    return [*errors, {**hold, APPLIES_WHEN_FREE: True}]


def _driver_below_minimum_event(ctx: Context, driver: str, minimum: str):
    """The hold of a free node whose NVIDIA driver is below the minimum; the remediation names the version needed."""
    return render_message(
        Msg.DRIVER_BELOW_MINIMUM,
        ctx=ctx,
        check_id=RentalProbeCheck.check_id,
        what={"executor_uuid": ctx.executor.uuid, "driver": driver, "required": minimum},
        remediation=f"Upgrade the NVIDIA driver from {driver} to {minimum} or a newer release of the {minimum.split('.')[0]} branch.",
    )


def _create_deadline_seconds(ctx: Context) -> float:
    """The create's deadline: the full one, or what is left after a usual teardown when the cycle is late."""
    return min(_CREATE_DEADLINE_SECONDS, task_seconds_left(ctx) - _USUAL_TEARDOWN_SECONDS)


async def _skip_reason(ctx: Context, standing: _Failure | None = None) -> tuple[str | None, dict[str, Any]]:
    rented_executor = rental_of_this_node(ctx)
    if rented_executor and rented_executor.pods:
        return "rented", {"pods": [pod.pod_id for pod in rented_executor.pods]}
    if not ctx.state.rental_network_usable:
        # RentalNetworkCheck already hid the node: the create would refuse this lium-rentals network. Checked before
        # the port deferral so has_standing_failure (which lets VerifyX judge this node) and this skip agree
        return _NETWORK_UNUSABLE, {}
    if ctx.state.port_check_deferred:
        # DAH-5244: the port check republished its memory instead of starting a container on a Docker root
        # whose sync stalls (or, DAH-7833, whose batch start launched no test container); the probe's create
        # would stall the same way and fail the filler node at container_start. Bounded by the port check's own
        # deferral streak, which ends in a real check.
        if ctx.state.port_check_deferred_cause == "no_test_container":
            return "port check deferred: Docker started no port test container", {}
        return "port check deferred for disk pressure", {}
    if ctx.state.recommended_image_update_pending:
        # the node still holds the previous recommended image inside its pre-pull window: a probe of it is no verdict
        return _UPDATE_PENDING, {}
    seconds_left = task_seconds_left(ctx)
    if seconds_left < (_MIN_TASK_SECONDS_LEFT_STANDING if standing else _MIN_TASK_SECONDS_LEFT):
        return _TOO_LITTLE_TIME, {"task_seconds_left": int(seconds_left)}

    try:
        last_ok = await _last_ok_at(ctx)
    except Exception:
        # an unreadable stamp must not turn into a container per node per cycle
        _read_failed(ctx, "its interval stamp in Redis")
        return "interval state unreadable", {}
    interval_seconds = settings.RENTAL_PROBE_INTERVAL_HOURS * 3600
    if last_ok is not None and time.time() - last_ok < interval_seconds:
        return "within interval", {"last_ok_seconds_ago": int(time.time() - last_ok)}
    return None, {}


def _read_failed(ctx: Context, what: str) -> None:
    # every unreadable input ends as a skip or no verdict (never a penalty); the log line says which read
    logger.warning(
        _m(
            f"Rental probe could not read {what}; no verdict this cycle",
            extra=get_extra_info(ctx.default_extra),
        ),
        exc_info=True,
    )


_TOO_LITTLE_TIME = "too little cycle time left"
_NETWORK_UNUSABLE = "lium-rentals network not usable for a rental"
_UPDATE_PENDING = "recommended image update pending on the node"
_RENTED_SINCE_CYCLE_START = "rented since the cycle started"
_RENT_IN_PROGRESS = "a rent is being created on the node"
# the busy reasons that mean a renter has the node: a standing failure is not applied on these
_RENTED_NOW = frozenset({_RENTED_SINCE_CYCLE_START, _RENT_IN_PROGRESS})


@dataclass(frozen=True)
class _BusyNow:
    # why the node is not idle right now, "" when it is, None when that could not be read
    busy: str | None
    # the fillers on it the probe runs beside
    fillers_beside: frozenset[str] = frozenset()
    # retained volume_<pod_id> names, from the cycle's snapshot and this re-read
    kept_volumes: frozenset[str] = frozenset()


async def _busy_now(ctx: Context) -> _BusyNow:
    """Whether the node is idle right now under the create lock, and the fillers it may run beside."""
    try:
        rented = await ctx.services.backend.get_all_rented_executors()
    except Exception:
        _read_failed(ctx, "the backend's rented executors")
        return _BusyNow(None)
    if rented is None:
        return _BusyNow(None)
    rented_executor = rental_of_this_node(ctx, rented_data=rented)
    if rented_executor and rented_executor.pods:
        return _BusyNow(_RENTED_SINCE_CYCLE_START)
    fillers = frozenset(rented.get_filler_containers(ctx.executor.uuid))
    try:
        if await ctx.services.redis.renting_in_progress(ctx.miner_hotkey, ctx.executor.uuid):
            return _BusyNow(_RENT_IN_PROGRESS)
    except Exception:
        _read_failed(ctx, "its pending-pod marks in Redis")
        return _BusyNow(None)
    kept_ids = retained_volume_pod_ids(ctx.state.rented_data) | retained_volume_pod_ids(rented)
    return _BusyNow("", fillers, frozenset(f"volume_{pod_id}" for pod_id in kept_ids))


def _missing_inputs(ctx: Context) -> str | None:
    # generate_portMappings refuses fewer than MIN_POD_PORT_COUNT free ports (the probe runs no Jupyter), so a
    # create with fewer would fail at port_mapping every cycle
    if len(ctx.state.verified_port_pairs) < MIN_POD_PORT_COUNT:
        return "verified port"
    if not _gpu_uuids(ctx):
        return "GPU UUIDs"
    if not ctx.executor_ssh_private_key_encrypted or ctx.config.validator_keypair is None:
        return "executor SSH key"
    return None


def _gpu_details(ctx: Context) -> list:
    return ctx.state.gpu_details or (ctx.state.specs or {}).get("gpu", {}).get("details", [])


def _gpu_uuids(ctx: Context) -> list[str]:
    return [d["uuid"] for d in _gpu_details(ctx) if isinstance(d, dict) and d.get("uuid")]


def _expected_gpu_count(ctx: Context) -> int:
    return ctx.state.gpu_count or len(_gpu_uuids(ctx))


@dataclass(frozen=True)
class RenterImageLookup:
    """The default renter image for the node's GPU and driver, and whether the backend answered that it lists none
    (False when there was nothing to ask with or the lookup failed)."""

    image_ref: str | None
    none_listed: bool = False


def _node_driver(ctx: Context) -> str:
    return str((ctx.state.specs or {}).get("gpu", {}).get("driver") or "")


async def _default_renter_image(ctx: Context) -> RenterImageLookup:
    gpu_model = ctx.state.gpu_model
    driver_version = _node_driver(ctx)
    if not gpu_model or not driver_version:
        return RenterImageLookup(None)
    try:
        images = await ctx.services.backend.get_default_docker_image(gpu_model, driver_version)
    except Exception:
        _read_failed(ctx, "the default renter image from the backend")
        return RenterImageLookup(None)
    if images is None:
        return RenterImageLookup(None)  # the client answers None on any error or non-200: not an answer of none
    key = (gpu_model, driver_version)
    if not images:
        # the backend also answers [] on its own failure and for a driver it cannot read (review of lio#2515): it is
        # "none listed" only for a driver we can read, answered [] since at least _EMPTY_ANSWER_CONFIRM_SECONDS
        first_empty = _FIRST_EMPTY_ANSWER.setdefault(key, time.time())
        confirmed = time.time() - first_empty >= _EMPTY_ANSWER_CONFIRM_SECONDS
        return RenterImageLookup(None, none_listed=confirmed and parse_driver_version(driver_version) is not None)
    _FIRST_EMPTY_ANSWER.pop(key, None)
    return RenterImageLookup(images[0].image_ref)


# (GPU model, driver) -> when the backend first answered [] for it with no image since. In-process: after a restart a
# revoked node with no listed image is held for one more confirm window.
_FIRST_EMPTY_ANSWER: dict[tuple[str, str], float] = {}
# one failed read never releases a hold; still far shorter than the RENTAL_PROBE_INTERVAL_HOURS between probes
_EMPTY_ANSWER_CONFIRM_SECONDS = 600


async def _image_present_on_host(ctx: Context, image_ref: str) -> bool | None:
    """Whether the image is on the node; None when the validation shell could not answer."""
    try:
        result = await asyncio.wait_for(
            ctx.ssh.run(
                f"/usr/bin/docker image inspect --format '{{{{.Id}}}}' {shlex.quote(image_ref)}",
                check=False,
            ),
            timeout=_SHELL_COMMAND_TIMEOUT_SECONDS,
        )
    except (TimeoutError, asyncssh.Error, OSError):
        return None
    return result.exit_status == 0 and bool((result.stdout or "").strip())


async def _log_if_long_unprobed(ctx: Context, reason: str) -> None:
    """Both reasons are states of the node's own Docker, and both end the cycle without a verdict, so a
    node can stay unprobed for as long as it keeps one of them. Log only: nothing is decided here."""
    try:
        last_ok = await _last_ok_at(ctx)
    except Exception:
        return
    hours = None if last_ok is None else (time.time() - last_ok) / 3600
    if hours is not None and hours < _LONG_UNPROBED_INTERVALS * settings.RENTAL_PROBE_INTERVAL_HOURS:
        return
    logger.warning(
        _m(
            "RENTAL_PROBE_LONG_UNPROBED",
            extra=get_extra_info(
                {
                    **ctx.default_extra,
                    "reason": reason,
                    "hours_since_last_probe_stamp": None if hours is None else round(hours, 1),
                }
            ),
        )
    )


def _cycle_skipped_a_work_proof(ctx: Context) -> bool:
    """VerifyX skipped this cycle for a standing probe failure, or the all-cards proof left a card unproven: run()
    never passes it"""
    return bool(ctx.state.verifyx_skipped_for_standing_probe_failure or ctx.state.allcards_not_proven)


def _seconds_beyond(ctx: Context, check) -> float:
    """Task time left beyond what a deferred proof needs to finish before the task is cancelled: VerifyX's own minimum
    (it ends on its own budget, with NO_TASK_TIME), or the all-cards run's worst case (sized from the specs VerifyX
    left): two capped runs per wave of cards and the kill between them, since a timed-out or slow run is retried,
    then the single-card matmul CapabilityCheck runs after it, and its kill."""
    from services.matrix_validation_service import (
        MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS,
        MATMUL_KILL_TIMEOUT_SECONDS,
        MATRIX_VERIFY_TIMEOUT_SECONDS,
    )

    from .verifyx import MIN_RUN_SECONDS, SCORING_MARGIN_SECONDS, VerifyXCheck  # these import this module

    if isinstance(check, VerifyXCheck):
        needed = MIN_RUN_SECONDS
    else:
        cards = ((ctx.state.specs or {}).get("gpu") or {}).get("count") or 1
        waves = -(-cards // MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
        all_cards = 2 * MATRIX_VERIFY_TIMEOUT_SECONDS * waves + MATMUL_KILL_TIMEOUT_SECONDS
        # CapabilityCheck then runs the single-card matmul too, killed when it times out
        needed = all_cards + MATRIX_VERIFY_TIMEOUT_SECONDS + MATMUL_KILL_TIMEOUT_SECONDS
    return task_seconds_left(ctx) - SCORING_MARGIN_SECONDS - needed


async def _probe_container_removed(ctx: Context, first) -> bool:
    """Wait for this node's probe teardown (started in the background at the verdict) so the deferred proofs never
    run beside the probe's container. The wait spends only the time beyond what the first proof needs; False when the
    teardown is not done by then or did not remove the container."""
    task = _TEARDOWN_OF_EXECUTOR.pop(ctx.executor.uuid, None)
    if task is None:
        return False
    if not task.done():
        await asyncio.wait({task}, timeout=max(0.0, _seconds_beyond(ctx, first)))
    return task.done() and not task.cancelled() and task.exception() is None and task.result() is True


async def _run_the_deferred_proofs(ctx: Context, probe: CheckResult) -> CheckResult | None:
    """VerifyX and the all-cards proof, whichever the standing failure deferred, run after the passed probe as the
    pipeline would run them: each on the context the checks before it left, each after a RentedMidCycleCheck (a
    renter's create since cycle start ends the run with that result). The first failure is the cycle's verdict;
    when every one passes the probe's pass is kept and stamped like any other. Today's CYCLE_WITHOUT_* result when
    the probe's container is not removed in time, too little time is left for the next proof to finish before
    the task is cancelled, a proof ran out of task time (NO_TASK_TIME_REASONS: the validator's budget, not the node),
    or a proof deferred again (the proof write failed, so the standing failure still reads): None while VerifyX has
    not run, CYCLE_WITHOUT_ALLCARDS once it ran and passed."""
    from .capability import CapabilityCheck  # these import this module
    from .rented_mid_cycle import RentedMidCycleCheck
    from .verifyx import VerifyXCheck

    owed = []
    if ctx.state.verifyx_skipped_for_standing_probe_failure:
        owed.append(VerifyXCheck())
    if ctx.state.allcards_not_proven:
        owed.append(CapabilityCheck())
    if not await _probe_container_removed(ctx, owed[0]):
        return None
    state = replace(ctx.state, verifyx_skipped_for_standing_probe_failure=False, allcards_not_proven=False)
    current = ctx.model_copy(
        update={
            **updates_with_clear_verified_job_evidence(probe, RentalProbeCheck.check_id, ctx.idle_checks_passed),
            "state": state,
        }
    )
    events = []
    verifyx_ran = False

    def ended(result: CheckResult, check_id: str) -> CheckResult:
        # the pipeline applies every finished check's updates before it stops, so what the run so far changed (the
        # probe's pass, VerifyX's fresh specs) is published with the result that ends it, as on the ordinary path
        so_far = {
            name: getattr(current, name)
            for name in type(ctx).model_fields
            if getattr(current, name) != getattr(ctx, name)
        }
        own = updates_with_clear_verified_job_evidence(result, check_id, current.idle_checks_passed)
        return result.model_copy(
            update={"extra_events": [probe.event, *events, *result.extra_events], "updates": {**so_far, **own}}
        )

    def todays_result() -> CheckResult | None:
        if not verifyx_ran:
            return None  # run() reports the cycle without VerifyX
        without = CheckResult(
            passed=False,
            event=render_message(
                Msg.CYCLE_WITHOUT_ALLCARDS, ctx=ctx, check_id=RentalProbeCheck.check_id, what=probe.event.what_we_saw
            ),
            updates={"score": 0.0, "job_score": 0.0},
        )
        return ended(without, RentalProbeCheck.check_id)

    for check in owed:
        if _seconds_beyond(current, check) < 0:
            # a proof cut off by the task's cancel leaves the wave with no result at all; today's result is better
            return todays_result()
        rented = await RentedMidCycleCheck().run(current)
        if not rented.passed:
            return ended(rented, RentedMidCycleCheck.check_id)
        result = await check.run(current)
        if not result.passed and result.event.reason_code in NO_TASK_TIME_REASONS:
            return todays_result()
        if not result.passed:
            return ended(result, check.check_id)
        events += [result.event, *result.extra_events]
        if result.updates:
            current = current.model_copy(
                update=updates_with_clear_verified_job_evidence(result, check.check_id, current.idle_checks_passed)
            )
        if isinstance(check, VerifyXCheck) and not current.state.verifyx_skipped_for_standing_probe_failure:
            verifyx_ran = True
        if _cycle_skipped_a_work_proof(current):
            return todays_result()
    await _stamp_last_ok(ctx)
    changed = {
        name: getattr(current, name) for name in type(ctx).model_fields if getattr(current, name) != getattr(ctx, name)
    }
    # the pipeline emits extra events before the main one: the probe's first, so the run reads in the order it ran
    events = [probe.event, *events]
    return CheckResult(passed=True, event=events[-1], extra_events=events[:-1], updates=changed)


async def _last_ok_at(ctx: Context) -> float | None:
    """Epoch of the last passed probe, None when there is none; raises when Redis cannot be read."""
    raw = await ctx.services.redis.get(f"{_REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}")
    if raw is None:
        return None
    try:
        return float(raw.decode() if isinstance(raw, bytes) else raw)
    except (TypeError, ValueError):
        return None


async def _stamp_proven(ctx: Context) -> None:
    _PROVEN_SEEN[ctx.executor.uuid] = True
    try:
        await ctx.services.redis.set(f"{_REDIS_PROVEN_PREFIX}:{ctx.executor.uuid}", "1")
    except Exception:
        logger.warning(
            _m("Rental probe's proof could not be written", extra=get_extra_info(ctx.default_extra)), exc_info=True
        )


async def _stamp_last_ok(ctx: Context) -> None:
    try:
        await ctx.services.redis.set(
            f"{_REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}",
            str(time.time()),
            ex=_REDIS_STAMP_TTL_SECONDS,
        )
    except Exception:
        logger.warning(
            _m(
                "Rental probe's interval stamp could not be written",
                extra=get_extra_info(ctx.default_extra),
            ),
            exc_info=True,
        )


async def _clear_last_ok(ctx: Context) -> None:
    try:
        await ctx.services.redis.delete(f"{_REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}")
    except Exception:
        logger.warning(
            _m(
                "Rental probe failed but its interval stamp could not be cleared; the node may skip the next probe",
                extra=get_extra_info(ctx.default_extra),
            ),
            exc_info=True,
        )


@dataclass(frozen=True)
class _Failure:
    step: str
    create_step: str | None = None


# The standing state of a node with no passed probe on record (DAH-7044): a node is first listed by a
# probe that passed, not by cycles that reached no verdict. Never written to Redis; the first pass's
# stamp ends it.
_NEVER_PASSED = _Failure("never_passed")
# The stamp could not be read: whether a pass is on record is unknown, so the node is not scored on it.
_PROOF_UNREADABLE = _Failure("proof_unreadable")
# The last pass proves another machine (revoke_rental_probe_pass): written over the stamp, so it reads as no pass for
# the interval, and unlike _NEVER_PASSED it hides the node even when the validator cannot start a probe (review of
# lio#2515). The next passed probe's stamp ends it.
_PASS_REVOKED_VALUE = "revoked"
_PASS_REVOKED = _Failure("pass_revoked")


# What this process last read of each node's proof (executor uuid -> passed). When Redis cannot be read, a node
# read as unproven stays held and one read as proven keeps its listing; only a node not read since start is unknown.
# shortcut: in-process only, so the first cycle after a validator restart during a Redis outage is still unknown.
_PROVEN_SEEN: dict[str, bool] = {}


async def _proven(ctx: Context) -> bool:
    """Has a probe ever passed on the node? Raises when Redis cannot be read."""
    if await ctx.services.redis.get(f"{_REDIS_PROVEN_PREFIX}:{ctx.executor.uuid}") is not None:
        return True
    # a revocation on record outranks a pass any process remembers: another validator on this Redis (a dry run, or the
    # old one during a deploy) would otherwise write the proof back from its _PROVEN_SEEN (review of lio#2515)
    if await _pass_revoked(ctx):
        return False
    # a pass this process saw whose proof write failed, or one stamped before the proof key existed: the proof is
    # never cleared, so either is proven, and the write is retried best-effort (a failed write proves nothing missing)
    if _PROVEN_SEEN.get(ctx.executor.uuid) or await _last_ok_at(ctx) is not None:
        await _stamp_proven(ctx)
        return True
    return False


async def _unproven_standing(ctx: Context) -> _Failure | None:
    try:
        proven = await _proven(ctx)
        revoked = not proven and await _pass_revoked(ctx)
    except Exception:
        _read_failed(ctx, "its rental probe proof in Redis")
        seen = _PROVEN_SEEN.get(ctx.executor.uuid)
        if seen is None:
            return _PROOF_UNREADABLE
        return None if seen else _NEVER_PASSED
    _PROVEN_SEEN[ctx.executor.uuid] = proven
    if proven:
        return None
    return _PASS_REVOKED if revoked else _NEVER_PASSED


async def _pass_revoked(ctx: Context) -> bool:
    """Was the last pass revoked (revoke_rental_probe_pass)? Raises when Redis cannot be read."""
    raw = await ctx.services.redis.get(f"{_REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}")
    return (raw.decode() if isinstance(raw, bytes) else raw) == _PASS_REVOKED_VALUE


async def _standing_failure(ctx: Context) -> _Failure | None:
    """The last probe's failed step, kept until a probe passes.

    None when there is none or Redis could not be read (logged; this cycle then decides as if none
    stood, which is what today's code does)."""
    unrecorded = _UNRECORDED_FAILURE.get(ctx.executor.uuid)
    try:
        raw = await ctx.services.redis.get(f"{_REDIS_FAILED_PREFIX}:{ctx.executor.uuid}")
    except Exception:
        _read_failed(ctx, "its standing failure in Redis")
        return unrecorded
    if raw is None:
        return unrecorded
    try:
        # keys written on 27 Oct got a day's lifetime; drop it so only a passing probe clears them
        await ctx.services.redis.persist(f"{_REDIS_FAILED_PREFIX}:{ctx.executor.uuid}")
    except Exception:
        _read_failed(ctx, "the lifetime of its standing failure in Redis")
    text = raw.decode() if isinstance(raw, bytes) else str(raw)
    step, _, create_step = text.partition(":")
    return _Failure(step, create_step or None) if step else None


async def has_standing_failure(ctx: Context) -> bool:
    """Does a standing probe failure, or no pass on record, fail this cycle? Not on a node a renter has (_may_probe
    skips it there). VerifyX and the all-cards proof defer on it, leaving the cycle's time to the probe."""
    rented = rental_of_this_node(ctx)
    if rented and rented.pods:
        return False
    if await _standing_failure(ctx) is not None:
        return True
    if not ctx.state.rental_network_usable and await _unproven_standing(ctx) is _NEVER_PASSED:
        # the probe skips this node with its score kept (_may_probe: RentalNetworkCheck already hides it), so
        # VerifyX and the all-cards proof judge it this cycle instead of deferring to a probe that will not run
        return False
    return await _held_unproven(ctx)


async def _held_unproven(ctx: Context) -> bool:
    """No pass on record that the probe could re-prove: never passed, or revoked with an image to probe it with (a
    revoked node whose GPU and driver have no listed image is judged without the probe, see RentalProbeCheck)."""
    standing = await _unproven_standing(ctx)
    if standing is _PASS_REVOKED:
        # below the minimum driver no image is listed, but the provider can upgrade it: still held
        if driver_below_listing_minimum(_node_driver(ctx)):
            return True
        return not (await _default_renter_image(ctx)).none_listed
    return standing is _NEVER_PASSED


async def with_the_unproven_hold(
    ctx: Context, checks: list, events: list, errors: list[dict] | None
) -> list[dict] | None:
    """A run's availability errors, with the listing hold of a node no probe has passed on, or of a free node below the
    minimum NVIDIA driver, when the run ended before the probe (an earlier check failed): its list would otherwise be
    [], which lifts the hold. Unchanged
    for any other node, a rented one, an unreadable record, a pipeline without the probe, or None (the stored
    listing, and the hold the last run left, are kept)."""
    if errors is None or not any(isinstance(check, RentalProbeCheck) for check in checks):
        return errors
    if any(event.check_id == RentalProbeCheck.check_id for event in events):
        return errors
    rented = rental_of_this_node(ctx)
    if rented and rented.pods:
        return errors
    minimum = await _driver_hold(ctx)
    if minimum == _IDLENESS_UNREAD:
        # neither held nor listed again on a failed read: the run's own errors still go, and with none the
        # backend keeps the stored listing
        return errors or None
    if minimum:
        # a free node below the minimum driver stays held however early the run ended
        hold = failed_check_event(False, [_driver_below_minimum_event(ctx, _node_driver(ctx), minimum)])
        return [*errors, hold.model_dump(mode="json")]
    if not await _held_unproven(ctx):
        return errors
    event = render_message(
        Msg.NOT_YET_PROVEN,
        ctx=ctx,
        check_id=RentalProbeCheck.check_id,
        what={"executor_uuid": ctx.executor.uuid, "no_verdict_this_cycle": "the run ended before the probe"},
    )
    return [*errors, failed_check_event(False, [event]).model_dump(mode="json")]


# Failures this process could not write to Redis (executor uuid -> failure): they stand like a recorded one until a
# probe passes, so a cycle without a verdict cannot relist the node on its earlier pass alone.
# shortcut: in-process only, so a validator restart before Redis takes a write forgets it.
_UNRECORDED_FAILURE: dict[str, _Failure] = {}


async def revoke_rental_probe_pass(ctx: Context, why: str) -> bool:
    """The machine may no longer be the one the last probe proved: revoke that pass.

    The node then stands as revoked (`_PASS_REVOKED`): it scores nothing and is hidden until a probe passes on the
    machine it is now, which confirms every listed card as a CUDA device of its model, even on a cycle the
    validator cannot start the probe on. The probe runs on the next idle cycle, this one too when the probe check
    is still ahead. A rented node is left alone as before. A node with no pass on record has nothing to revoke: it
    stays never-passed, so it is still listed only by a probe. True when the pass was dropped.
    """
    # A dry run shares Redis with the live validator, so it leaves the live pass alone.
    if settings.DRY_RUN:
        return False
    try:
        if not await _proven(ctx):
            return False
        # no TTL, like the proof: only a passed probe's stamp ends it; an expiry would
        # hide a node no probe can reach for good
        await ctx.services.redis.set(
            f"{_REDIS_LAST_OK_PREFIX}:{ctx.executor.uuid}", _PASS_REVOKED_VALUE
        )
        # the proof outlives the stamp, so it goes too, or _proven would still read the node as passed
        await ctx.services.redis.delete(f"{_REDIS_PROVEN_PREFIX}:{ctx.executor.uuid}")
        _PROVEN_SEEN[ctx.executor.uuid] = False
    except Exception:
        logger.warning(
            _m(f"Rental probe pass could not be dropped ({why}); the node keeps its last pass",
               extra=get_extra_info(ctx.default_extra)),
            exc_info=True,
        )
        return False
    logger.info(_m(f"Rental probe pass dropped: {why}", extra=get_extra_info(ctx.default_extra)))
    return True


async def revoke_rental_probe_pass_for_card_refusal(ctx: Context, why: str) -> None:
    """A claimed card the all-cards work-proof could not run on revokes the pass at most once per probe interval.

    The same machine refuses the same card every cycle (unenforced, the run does not fail the node), and the probe
    that answers the first refusal proves every listed card in a renter's container. Revoking again on each repeat
    would start a probe every cycle instead of every RENTAL_PROBE_INTERVAL_HOURS (review of lio#2515), so a refusal
    within the interval of the last revocation leaves the pass alone; the interval itself then probes again.
    """
    if settings.DRY_RUN:
        return
    key = f"{_REDIS_CARD_REFUSAL_REVOKED_PREFIX}:{ctx.executor.uuid}"
    try:
        if await ctx.services.redis.get(key) is not None:
            return
    except Exception:
        _read_failed(ctx, "when its pass was last dropped for a refused card")
        return
    if not await revoke_rental_probe_pass(ctx, why):
        return
    try:
        await ctx.services.redis.set(key, str(time.time()), ex=int(settings.RENTAL_PROBE_INTERVAL_HOURS * 3600))
    except Exception:
        logger.warning(
            _m("Rental probe could not record when its pass was dropped for a refused card",
               extra=get_extra_info(ctx.default_extra)),
            exc_info=True,
        )


async def _stamp_failure(ctx: Context, failure: _Failure) -> None:
    # the failure stands until _clear_failure (see _REDIS_FAILED_PREFIX)
    try:
        await ctx.services.redis.set(
            f"{_REDIS_FAILED_PREFIX}:{ctx.executor.uuid}",
            f"{failure.step}:{failure.create_step or ''}",
        )
    except Exception:
        _UNRECORDED_FAILURE[ctx.executor.uuid] = failure
        logger.warning(
            _m(
                "Rental probe failed but the failure could not be recorded; this process holds the node until a pass",
                extra=get_extra_info(ctx.default_extra),
            ),
            exc_info=True,
        )
        return
    _UNRECORDED_FAILURE.pop(ctx.executor.uuid, None)


async def _clear_failure(ctx: Context) -> None:
    _UNRECORDED_FAILURE.pop(ctx.executor.uuid, None)
    try:
        await ctx.services.redis.delete(f"{_REDIS_FAILED_PREFIX}:{ctx.executor.uuid}")
    except Exception:
        logger.warning(
            _m(
                "Rental probe passed but its standing failure could not be cleared; the node fails until it is",
                extra=get_extra_info(ctx.default_extra),
            ),
            exc_info=True,
        )


@dataclass
class _CreateLock:
    """The per-executor create lock the probe holds from its idleness re-read until its create returns."""

    lock: Any
    held: bool

    async def release(self, ctx: Context) -> None:
        if not self.held:
            return
        self.held = False
        try:
            await self.lock.release()
        except Exception:
            # a release past the TTL (LockNotOwnedError) or with Redis gone: the lock is not held anyway
            logger.warning(
                _m(
                    "Rental probe could not release the node's create lock",
                    extra=get_extra_info(ctx.default_extra),
                ),
                exc_info=True,
            )


async def _take_create_lock(ctx: Context) -> _CreateLock | None:
    """The create lock, held or not (a renter's create holds it); None when Redis could not answer."""
    lock = ctx.services.redis.executor_create_lock(ctx.executor.uuid)
    try:
        held = bool(await lock.acquire(blocking=False))
    except Exception:
        _read_failed(ctx, "the node's create lock in Redis")
        return None
    return _CreateLock(lock, held)


async def _rented_meanwhile(ctx: Context, fillers_beside: frozenset[str], started_at: float) -> str | None:
    """How the node was taken while the probe ran, "" when it was not, None when that could not be read.

    "rented": the backend lists a pod on it now, or this validator holds a pending-pod mark for it (a
    renter's create it is running at this moment; the probe's own mark is already cleared when this
    runs), or a renter's create began since `started_at`: one that already failed may have removed the
    probe's container. "given a filler": the backend lists a filler on it now; a filler's create sent meanwhile
    refuses beside `pod_<probe>` (not on its active_container_names) and removes nothing, and its
    pending mark is gone by the time this runs. A filler the probe ran beside (`fillers_beside`) was
    there before it and is not one given meanwhile.
    """
    try:
        rented = await ctx.services.backend.get_all_rented_executors()
    except Exception:
        _read_failed(ctx, "the backend's rented executors after the probe")
        return None
    if rented is None:
        return None
    rented_executor = rental_of_this_node(ctx, rented_data=rented)
    if rented_executor and rented_executor.pods:
        return "rented"
    if set(rented.get_filler_containers(ctx.executor.uuid)) - fillers_beside:
        return "given a filler"
    try:
        if await ctx.services.redis.renting_in_progress(ctx.miner_hotkey, ctx.executor.uuid):
            return "rented"
        create_stamp = await ctx.services.redis.get(create_started_at_key(ctx.miner_hotkey, ctx.executor.uuid))
        if create_stamp is not None and float(create_stamp) >= started_at:
            return "rented"
    except Exception:
        _read_failed(ctx, "its pending-pod marks in Redis after the probe")
        return None
    return ""


def _probe_memory_gb(ctx: Context) -> int | None:
    """The memory limit the backend would send for a whole-node rental: (host RAM less the reserve) in GiB.

    Without it create_container takes the path for a rental sent with no memory limit, which reads host
    RAM and the /dev/nvidia* count, a path no renter's pod takes. None when the
    scraped specs carry no RAM total; create_container then sizes the limit itself as before."""
    from services.docker_service import DockerService  # docker_service imports this package

    total_kib = ((ctx.state.specs or {}).get("ram") or {}).get("total")
    return DockerService._rental_memory_gb(None, int(total_kib)) if total_kib else None


def _probe_payload(
    ctx: Context, *, pod_id: str, image_ref: str, public_key: str, kept_volumes: frozenset[str] = frozenset()
) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey=ctx.miner_hotkey,
        miner_address=ctx.miner_address,
        miner_port=ctx.miner_port,
        executor_id=ctx.executor.uuid,
        pod_id=pod_id,
        docker_image=image_ref,
        user_public_keys=[public_key],
        gpu_uuids=_gpu_uuids(ctx),
        memory_gb=_probe_memory_gb(ctx),
        is_sysbox=ctx.state.sysbox_runtime,
        # the default renter image runs its own sshd; the same flag the backend sets for it
        ships_sshd=True,
        enable_jupyter=False,
        enable_volume_encryption=False,
        available_ports=[
            PayloadPortMapping(internal_port=internal, external_port=external)
            for internal, external in ctx.state.verified_port_pairs
        ],
        pod_mapping=[],
        # no container to protect: the backend lists no pod here, and create_container's `beside_fillers`
        # keeps every filler_* on the node, not only the ones listed at this moment
        active_container_names=[],
        active_volume_names=sorted(kept_volumes),
    )


async def _probe(
    ctx: Context,
    image_ref: str,
    create_lock: _CreateLock,
    *,
    beside_fillers: bool = False,
    kept_volumes: frozenset[str] = frozenset(),
    create_deadline: float = _CREATE_DEADLINE_SECONDS,
) -> _ProbeOutcome:
    """Run the six steps in order; whatever happens, the node and this validator's Redis are left as found.

    1. `_step_container_start`: create the container the way a renter's create does.
    2. `_step_sshd_listen`: wait for sshd's banner on the mapped port.
    3. `_step_ssh_login`: log in with the probe's key, retrying until the deadline, and run `nvidia-smi -L`
       (and EGRESS_PROBE_SCRIPT, under NO_OUTBOUND_INTERNET_CHECK_ENABLED).
    4. `_step_gpu_count`: compare the listed GPUs, and those the container can open, with what the node
       advertises.
    5. `_step_egress`: the container resolved and fetched pypi.org, or the probe fails.
    6. `_step_teardown`: remove the container and the pending-pod mark, whichever step ended the probe.

    A step that ends the probe returns None and says why in `outcome` (a failed step, or an inconclusive
    reason). The teardown runs in `finally`, so it also runs after a raise or a cancel. A probe that
    passed hands its teardown to `run` instead (`outcome.teardown`): it runs after the verdict, off the
    node's first listing (p50 35 s, 5 Nov), see `_teardown_after_verdict`.
    """
    pod_id = str(uuid.uuid4())
    outcome = _ProbeOutcome(pod_id=pod_id)
    private_key, public_key = ctx.services.ssh.generate_keypair()
    log_extra = {**ctx.default_extra, "probe_pod_id": pod_id, "image": image_ref}
    created: ContainerCreated | None = None
    # recorded before the create, so a teardown this process never finishes leaves the stale sweep a record
    _PROBES_IN_FLIGHT[pod_id] = asyncio.current_task()
    await ctx.services.redis.hset(_probe_pods_key(ctx), pod_id, ctx.miner_hotkey)

    try:
        created = await _step_container_start(
            ctx,
            outcome,
            pod_id=pod_id,
            image_ref=image_ref,
            public_key=public_key,
            create_lock=create_lock,
            beside_fillers=beside_fillers,
            kept_volumes=kept_volumes,
            create_deadline=create_deadline,
        )
        if created is None:
            return outcome
        listening = await _step_sshd_listen(ctx, outcome, created)
        if listening is None:
            return outcome
        ssh_port, deadline_at = listening
        login = await _step_ssh_login(ctx, outcome, private_key, ssh_port, deadline_at=deadline_at)
        if login is None:
            return outcome
        _step_gpu_count(ctx, outcome, login, beside_fillers)
        if outcome.failed_step is None:
            _step_egress(ctx, outcome, login)
        if outcome.failed_step is None and outcome.inconclusive_reason is None:
            outcome.teardown = partial(
                _settle, ctx, outcome, created=created, pod_id=pod_id, log_extra=log_extra
            )
        return outcome
    finally:
        if outcome.teardown is None:
            await _step_teardown(ctx, outcome, created=created, pod_id=pod_id, log_extra=log_extra)


async def _step_container_start(
    ctx: Context,
    outcome: _ProbeOutcome,
    *,
    pod_id: str,
    image_ref: str,
    public_key: str,
    create_lock: _CreateLock,
    beside_fillers: bool = False,
    kept_volumes: frozenset[str] = frozenset(),
    create_deadline: float = _CREATE_DEADLINE_SECONDS,
) -> ContainerCreated | None:
    """Step 1: start the container through create_container, the path a renter's pod takes.

    The container's name and volume follow from the pod id (`pod_<id>`, `volume_<id>`), so the
    teardown can remove them by name over the validation shell even when create_container returned
    no ContainerCreated: it failed on the host after `docker_run`, was cut short by its own deadline
    here, raised, or was cancelled by the run's outer timeout (JOB_TIME_OUT), which arrives as
    CancelledError and passes every `except Exception`. The create lock is released as soon as
    create_container returns, raises or is cut short: a renter must wait behind the probe's sweep of
    `pod_*` containers, not behind its sshd wait or teardown. Returns the created container, or None
    when the probe ends here.
    """
    docker = ctx.services.pod_recovery
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            docker.create_container(
                _probe_payload(
                    ctx, pod_id=pod_id, image_ref=image_ref, public_key=public_key, kept_volumes=kept_volumes
                ),
                ctx.executor,
                ctx.config.validator_keypair,
                ctx.executor_ssh_private_key_encrypted,
                beside_fillers=beside_fillers,
                synthetic_probe=True,
            ),
            timeout=create_deadline,
        )
    except TimeoutError:
        outcome.steps.append(
            _Step(
                STEP_CONTAINER_START,
                time.perf_counter() - started,
                False,
                f"create_container did not finish in {int(create_deadline)} s",
            )
        )
        outcome.create_step = "deadline"
        if _create_was_in_rental_egress(pod_id):
            # nothing ran on the container's side yet; the rules step's own verdict is the rental egress guard's
            outcome.inconclusive_reason = "create cut at rental_egress"
        else:
            outcome.failed_step = STEP_CONTAINER_START
        return None
    except asyncio.CancelledError:
        # the run's outer timeout: create_container may have left `pod_<id>` half-made; _settle removes it by name
        outcome.create_step = "cancelled"
        raise
    except (
        Exception
    ) as exc:  # create_container reports its failures; a raise is the validator's own
        outcome.steps.append(
            _Step(STEP_CONTAINER_START, time.perf_counter() - started, False, repr(exc))
        )
        outcome.inconclusive_reason = "create_container raised"
        return None
    finally:
        _create_was_in_rental_egress(pod_id)  # forgotten whichever way the create ended
        await asyncio.shield(create_lock.release(ctx))

    if not isinstance(result, ContainerCreated):
        detail, create_step = _failure_detail(result)
        outcome.steps.append(
            _Step(STEP_CONTAINER_START, time.perf_counter() - started, False, detail)
        )
        outcome.create_step = create_step
        if create_step is None:
            outcome.inconclusive_reason = "create returned a result without a failure step"
        elif create_step in _CREATE_STEPS_BEFORE_THE_HOST:
            outcome.inconclusive_reason = f"create failed on the validator's side at {create_step}"
        elif create_step == _REGISTRY_ACCESS_UNCONFIRMED_STEP:
            outcome.inconclusive_reason = "the image registry did not answer for the probe image"
        elif (create_step, result.step_detail) in _CREATE_REFUSALS_JUDGED_ELSEWHERE:
            outcome.inconclusive_reason = f"create refused at {create_step}"
        else:
            outcome.failed_step = STEP_CONTAINER_START
        return None
    outcome.steps.append(_Step(STEP_CONTAINER_START, time.perf_counter() - started, True))
    return result


def _create_was_in_rental_egress(pod_id: str) -> bool:
    from services.docker_service import probe_create_was_in_rental_egress  # docker_service imports this package

    return probe_create_was_in_rental_egress(pod_id)


async def _step_sshd_listen(
    ctx: Context, outcome: _ProbeOutcome, created: ContainerCreated
) -> tuple[int, float] | None:
    """Step 2: wait for sshd's banner on the mapped port.

    Returns the mapped port and the deadline (a `time.monotonic()` instant) the login retries share
    with this wait: one deadline for the renter's first minute. None when the probe ends here.
    """
    ssh_port = _mapped_ssh_port(created)
    outcome.ssh_port = ssh_port
    if ssh_port is None:
        # generate_portMappings always maps 22 first; a create without it is the validator's mapping
        outcome.steps.append(
            _Step(STEP_SSHD_LISTEN, 0.0, False, "no port mapping for container port 22")
        )
        outcome.inconclusive_reason = "create returned no mapping for container port 22"
        return None

    deadline_seconds = settings.RENTAL_PROBE_SSH_DEADLINE_SECONDS
    deadline_at = time.monotonic() + deadline_seconds
    started = time.perf_counter()
    listen_error = await _wait_for_sshd(
        ctx.executor.address,
        ssh_port,
        deadline_at=deadline_at,
        deadline_seconds=deadline_seconds,
    )
    outcome.steps.append(
        _Step(STEP_SSHD_LISTEN, time.perf_counter() - started, listen_error is None, listen_error)
    )
    if listen_error is not None:
        outcome.failed_step = STEP_SSHD_LISTEN
        return None
    return ssh_port, deadline_at


async def _step_ssh_login(
    ctx: Context, outcome: _ProbeOutcome, private_key: str, ssh_port: int, *, deadline_at: float
) -> _Login | None:
    """Step 3: log in with the probe's key, retrying until the deadline, and run `nvidia-smi -L`.

    Returns the login (with the command's result) for the GPU count, or None when the probe ends here.
    """
    login = await _login_and_list_gpus(
        ctx.executor.address,
        ssh_port,
        private_key,
        deadline_at=deadline_at,
        egress=bool(settings.NO_OUTBOUND_INTERNET_CHECK_ENABLED),
    )
    outcome.steps.append(
        _Step(STEP_SSH_LOGIN, login.login_seconds, login.login_error is None, login.login_detail())
    )
    if login.login_error is not None:
        outcome.failed_step = STEP_SSH_LOGIN
        return None
    return login


def _step_gpu_count(ctx: Context, outcome: _ProbeOutcome, login: _Login, beside_fillers: bool = False) -> None:
    """Step 4: `nvidia-smi -L` inside the container must list the GPUs this node advertises, and the
    container must be able to open each of them (_usable_gpus)."""
    expected = _expected_gpu_count(ctx)
    if login.command_error is not None:
        gpu_ok = False
        detail = f"the GPU check in the container {login.command_error}"
    else:
        smi = login.result
        smi_out = (smi.stdout or "").partition(_DEVICE_NODES_MARK)[0]
        seen = _count_gpus(smi_out)
        short = _usable_gpus(smi.stdout or "", _gpu_details(ctx), beside_fillers).short_of(expected)
        gpu_ok = smi.exit_status == 0 and seen == expected and short is None
        if gpu_ok:
            detail = None
        elif smi.exit_status != 0 or seen != expected:
            summary = (
                f"expected {expected} GPU(s), nvidia-smi -L listed {seen} (exit {smi.exit_status})"
                + (f", {short}" if short else "")
            )[: _TAIL_CHARS - len(_OUTPUT_SEP)] + _OUTPUT_SEP
            # the record keeps the last _TAIL_CHARS of a detail: the summary is cut at its end and the output
            # gets only the room it leaves, so the usable count at its start is never cut off
            room = _TAIL_CHARS - len(summary)
            detail = summary + ((smi.stderr or smi_out or "")[-room:] if room else "")
        else:
            detail = f"expected {expected} GPU(s), nvidia-smi -L listed {seen} but {short}"[:_TAIL_CHARS]
    outcome.steps.append(_Step(STEP_GPU_COUNT, login.command_seconds, gpu_ok, detail))
    if not gpu_ok:
        outcome.failed_step = STEP_GPU_COUNT


def _step_egress(ctx: Context, outcome: _ProbeOutcome, login: _Login) -> None:
    """Step 5: the renter container resolved pypi.org and got an HTTP answer from it.

    No step is recorded when the script did not run (NO_OUTBOUND_INTERNET_CHECK_ENABLED off, the
    session failed, the image has no curl or wget): that is no reading, not a failed one. A no_egress
    reading was re-run once over the same session, and the re-run is the reading.
    """
    if not login.egress_attempted:
        return
    if login.egress_error is not None:
        probe = None
        reason = f"egress script did not run over the SSH session: {login.egress_error}"
    else:
        probe = parse_egress_probe(login.egress_result.stdout or "")
        reason = probe.summary()
    if login.egress_first_reading is not None:
        reason = f"{reason} (first run: {login.egress_first_reading})"
    if probe is None or probe.verdict == "unmeasured":
        logger.info(
            _m(
                "Rental probe egress step reached no verdict",
                extra=get_extra_info({**ctx.default_extra, "reason": reason}),
            )
        )
        return
    ok = probe.verdict == "ok"
    outcome.steps.append(_Step(STEP_EGRESS, login.egress_seconds, ok, None if ok else reason))
    if not ok:
        outcome.failed_step = STEP_EGRESS


def _teardown_deadline_seconds() -> int:
    return _TEARDOWN_DEADLINE_SECONDS + (
        _WIPE_TEARDOWN_EXTRA_SECONDS if settings.POD_VOLUME_WIPE_BEFORE_STOP_ENABLED else 0
    )


async def _step_teardown(
    ctx: Context,
    outcome: _ProbeOutcome,
    *,
    created: ContainerCreated | None,
    pod_id: str,
    log_extra: dict[str, Any],
) -> None:
    """Step 5: `_settle`, run to the end even when the probe's task is cancelled.

    The settle runs as its own task and is awaited to the end: a cancel that lands while it runs
    (the first one, or a second) interrupts only this wait, never the settle, and is re-raised once
    the settle is done so the run still ends as cancelled.
    """
    settle = asyncio.ensure_future(
        _settle(ctx, outcome, created=created, pod_id=pod_id, log_extra=log_extra)
    )
    cancelled = False
    while not settle.done():
        try:
            await asyncio.shield(settle)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()


# Passed probes' teardowns still running: the loop keeps only a weak reference to a task.
_TEARDOWNS_AFTER_VERDICT: set[asyncio.Task] = set()
_TEARDOWN_TASK_PREFIX = "rental-probe-teardown:"


def _teardown_task_name(node: NodeOfMiner) -> str:
    return f"{_TEARDOWN_TASK_PREFIX}{node.miner_hotkey}:{node.executor_id}"


def running_teardown_of_node(node: NodeOfMiner) -> asyncio.Task | None:
    return next((task for task in _TEARDOWNS_AFTER_VERDICT if task.get_name() == _teardown_task_name(node)), None)


# executor uuid -> the teardown of a probe that passed in a cycle with deferred proofs (True once the container is
# removed); the deferred proofs wait on it (DAH-7730)
_TEARDOWN_OF_EXECUTOR: dict[str, asyncio.Task[bool]] = {}
# probe pod id -> the task in this process that still owns its container (the probe's run, then a passed
# probe's teardown); the stale sweep leaves a probe container alone while that task is live
_PROBES_IN_FLIGHT: dict[str, asyncio.Task | None] = {}


def _probe_pods_key(ctx: Context) -> str:
    return f"{RENTAL_PROBE_PODS_PREFIX}{ctx.executor.uuid}"


async def remove_leftover_probe_containers(ctx: Context) -> list[str]:
    """Remove the probe containers this validator recorded on the node and no live task here owns.

    The decision comes only from the validator's own Redis record (written before the create), never from
    the host: a pod_ container without a record is a renter's and is not looked at. A teardown killed with
    its process (a restart) leaves the record, so the container goes on the next sweep. The record is
    cleared once the container and its volume are gone; a record whose container never reached the host
    is cleared the same way (`docker rm` of a missing name leaves nothing).
    """
    key = _probe_pods_key(ctx)
    removed: list[str] = []
    for raw in await ctx.services.redis.hgetall(key) or {}:
        pod_id = raw.decode() if isinstance(raw, bytes) else str(raw)
        owner = _PROBES_IN_FLIGHT.get(pod_id)
        if owner is not None and not owner.done():
            continue
        container_name = f"{POD_CONTAINER_PREFIX}{pod_id}"
        leftover = await _remove_over_shell(ctx, container_name=container_name, volume_name=f"volume_{pod_id}")
        if leftover is not None:
            logger.warning(
                _m(
                    "Leftover rental probe container could not be removed; retried next sweep",
                    extra=get_extra_info({**ctx.default_extra, "probe_pod_id": pod_id, "error": leftover}),
                )
            )
            continue
        await ctx.services.redis.release_pending_pod_ports(ctx.executor.uuid, pod_id)
        await ctx.services.redis.hdel(key, pod_id)
        _PROBES_IN_FLIGHT.pop(pod_id, None)
        removed.append(container_name)
    return removed


def _teardown_after_verdict(ctx: Context, outcome: _ProbeOutcome) -> None:
    """Start a passed probe's teardown in the background; the pass is already recorded.

    The pending-pod mark stays until it ends, so the stale-container sweep leaves the container to it.
    A teardown that does not finish clears the pass stamp, so the next cycle probes the node again, as
    an inconclusive run would; the leftover goes to the by-name removal and the stale-container sweep.
    """
    node = NodeOfMiner.of(ctx.miner_hotkey, ctx.executor.uuid)
    task = asyncio.create_task(_teardown_passed_probe(ctx, outcome), name=_teardown_task_name(node))
    _TEARDOWNS_AFTER_VERDICT.add(task)
    task.add_done_callback(_TEARDOWNS_AFTER_VERDICT.discard)
    _PROBES_IN_FLIGHT[outcome.pod_id] = task
    if _cycle_skipped_a_work_proof(ctx):
        # read (and dropped) at once by run(): a done task holds its context, so nothing else is kept
        _TEARDOWN_OF_EXECUTOR[ctx.executor.uuid] = task


async def wait_for_teardowns_after_verdict(
    miner_hotkey: str, max_seconds: float, executor_id: str | None = None
) -> None:
    """Wait for the miner's background teardowns (an express run: its one node's), so they end before the cycle removes the validator's SSH key.

    A teardown still running when the key goes fails with Permission denied and leaves its container to the
    stale-container sweep. The wait is capped at the teardown's deadline and at max_seconds, the time the miner's job
    has left; a teardown past either is left running.
    """
    if executor_id is None:
        pending = [t for t in _TEARDOWNS_AFTER_VERDICT if t.get_name().startswith(f"{_TEARDOWN_TASK_PREFIX}{miner_hotkey}:")]
    else:
        teardown = running_teardown_of_node(NodeOfMiner.of(miner_hotkey, executor_id))
        pending = [teardown] if teardown else []
    if pending and max_seconds > 0:
        await asyncio.wait(pending, timeout=min(_teardown_deadline_seconds(), max_seconds))


async def _teardown_passed_probe(ctx: Context, outcome: _ProbeOutcome) -> bool:
    """True once the probe's container is removed."""
    try:
        await outcome.teardown()
        step = next((s for s in outcome.steps if s.name == STEP_TEARDOWN), None)
        extra = {**ctx.default_extra, "teardown": step.as_record() if step else None}
        if step is not None and not step.ok:
            await _clear_last_ok(ctx)
            logger.warning(
                _m(
                    "Rental probe teardown after a passed verdict did not finish; the node is probed again next cycle",
                    extra=get_extra_info(extra),
                )
            )
            return False
        logger.info(_m("Rental probe torn down after its verdict", extra=get_extra_info(extra)))
        return True
    except Exception:
        logger.error(
            _m(
                "Rental probe teardown after the verdict failed",
                extra=get_extra_info(ctx.default_extra),
            ),
            exc_info=True,
        )
        return False


async def _settle(
    ctx: Context,
    outcome: _ProbeOutcome,
    *,
    created: ContainerCreated | None,
    pod_id: str,
    log_extra: dict[str, Any],
) -> None:
    """Leave the node and Redis as found.

    A created container goes through delete_container, the renter's unrent path. In every other case
    where the create reached the host (it failed after `ssh_connect`, ran into its deadline, was
    cancelled, or raised), and when the unrent path fails, the container and its volume are removed by
    name over the validation shell. create_container does run `docker rm -fv` itself when a step after
    `docker_run` fails (`cleanup_failed_container_creation`), but that cleanup is best effort: its own
    failure is logged and swallowed, and a cancel or the deadline here skips it. A `pod_<id>` left
    behind holds the GPUs and the verified ports until the stale sweep, so the by-name removal runs
    as the backstop in every path; a name that is already gone costs one shell command. Only a create
    that failed before the host (`_CREATE_STEPS_BEFORE_THE_HOST`) removes nothing. The pending-pod
    mark is cleared in every case. An unrent path that needed the fallback is recorded as a failed
    step: the node served the renter but its unrent path did not finish, so a clean run is
    INCONCLUSIVE (no stamp, probed again next cycle) rather than a pass.
    """
    try:
        if created is None and outcome.create_step in _CREATE_STEPS_BEFORE_THE_HOST:
            await _clear_probe_record(ctx, pod_id)
            return  # the create failed before the validator's SSH session to the host
        started = time.perf_counter()
        teardown_error: str | None = None
        leftover: str | None = None
        if created is not None:
            teardown_error = await _teardown(ctx, created, pod_id)
        if created is None or teardown_error is not None:
            # the names the create used when it returned them; the names it would have used otherwise
            container_name = (
                created.container_name if created is not None else f"{POD_CONTAINER_PREFIX}{pod_id}"
            )
            volume_name = created.volume_name if created is not None else f"volume_{pod_id}"
            leftover = await _remove_over_shell(
                ctx, container_name=container_name, volume_name=volume_name
            )
        if created is None:
            why = f"create ended at {outcome.create_step or 'an unknown step'}"
        else:
            why = teardown_error
        if why is None:
            detail = None
        elif leftover is None:
            # `docker rm -fv` by name exits 0 for a container it removed and 1 "No such container" for
            # one that was already gone; both leave nothing on the node
            detail = f"{why}; docker rm by name over the validation shell left nothing"
        else:
            detail = f"{why}; shell removal failed too: {leftover}"
        outcome.steps.append(
            _Step(
                STEP_TEARDOWN,
                time.perf_counter() - started,
                teardown_error is None and leftover is None,
                detail,
            )
        )
        if leftover is not None:
            logger.warning(
                _m(
                    "Rental probe container could not be removed; the stale-container sweep reaps it",
                    extra=get_extra_info({**log_extra, "error": detail}),
                ),
            )
        else:
            await _clear_probe_record(ctx, pod_id)
        if (
            teardown_error is not None
            and outcome.failed_step is None
            and outcome.inconclusive_reason is None
        ):
            outcome.inconclusive_reason = "teardown did not finish"
    finally:
        # from here the stale sweep may remove what is left, using the record
        _PROBES_IN_FLIGHT.pop(pod_id, None)
        await _remove_pending_pod(ctx, pod_id)


async def _clear_probe_record(ctx: Context, pod_id: str) -> None:
    # a failed clear leaves the record: the stale sweep finds the container gone and clears it then. The ports go first:
    # without the record, a renter's create cannot tell that the claim is the probe's
    try:
        await ctx.services.redis.release_pending_pod_ports(ctx.executor.uuid, pod_id)
        await ctx.services.redis.hdel(_probe_pods_key(ctx), pod_id)
    except Exception:
        logger.warning(
            _m(
                "Rental probe could not clear its probe record",
                extra=get_extra_info({**ctx.default_extra, "probe_pod_id": pod_id}),
            ),
            exc_info=True,
        )


async def _remove_over_shell(ctx: Context, *, container_name: str, volume_name: str) -> str | None:
    """`docker rm -fv <container>` + `docker volume rm <volume>` over the validation shell, and the
    rented-pod cache entry dropped; None when nothing is left on the node."""
    try:
        removed = await asyncio.wait_for(
            ctx.ssh.run(
                DockerCommand.remove_with_volumes(container_name), check=False
            ),
            timeout=_SHELL_COMMAND_TIMEOUT_SECONDS,
        )
        # review: DockerCommand.volume_remove masks its exit with `|| true`; the probe needs the answer
        volume_removed = await asyncio.wait_for(
            ctx.ssh.run(DockerCommand.volume_remove_strict(volume_name), check=False),
            timeout=_SHELL_COMMAND_TIMEOUT_SECONDS,
        )
    except (TimeoutError, asyncssh.Error, OSError) as exc:
        return repr(exc)
    try:
        await ctx.services.redis.remove_rented_machine(ctx.executor, container_name)
    except Exception:
        logger.warning(
            _m(
                "Rental probe could not drop its rented-pod cache entry",
                extra=get_extra_info({**ctx.default_extra, "container_name": container_name}),
            ),
            exc_info=True,
        )
    # `docker rm -f` of a name that does not exist exits 1 with "No such container": nothing left behind.
    # Any other non-zero exit (dockerd down also exits 1) means the container's state is unknown.
    if removed.exit_status != 0 and not reports_missing_container(removed.stderr or "", container_name):
        return f"docker rm exited {removed.exit_status}: {(removed.stderr or '')[-_TAIL_CHARS:]}"
    # the same for the named volume: "no such volume" (either spelling the CLI has used) is nothing
    # left behind, anything else is unknown
    if (
        volume_removed.exit_status != 0
        and "no such volume" not in (volume_removed.stderr or "").lower()
    ):
        return (
            f"docker volume rm exited {volume_removed.exit_status}: "
            f"{(volume_removed.stderr or '')[-_TAIL_CHARS:]}"
        )
    return None


def _failure_detail(result: Any) -> tuple[str, str | None]:
    if isinstance(result, FailedContainerRequest):
        return (result.detail or result.msg or "create failed")[-_TAIL_CHARS:], result.failure_step
    return f"unexpected create result {type(result).__name__}", None


def _mapped_ssh_port(created: ContainerCreated) -> int | None:
    for docker_port, external_port in created.port_maps:
        if docker_port == 22:
            return external_port
    return None


async def _wait_for_sshd(
    host: str, port: int, *, deadline_at: float, deadline_seconds: float
) -> str | None:
    """None once the mapped port answers with sshd's `SSH-2.0` identification line
    (ssh_identification.py, the rule the rented-pod probe uses too), else the last error at the deadline.

    A TCP accept alone proves nothing: docker-proxy accepts on a published port as soon as the
    container exists, before sshd inside it listens (the default image's start.sh runs `service ssh
    start` after its own setup), and closes the connection at once. The banner is sshd's first
    write on every connection, so it is what a renter's client waits for too.
    """
    last_error = "never tried"
    while True:
        try:
            reader, writer = await asyncio.wait_for(
                open_public_connection(host, port, limit=SSH_ID_LINE_MAX),
                timeout=_SSHD_CONNECT_TIMEOUT_SECONDS,
            )
            try:
                banner = await asyncio.wait_for(
                    read_ssh_identification(reader), timeout=_SSHD_BANNER_TIMEOUT_SECONDS
                )
            finally:
                writer.close()
            if is_ssh2_identification(banner):
                return None
            last_error = (
                f"port {port} accepted the connection but sent no SSH banner "
                f"({banner[:40]!r}; docker-proxy answers before sshd listens)"
            )
        except (TimeoutError, OSError) as exc:
            last_error = repr(exc)
        if time.monotonic() >= deadline_at:
            return f"sshd did not answer on port {port} within {deadline_seconds} s: {last_error}"
        await asyncio.sleep(_SSHD_POLL_SECONDS)


@dataclass
class _Login:
    login_error: str | None = None
    login_attempts: int = 0
    command_error: str | None = None
    result: Any = None
    login_seconds: float = 0.0
    command_seconds: float = 0.0
    egress_attempted: bool = False
    egress_error: str | None = None
    egress_result: asyncssh.SSHCompletedProcess | None = None
    egress_seconds: float = 0.0
    # the no_egress reading the re-run replaced
    egress_first_reading: str | None = None

    def login_detail(self) -> str | None:
        if self.login_error is not None:
            return f"{self.login_error} (attempt {self.login_attempts})"
        if self.login_attempts > 1:
            return f"connected on attempt {self.login_attempts}"
        return None


async def _login_and_list_gpus(
    host: str, port: int, private_key: str, *, deadline_at: float, egress: bool = False
) -> _Login:
    """Log in with the probe key the way a renter does and run `nvidia-smi -L` inside the container.

    The connect is retried with backoff until `deadline_at` (the sshd step's deadline, shared): a
    freshly started sshd drops the first connections while it is still forking or under MaxStartups,
    and a renter's client retries too. A refused key (PermissionDenied) is final: the create wrote
    authorized_keys before sshd started, so it will not change. The two phases are reported apart: a
    connection that never opened is the login step's failure, a session that opened but could not run
    the command is the GPU step's.
    """
    login = _Login()
    started = time.perf_counter()
    try:
        pkey = asyncssh.import_private_key(private_key)
    except (ValueError, asyncssh.Error) as exc:  # KeyImportError is a ValueError
        login.login_error = repr(exc)
        login.login_attempts = 1
        login.login_seconds = time.perf_counter() - started
        return login
    while True:
        login.login_attempts += 1
        try:
            conn = await node_ssh_connect(
                host=host,
                port=port,
                username="root",
                client_keys=[pkey],
                known_hosts=None,
                connect_timeout=_SSH_LOGIN_TIMEOUT_SECONDS,
            )
            break
        except asyncssh.PermissionDenied as exc:
            login.login_error = repr(exc)
            login.login_seconds = time.perf_counter() - started
            return login
        except (TimeoutError, asyncssh.Error, OSError) as exc:
            login.login_error = repr(exc)
        backoff = _SSH_LOGIN_BACKOFF_SECONDS[
            min(login.login_attempts, len(_SSH_LOGIN_BACKOFF_SECONDS)) - 1
        ]
        if time.monotonic() + backoff >= deadline_at:
            login.login_seconds = time.perf_counter() - started
            return login
        await asyncio.sleep(backoff)
    login.login_error = None
    login.login_seconds = time.perf_counter() - started
    command_started = time.perf_counter()
    try:
        async with conn:
            login.result = await conn.run(
                GPU_LIST_COMMAND, check=False, timeout=_GPU_CHECK_TIMEOUT_SECONDS
            )
            login.command_seconds = time.perf_counter() - command_started
            if egress:
                await _run_egress_script_rerun_once_on_no_egress(conn, login)
    except (TimeoutError, asyncssh.Error, OSError) as exc:
        if not login.egress_attempted:
            login.command_error = (
                f"did not finish within {_GPU_CHECK_TIMEOUT_SECONDS} s"
                if isinstance(exc, TimeoutError)
                else f"did not run over the SSH session: {exc!r}"
            )
        elif login.egress_result is None and login.egress_error is None:
            login.egress_error = repr(exc)
    if not login.command_seconds:
        login.command_seconds = time.perf_counter() - command_started
    return login


async def _run_egress_script_rerun_once_on_no_egress(
    conn: asyncssh.SSHClientConnection, login: _Login
) -> None:
    """Fill the login's egress fields; one transient miss is not a verdict, so a no_egress run is re-run."""
    login.egress_attempted = True
    egress_started = time.perf_counter()
    try:
        login.egress_result = await _run_egress_script(conn)
        first = parse_egress_probe(login.egress_result.stdout or "")
        if first.verdict == "no_egress":
            login.egress_first_reading = first.summary()
            login.egress_result = await _run_egress_script(conn)
    except (TimeoutError, asyncssh.Error, OSError) as exc:
        login.egress_error = repr(exc)
    login.egress_seconds = time.perf_counter() - egress_started


async def _run_egress_script(conn: asyncssh.SSHClientConnection) -> asyncssh.SSHCompletedProcess:
    return await conn.run(
        f"sh -c {shlex.quote(EGRESS_PROBE_SCRIPT)}",
        check=False,
        timeout=_EGRESS_TIMEOUT_SECONDS,
    )


def _count_gpus(nvidia_smi_output: str) -> int:
    return sum(1 for line in nvidia_smi_output.splitlines() if line.startswith("GPU "))


@dataclass(frozen=True)
class _UsableGpus:
    """What a process in the renter container can open: the GPU device nodes it was given (only those of
    its listed cards when the kernel's minors are readable) and how many listed GPUs CUDA confirmed as
    working devices of the listed model (None: no reading), with why the others were not."""

    device_nodes: int
    cuda_confirmed: int | None
    cuda_error: str | None
    unknown_uuids: int = 0
    cut_short: bool = False
    cuda_problems: tuple[str, ...] = ()

    def short_of(self, expected: int) -> str | None:
        """Every shortfall found, after the count of listed GPUs the container can use."""
        reasons = []
        if self.cut_short:
            # no CUDA result was read, so this is no CUDA failure
            reasons.append("the probe output ended before the CUDA section")
        if self.unknown_uuids:
            reasons.append(
                f"the container has {self.unknown_uuids} nvidia-smi GPU UUID(s) the kernel driver "
                "does not know"
            )
        if self.device_nodes < expected:
            reasons.append(
                f"the container has {self.device_nodes} usable GPU device node(s) (/dev/nvidiaN)"
            )
        if self.cuda_error is not None:
            reasons.append(f"CUDA failed to start ({self.cuda_error})")
        elif self.cuda_confirmed is not None and self.cuda_confirmed < expected:
            shown = self.cuda_problems[:_SHOWN_CUDA_PROBLEMS]
            more = len(self.cuda_problems) - len(shown)
            reasons.append(
                f"CUDA confirmed {self.cuda_confirmed} as working devices of the listed model ("
                + "; ".join(shown)
                + (f"; {more} more" if more > 0 else "")
                + ")"
            )
        if not reasons:
            return None
        # cut short: the device node and CUDA readings are incomplete, so no card is confirmed
        cuda = expected if self.cuda_confirmed is None else self.cuda_confirmed
        unread = self.cut_short or self.cuda_error is not None
        usable = 0 if unread else min(self.device_nodes, cuda, expected)
        return f"{usable} of {expected} GPU(s) confirmed usable: {'; '.join(reasons)}"


# the record keeps _TAIL_CHARS of a detail: a few problems name the failure, the rest are counted
_SHOWN_CUDA_PROBLEMS = 3
# CUDA reports a little less memory than NVML (the driver's reserve); another model is far off
_MEMORY_TOLERANCE = 0.1
_CUDA_SOURCES = {"cuda": "CUDA", "torch": "PyTorch"}


def _listed_gpus(smi_text: str, details: list[dict] | None) -> dict[str, tuple[str | None, float | None]]:
    """Each listed GPU's UUID with the name and memory (MiB) a CUDA device of it must report. The name is
    NVML's in the container (the same driver's spelling), else the listing's."""
    smi_names = dict(
        (uuid, name.strip())
        for name, uuid in re.findall(r"^GPU \d+: (.+?) \(UUID: (GPU-[0-9a-fA-F-]+)\)", smi_text, re.MULTILINE)
    )
    if not details:
        return {uuid: (name, None) for uuid, name in smi_names.items()}
    listed = {}
    for d in details:
        if not isinstance(d, dict) or not d.get("uuid"):
            continue
        try:
            memory = float(d.get("capacity")) or None
        except (TypeError, ValueError):
            memory = None
        listed[d["uuid"]] = (smi_names.get(d["uuid"]) or d.get("name"), memory)
    return listed


def _confirm_cuda_devices(
    lines: list[str], listed: dict[str, tuple[str | None, float | None]], beside_fillers: bool = False
) -> tuple[int, tuple[str, ...]]:
    """How many listed GPUs every CUDA source (the driver API, and PyTorch when the image has it) confirmed
    as a distinct working device of the listed model, and why the others were not."""
    confirmed = set(listed)
    problems: list[str] = []
    for source, label in _CUDA_SOURCES.items():
        rows = [line.split("\t") for line in lines if line.startswith(f"{source}\t")]
        if not rows:
            continue
        seen: dict[str, int] = {}
        matched = set()
        for row in rows:
            if len(row) >= 4 and row[2] == "error":
                problems.append(f"{label} device {row[1]} failed: {row[3][:80]}")
            elif len(row) >= 6 and row[2] in ("ok", "busy"):
                uuid, memory, name = row[3], row[4], row[5]
                seen[uuid] = seen.get(uuid, 0) + 1
                if uuid not in listed:
                    problems.append(f"{label} device {row[1]} is {uuid}, no listed GPU")
                    continue
                want_name, want_memory = listed[uuid]
                if not memory.isdigit():
                    problems.append(f"{label} device {row[1]} ({uuid}) reported no readable memory size")
                elif want_name and name != want_name:
                    problems.append(f"{label} device {row[1]} ({uuid}) is a {name!r}, listed as {want_name!r}")
                elif want_memory and abs(int(memory) - want_memory) > want_memory * _MEMORY_TOLERANCE:
                    problems.append(
                        f"{label} device {row[1]} ({uuid}) has {memory} MiB, listed with {want_memory:.0f} MiB"
                    )
                elif row[2] == "busy" and not beside_fillers:
                    problems.append(f"{label} device {row[1]} ({uuid}) has no free memory and no filler runs beside")
                else:
                    # busy beside a filler: the filler holds that memory; the device's identity still had to match
                    matched.add(uuid)
        twice = {uuid for uuid, n in seen.items() if n > 1}
        if twice:
            # two devices behind one UUID are one card: it counts once, the listed cards it hides are missing
            problems.append(f"{label} reports {len(twice)} GPU UUID(s) on more than one device")
        missing = len(set(listed) - set(seen))
        if missing:
            problems.append(f"{missing} listed GPU(s) are no {label} device")
        confirmed &= matched
    return len(confirmed), tuple(problems)


def _usable_gpus(output: str, details: list[dict] | None = None, beside_fillers: bool = False) -> _UsableGpus:
    """Parse GPU_LIST_COMMAND's sections against the listed GPUs (`details`; none: the container's
    nvidia-smi listing). A missing section reads as nothing usable: the command always prints its marks,
    so output without them did not come from it."""
    smi_text, _, rest = output.partition(_DEVICE_NODES_MARK)
    nodes_text, _, rest = rest.partition(_GPU_MINORS_MARK)
    minors_text, _, rest = rest.partition(_MIG_MODE_MARK)
    mig_text, cuda_mark, cuda_text = rest.partition(_CUDA_DEVICES_MARK)
    node_minors = {
        int(minor, 16)
        for major, minor in re.findall(r"^/dev/nvidia\d+ ([0-9a-f]+):([0-9a-f]+)$", nodes_text, re.MULTILINE)
        if int(major, 16) == _NVIDIA_MAJOR
    }
    kernel_minors = _parse_uuid_minor_csv(minors_text)
    smi_uuids = re.findall(r"\(UUID: (GPU-[0-9a-fA-F-]+)\)", smi_text)
    unknown = 0
    if kernel_minors:
        # linked by UUID -> kernel minor -> /dev/nvidiaN: the nvidia-smi index is not the minor on every host,
        # and a UUID the kernel does not list is no card the driver gave this container
        unknown = sum(1 for uuid in smi_uuids if uuid not in kernel_minors)
        usable = len({kernel_minors[uuid] for uuid in smi_uuids if uuid in kernel_minors} & node_minors)
    else:
        usable = len(node_minors)
    if not cuda_mark:
        # the command prints every mark, the CUDA one last: without it the output was cut short
        return _UsableGpus(usable, None, None, unknown, cut_short=True)
    lines = [line.strip("\r") for line in cuda_text.strip().splitlines() if line.strip()]
    if not lines:
        # an image without python3: no reading; the device nodes decide
        return _UsableGpus(usable, None, None, unknown)
    if lines[0] == f"error {_NO_LIBCUDA}":
        # no renter process can use a GPU without the driver library, whatever the device nodes say
        return _UsableGpus(usable, None, _NO_LIBCUDA, unknown)
    if re.search(r"^\s*Enabled\s*$", mig_text, re.MULTILINE):
        # CUDA enumerates MIG instances, not cards
        return _UsableGpus(usable, None, None, unknown)
    if not lines[0].startswith("cuda\tcount\t"):
        return _UsableGpus(usable, None, lines[0][:80], unknown)
    confirmed, problems = _confirm_cuda_devices(lines, _listed_gpus(smi_text, details), beside_fillers)
    return _UsableGpus(usable, confirmed, None, unknown, cuda_problems=problems)


async def _teardown(ctx: Context, created: ContainerCreated, pod_id: str) -> str | None:
    docker = ctx.services.pod_recovery
    try:
        deleted = await asyncio.wait_for(
            docker.delete_container(
                ContainerDeleteRequest(
                    miner_hotkey=ctx.miner_hotkey,
                    miner_address=ctx.miner_address,
                    miner_port=ctx.miner_port,
                    executor_id=ctx.executor.uuid,
                    pod_id=pod_id,
                    container_name=created.container_name,
                    local_volume=created.volume_name,
                ),
                ctx.executor,
                ctx.config.validator_keypair,
                ctx.executor_ssh_private_key_encrypted,
            ),
            timeout=_teardown_deadline_seconds(),
        )
    except TimeoutError:
        return f"delete_container did not finish in {_teardown_deadline_seconds()} s"
    except Exception as exc:
        return repr(exc)
    if isinstance(deleted, ContainerDeleted):
        return None
    detail, _ = _failure_detail(deleted)
    return detail


async def _remove_pending_pod(ctx: Context, pod_id: str) -> None:
    # create_container marks the pod pending (miner_service declines a second create of the SAME pod id
    # while it stands); the backend's rent-finished request clears it for a renter, so the probe clears
    # its own
    try:
        await ctx.services.redis.remove_pending_pod(ctx.miner_hotkey, ctx.executor.uuid, pod_id)
    except Exception:
        logger.warning(
            _m(
                "Rental probe could not clear its pending pod",
                extra=get_extra_info({**ctx.default_extra, "probe_pod_id": pod_id}),
            ),
            exc_info=True,
        )


_HOST_KEY_REMEDIATION = (
    "The validator could not start a renter container on this node because the executor has not "
    "reported its SSH host key. Check that the executor is running and up to date, then restart it "
    "(`docker restart executor-executor-1`) so it reports the key again."
)


def _remediation(failure: _Failure, *, ssh_port: int | None, expected_gpus: int) -> str:
    if failure.create_step == "docker_sdk_ssh_host_key":
        return _HOST_KEY_REMEDIATION
    template = _REMEDIATION_BY_STEP.get(failure.step, "")
    return template.format(
        create_step=failure.create_step or "unknown",
        port=ssh_port if ssh_port is not None else "?",
        deadline=settings.RENTAL_PROBE_SSH_DEADLINE_SECONDS,
        expected=expected_gpus,
    )
