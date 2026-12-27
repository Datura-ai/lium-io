from __future__ import annotations

from dataclasses import replace

from incentive.config import BASE_GPU_MAP

from ..messages import GraceHostArchMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental

GRACE_MODULE_GPU_FAMILIES = frozenset({"GB200", "GB300"})
# A pod reaches the other trays of its NVL72 rack over NVLink only through an IMEX channel (nvidia_devices.py forwards
# it to a whole-host rental), so a tray without one reports no domain.
NVLINK_DOMAIN_COMMAND = (
    "ls /dev/nvidia-caps-imex-channels/channel* >/dev/null 2>&1 && "
    "nvidia-smi --query-gpu=fabric.state,fabric.clusterUuid,fabric.cliqueId --format=csv,noheader"
)


def parse_nvlink_domain(stdout: str) -> str | None:
    """`<cluster uuid>:<clique id>` when every GPU of the tray is registered in one NVLink domain, else None."""
    rows = {tuple(cell.strip() for cell in line.split(",")) for line in stdout.splitlines() if line.strip()}
    if len(rows) != 1 or len(row := rows.pop()) != 3:
        return None
    state, cluster_uuid, clique_id = row
    # "N/A" on a GPU without a fabric, all zeros before the Fabric Manager set it
    if state.lower() != "completed" or not clique_id.isdigit() or not cluster_uuid.strip("0-") or "N/A" in cluster_uuid:
        return None
    return f"{cluster_uuid.lower()}:{clique_id}"


class GraceHostArchCheck:
    """GB200/GB300 are Grace modules, so their host is aarch64. Before the rented short-circuit.
    Fatal on an idle node and takes it off the market; under a live rental only reported, so the renter's pod is not touched."""

    check_id = "gpu.validate.grace_host_arch"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        gpu_model = ctx.state.gpu_model
        machine_arch = (ctx.state.specs or {}).get("machine_arch")
        what = {"gpu_model": gpu_model, "machine_arch": machine_arch}
        is_grace_gpu = BASE_GPU_MAP.get(gpu_model) in GRACE_MODULE_GPU_FAMILIES
        if not is_grace_gpu or machine_arch == "aarch64":
            updates = {}
            if is_grace_gpu:
                read = await ctx.runner.run(NVLINK_DOMAIN_COMMAND, timeout=20, retryable=False)
                what["nvlink_domain"] = parse_nvlink_domain(read.stdout) if read.success else None
                specs = {**ctx.state.specs, "nvlink_domain": what["nvlink_domain"]}
                updates["state"] = replace(ctx.state, specs=specs)
            event = render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=True, event=event, updates=updates)
        if has_live_rental(ctx):
            event = render_message(
                Msg.REJECTED_WHILE_RENTED, ctx=ctx, check_id=self.check_id, what=what
            )
            return CheckResult(passed=True, event=event)
        event = render_message(Msg.REJECTED, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=False, event=event, updates={"clear_verified_job_info": True})
