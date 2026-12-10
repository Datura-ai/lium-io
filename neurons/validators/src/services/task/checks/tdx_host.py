from __future__ import annotations

import re
from dataclasses import replace

from ..messages import MessageTemplate, TdxHostMessages as Msg, render_message
from ..pipeline import CheckResult, Context

# CPU model name patterns for TDX-capable Intel processors.
# Source: Intel TDX Enabling Guide — supported CPU families at silicon level,
# independent of BIOS enablement or kernel module state.
#
#  • 4th/5th Gen Xeon Scalable (Sapphire + Emerald Rapids):
#      Platinum 8400-8999, Gold 6400-6999 series
#  • Intel Xeon 6 (Granite Rapids P-core + Sierra Forest E-core):
#      "Xeon 6NNNx" naming convention
# Separator pattern that tolerates the "(R)" trademark token between words.
# Real lscpu output uses "Xeon(R) Platinum" rather than "Xeon Platinum".
_SEP = r"(?:\s*\(R\))?\s+"

_TDX_CAPABLE_PATTERNS: list[re.Pattern] = [
    # Intel Xeon 6 series (Granite Rapids P-core + Sierra Forest E-core),
    # e.g. "Intel(R) Xeon(R) 6980P", "Intel(R) Xeon(R) 6766E".
    re.compile(r"Xeon" + _SEP + r"6\d{3}", re.IGNORECASE),
    # 4th/5th Gen Xeon Scalable — Platinum 8400+,
    # e.g. "Intel(R) Xeon(R) Platinum 8592+", "Intel(R) Xeon(R) Platinum 8490H".
    re.compile(r"Xeon" + _SEP + r"Platinum" + _SEP + r"8[4-9]\d{2}", re.IGNORECASE),
    # 4th/5th Gen Xeon Scalable — Gold 6400+,
    # e.g. "Intel(R) Xeon(R) Gold 6442Y", "Intel(R) Xeon(R) Gold 6554S".
    re.compile(r"Xeon" + _SEP + r"Gold" + _SEP + r"6[4-9]\d{2}", re.IGNORECASE),
    # 4th/5th Gen Xeon W, e.g. "Intel(R) Xeon(R) w9-3496X".
    re.compile(r"Xeon" + _SEP + r"W[579]-[23][4-9]\d{2}", re.IGNORECASE),
]

# In a TDX guest lscpu has no marketing name and prints the raw CPUID as "family/model" in hex
# ("06/cf" on the H200 CVMs, "06/ad" on the B200). One model id per generation the name patterns
# above accept, from arch/x86/include/asm/intel-family.h: SPR 8f, EMR cf, GNR ad, GNR-D ae, SRF af.
# The scrape now names it ("Intel Xeon 6 (Granite Rapids), CPUID 06/ad"), keeping the raw id at the end.
_TDX_CAPABLE_RAW_CPUID = re.compile(r"(?:^|CPUID)\s*0*6/(?:8f|cf|ad|ae|af)\s*$", re.IGNORECASE)


class TdxHostCheck:
    """Determine whether the executor's CPU silicon supports Intel TDX.

    Reads the CPU model already collected by MachineSpecScrapeCheck from
    specs["cpu"]["model"] — no additional SSH commands are issued.

    This is a silicon-level hardware property: it is True if the CPU belongs
    to a TDX-capable generation (4th/5th Gen Xeon Scalable or Intel Xeon 6),
    regardless of how BIOS or the kernel is configured.

    Always returns passed=True and records tdx_host_supported in specs.
    """

    check_id = "host.detect.tdx"
    replays_after_session_drop = True
    fatal = False

    @staticmethod
    def is_tdx_capable(cpu_model: str) -> bool:
        """Return True if the model name or raw CPUID belongs to a TDX-capable Intel processor."""
        if _TDX_CAPABLE_RAW_CPUID.search(cpu_model):
            return True
        return any(p.search(cpu_model) for p in _TDX_CAPABLE_PATTERNS)

    @classmethod
    def capability_message(cls, specs: dict) -> tuple[MessageTemplate, dict]:
        cpu_model = (specs.get("cpu") or {}).get("model") or ""
        supported = cls.is_tdx_capable(cpu_model)
        return Msg.TDX_SUPPORTED if supported else Msg.TDX_NOT_SUPPORTED, {
            "cpu_model": cpu_model, "tdx_host_supported": supported,
        }

    async def run(self, ctx: Context) -> CheckResult:
        template, what = self.capability_message(ctx.state.specs)
        updated_specs = {**ctx.state.specs, "tdx_host_supported": what["tdx_host_supported"]}
        event = render_message(template, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event, updates={"state": replace(ctx.state, specs=updated_specs)})
