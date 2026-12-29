from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any, Literal

EGRESS_PROBE_HOST = "pypi.org"
# 325 bytes, asked for headers only: https://pypi.org/simple/ is 46 MB, and busybox wget's -T is a read
# timeout, not a total one
EGRESS_PROBE_URL = "https://pypi.org/robots.txt"
EGRESS_FETCH_TIMEOUT_SECONDS = 10
EGRESS_PROBE_MARKER = "lium_egress"
# the per-cycle check prints `lium_net i=<n> name=<network>` before each network's probe output
EGRESS_NETWORK_MARKER = "lium_net"
_TAIL_CHARS = 300

# Per target (`p <name> <host> <url>`): `getent hosts <host> && curl -sS -m 10 -o /dev/null -I -w '%{http_code}' <url>`,
# in stages so the verdict says which one failed. POSIX sh: the rental probe runs it in the renter image (curl, or
# busybox wget where there is no curl), the per-cycle check in a pinned busybox image. curl's -m is a total deadline;
# wget has none (-T is per read), so it runs under `timeout` wherever the image has one. An image without getent goes
# straight to the fetch, whose own resolution then decides. Each marker line names its target (ep=). Exit 0 always:
# the marker lines are the answer.
_EGRESS_PROBE_FUNCTION = (
    "p() { code=; "
    "if command -v getent >/dev/null 2>&1; then "
    f'if ! getent hosts "$2" >/dev/null 2>&1; then echo "{EGRESS_PROBE_MARKER} ep=$1 dns=fail"; return 0; fi; '
    f'echo "{EGRESS_PROBE_MARKER} ep=$1 dns=ok"; fi; '
    "if command -v curl >/dev/null 2>&1; then tool=curl; "
    f"code=$(curl -sS -m {EGRESS_FETCH_TIMEOUT_SECONDS} -o /dev/null -I -w '%{{http_code}}' \"$3\" "
    "2>/tmp/lium_egress.err); "
    "elif command -v wget >/dev/null 2>&1; then tool=wget; "
    f"bound=; if command -v timeout >/dev/null 2>&1; then bound='timeout {EGRESS_FETCH_TIMEOUT_SECONDS}'; fi; "
    f"code=$($bound wget -S --spider -T {EGRESS_FETCH_TIMEOUT_SECONDS} \"$3\" 2>/tmp/lium_egress.err; "
    "awk '/^ *HTTP\\//{c=$2} END{print c}' /tmp/lium_egress.err); "
    "else tool=none; fi; "
    f'echo "{EGRESS_PROBE_MARKER} ep=$1 tool=$tool http=${{code:-000}}"; '
    "tail -c 300 /tmp/lium_egress.err 2>/dev/null; }"
)


def egress_probe_script(targets: tuple[tuple[str, str, str], ...]) -> str:
    """The probe over (name, host, url) targets, one after another."""
    calls = [f"p {name} {host} {shlex.quote(url)}" for name, host, url in targets]
    return "; ".join([_EGRESS_PROBE_FUNCTION, *calls, "exit 0"])


EGRESS_PROBE_TARGETS: tuple[tuple[str, str, str], ...] = (("pypi", EGRESS_PROBE_HOST, EGRESS_PROBE_URL),)
EGRESS_PROBE_SCRIPT = egress_probe_script(EGRESS_PROBE_TARGETS)

Verdict = Literal["ok", "no_egress", "unmeasured"]


@dataclass(frozen=True)
class EgressProbe:
    """What one run of the probe said. `unmeasured` is no verdict: the probe itself did not run."""

    verdict: Verdict
    reason: str
    tool: str | None = None
    http_code: str | None = None
    detail: str | None = None

    def as_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"verdict": self.verdict, "reason": self.reason}
        if self.tool:
            record["tool"] = self.tool
        if self.http_code:
            record["http_code"] = self.http_code
        if self.detail:
            record["detail"] = self.detail[-_TAIL_CHARS:]
        return record

    def summary(self) -> str:
        text = f"{self.reason} ({self.tool or 'no tool'}, http {self.http_code or '000'})"
        return f"{text}: {self.detail[-_TAIL_CHARS:]}" if self.detail else text


def _target_verdict(fields: dict[str, str], detail: str | None) -> EgressProbe:
    if fields.get("dns") == "fail":
        return EgressProbe("no_egress", "dns_failed", detail=detail)
    tool = fields.get("tool")
    if tool is None:
        return EgressProbe("unmeasured", "no_probe_output", detail=detail)
    if tool == "none":
        return EgressProbe("unmeasured", "no_fetch_tool", tool=tool, detail=detail)
    code = fields.get("http") or "000"
    if code.isdigit() and 100 <= int(code) <= 599:
        # any HTTP answer is egress; how fast it came is the speed rule's business
        return EgressProbe("ok", "http_response", tool=tool, http_code=code)
    return EgressProbe("no_egress", "no_http_response", tool=tool, http_code=code, detail=detail)


def parse_egress_probe(stdout: str, targets: int = 1) -> EgressProbe:
    """One network's reading: ok when any target answered; no_egress only when all `targets` were read and none
    answered; a probe cut short before that is no reading."""
    by_target: dict[str, dict[str, str]] = {}
    other_lines: list[str] = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if line.startswith(f"{EGRESS_PROBE_MARKER} "):
            tokens = dict(t.partition("=")[::2] for t in line[len(EGRESS_PROBE_MARKER) :].split())
            by_target.setdefault(tokens.pop("ep", ""), {}).update(tokens)
        elif line:
            other_lines.append(line)
    detail = "\n".join(other_lines)[-_TAIL_CHARS:] or None

    probes = [_target_verdict(fields, detail) for fields in by_target.values()] or [_target_verdict({}, detail)]
    for probe in probes:
        if probe.verdict == "ok":
            return probe
    if len(by_target) >= targets and all(p.verdict == "no_egress" for p in probes):
        return probes[0]
    return next(
        (p for p in probes if p.verdict == "unmeasured"), EgressProbe("unmeasured", "cut_short", detail=detail)
    )


def parse_egress_networks(stdout: str, count: int, targets: int) -> list[tuple[str, EgressProbe]]:
    """Each of `count` networks' reading from one command; a network with no section is no reading."""
    sections: dict[str, tuple[str, list[str]]] = {}
    current = None
    for line in (stdout or "").splitlines():
        if line.strip().startswith(f"{EGRESS_NETWORK_MARKER} "):
            tokens = dict(t.partition("=")[::2] for t in line.split()[1:])
            current = tokens.get("i", "")
            sections[current] = (tokens.get("name", ""), [])
        elif current is not None:
            sections[current][1].append(line)
    readings = []
    for i in (str(n) for n in range(count)):
        name, lines = sections.get(i, ("", []))
        readings.append((name or f"#{i}", parse_egress_probe("\n".join(lines), targets)))
    return readings
