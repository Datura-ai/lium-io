"""The rental egress rules: running rental containers cannot reach link-local 169.254/16, except DNS (port 53).

One source for both sides. The executor applies the rules itself (at start, when the rental network is created
and when a rental container starts, then every ``APPLY_INTERVAL_SECONDS``), and the validator reads them back; for
an executor that does not advertise ``RENTAL_EGRESS_CAPABILITY`` the validator still applies them over SSH. Every
command runs inside the executor container either way (privileged, ``pid: host``), so both sides run the same
strings, and ``run`` is whatever executes one there: the validator's SSH session or the executor's own shell. It
returns an object with ``exit_status``, ``stdout`` and ``stderr``.

Builds drop egress to blocked ranges through host DOCKER-USER rules. These rules use the host's own iptables in the
host's namespaces (``nsenter -t 1 -m -n -r``), so they need no image and no registry. The shell, lock and time bound
are the executor's: only iptables runs in the host root, which may have no ``/bin/sh`` or ``timeout``. An executor
that cannot (not root, no host PID 1, a missing tool) runs the same script in the alpine helper container, privileged
with the host's PIDs, through the dockerd it already uses. Traffic entering from the ``lium-rentals`` bridge, from
every pod's own bridge (``lium-rentals-<pod>``, labelled ``POD_NETWORK_LABEL=pod``, its pod running or not) and from a
running legacy rental still on another network (the default bridge; a running pod is never moved), to link-local
169.254/16 is dropped, except DNS (port 53), because a rental container's embedded resolver forwards from the
container's network namespace and some hosts use a link-local resolver.

- Reconciled, not accumulated: the rules live in our own chain, rebuilt each run from what the host shows now and
  swapped in, so a recreated rental network or an ended legacy pod leaves no rule behind. The rental bridge is
  matched by interface, not subnet: a subnet Docker later gives an unrelated network is never caught.
- One host lock and a rule generation: a run applies only if no other run (either side's) changed the rules since its
  inventory, so an older view never replaces newer rules; it reads the host again instead.
- Back after a reboot before dockerd starts a container: every apply also writes the rule set to the host and a
  ``docker.service`` drop-in that runs it first.
- No DOCKER-USER chain: an apply creates it with the host's own iptables. Only a host without any iptables fails the
  apply (exit 3, ``NO_IPTABLES``); a read reports ``NO_DOCKER_USER``. Both are fail-open for the periodic runs.
- DOCKER-USER sees forwarded traffic only: Docker's embedded DNS, published ports, container-to-container traffic
  on the subnet and the validator's inbound SSH are unaffected.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import shlex
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# What `/version` lists when the executor applies these rules itself; the validator then only reads them. /2: its
# rules drop every METADATA_CIDRS range; an executor listing only /1 drops link-local alone, so the validator applies.
RENTAL_EGRESS_CAPABILITY = "rental_egress/2"
# Still listed by a /2 executor, so a validator not yet updated only reads its fuller set and never rewrites it smaller.
RENTAL_EGRESS_CAPABILITY_V1 = "rental_egress/1"
RENTAL_NETWORK_NAME = "lium-rentals"
# marks a rental's own bridge (``lium-rentals-<pod>``): every one of them is in the rules, its pod started or not
POD_NETWORK_LABEL = "io.lium.network"
# A create on a capable executor asks it to write the rules now, before the container exists: this path, signed
# with the validator hotkey over "<purpose>:<miner hotkey>:<timestamp>", answered once the apply has run.
RENTAL_EGRESS_APPLY_PATH = "/rental_egress/apply"
RENTAL_EGRESS_APPLY_PURPOSE = "rental_egress_apply_request"
# The create's step_detail when its rental_egress step read the rules back missing (not any other refusal there)
RULES_MISSING_STEP_DETAIL = "rental egress rules read back missing"
# Pod and filler containers, labelled or created before the label (__prev/__stopped: a pod kept across a move).
RENTAL_CONTAINER_NAME = re.compile(
    r"^(?:pod|filler)_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?:__prev|__stopped)?$"
)
# What a read says (exit 3) on a host without a DOCKER-USER chain: fail-open, nothing to retry.
NO_DOCKER_USER = "no DOCKER-USER chain"
# What an apply says (exit 3) on a host without any iptables: fail-open, nothing to retry.
NO_IPTABLES = "no iptables"
# What an apply reports on stdout when its iptables cannot list FORWARD: the drops are still written, our drop-only
# FORWARD jump goes first (it lets nothing through), and a missing jump to DOCKER-USER is appended, behind the host's rules.
FORWARD_UNLISTED = "FORWARD not listed"

Runner = Callable[[str], Awaitable[Any]]

APPLY_INTERVAL_SECONDS = 10 * 60
HELPER_TIMEOUT_SECONDS = 90
# RFC1918 is not blocked: multi-node clusters and provider LANs use private addresses.
# The IPv4 link-local /16 that holds the cloud metadata address.
LINK_LOCAL_CIDR = str(ipaddress.ip_network("169.254.169.254/16", strict=False))
# Every cloud metadata address a rental is kept off: link-local, and the two clouds whose metadata sits outside it
# (Azure's wire server, also its DNS, so DNS stays open as for link-local; Alibaba's metadata). Every read-back of a
# chain or boot copy only this release writes requires all of them; the first boot copy, which a /1 executor also
# rewrites, is held to link-local. An executor whose helper predates these lists only RENTAL_EGRESS_CAPABILITY_V1 and
# is applied to.
METADATA_CIDRS = (LINK_LOCAL_CIDR, "168.63.129.16/32", "100.100.100.200/32")


# Two chains used in turn: the new set is built in the idle one and swapped in, so there is no unguarded gap.
# Written only by the host's own iptables (DAH-6737): the earlier LIUM-RENTAL-EGRESS-A/B were also written by the
# helper image's newer iptables-nft, and a host's older iptables-nft refuses to read or flush a chain a newer one wrote
# ("is incompatible, use 'nft' tool"). Those chains are never read; only their DOCKER-USER jumps are detached
# (OLD_CHAINS).
CHAINS = ("LIUM-EGRESS-HOST-A", "LIUM-EGRESS-HOST-B")
# A /1 executor still reconciles its own FORWARD pair and boot copy during rollout.
FORWARD_CHAINS = ("LIUM-EGRESS-FWD2-A", "LIUM-EGRESS-FWD2-B")
# An older executor may still apply its own pair. Retire that state only after its replacement is in force.
_PREVIOUS_FORWARD_CHAINS = ("LIUM-EGRESS-FWD-A", "LIUM-EGRESS-FWD-B")
_PREVIOUS_FORWARD_BOOT = "/etc/lium/rental-egress-forward-boot.sh"
# Counting only (no target): each pod-own bridge's SSH bytes and its new outbound connections, read by liumd for the
# node scrape. Never flushed or swapped, so its counters live as long as the bridge's rules do; reconciled rule by rule
# by ``ssh_count_step``
COUNT_CHAIN = "LIUM-SSH-COUNT"
COUNT_FAILED = "ssh count not applied"
BRIDGE_NAME_OPTION = "com.docker.network.bridge.name"
_IFNAME = re.compile(r"[A-Za-z0-9_.-]{1,15}")
# One host-wide lock around every apply, cleanup and read: two miners can report the same host, the executor and a
# validator can both write, and two interleaved chain swaps could otherwise flush the chain the other just made active.
# Reached through PID 1's root, so this is one host file shared by every executor's helper.
HOST_LOCK_DIR = "/proc/1/root/run/lock/lium-rental-egress"
HOST_LOCK = f"{HOST_LOCK_DIR}/apply.lock"
# Bumped under the lock by every apply and cleanup. A run reads it before its Docker inventory and applies only if it is
# unchanged, so a run whose inventory predates another run's rules (a pod's bridge added by its pre-start guard) never
# replaces them with its older view; it reads the host again instead.
HOST_GENERATION = f"{HOST_LOCK_DIR}/generation"
STALE_INVENTORY_EXIT = 6
INVENTORY_ATTEMPTS = 3
# Chains of releases before DAH-6737: their jumps are detached once ours are in force, so a host never keeps an old
# docker0 drop after the last rental it guarded is gone
OLD_CHAINS = ("LIUM-RENTAL-EGRESS-A", "LIUM-RENTAL-EGRESS-B")
LOCK_WAIT_SECONDS = 30
# The helper's own bound, inside the caller's one.
HELPER_RUN_SECONDS = HELPER_TIMEOUT_SECONDS - 10
# Prefix of every iptables call: the host's binary in the host's mount and network namespaces.
HOST_NS = "nsenter -t 1 -m -n -r --"
# The host's root as the executor sees it (``pid: host``), for the boot copy of the rules and the docker.service drop-in
HOST_ROOT = "/proc/1/root"
BOOT_SCRIPT = "/etc/lium/rental-egress-boot.sh"
BOOT_DROPIN = "/etc/systemd/system/docker.service.d/lium-rental-egress.conf"
BOOT_UNIT = "/etc/systemd/system/lium-rental-egress-boot.service"
BOOT_FORWARD_SCRIPT = "/etc/lium/rental-egress-forward-v2-boot.sh"
BOOT_FORWARD_DROPIN = "/etc/systemd/system/docker.service.d/lium-rental-egress-forward-v2.conf"
BOOT_FORWARD_UNIT = "/etc/systemd/system/lium-rental-egress-forward-v2-boot.service"
FORWARD_COPY = " (FORWARD copy)"
# Present from a Docker start whose boot copy has not put the rules back until the next apply, which reports it
BOOT_LATE = "/etc/lium/rental-egress-boot-late"
# How long a Docker start waits for the boot copy before it starts without the rules
BOOT_WAIT_SECONDS = 300
BOOT_LATE_LINE = "rules not back when docker started"
_ABSENT_NETWORK = re.compile(r"no such network|network \S+ not found", re.IGNORECASE)
_ABSENT_CONTAINER = re.compile(r"no such (object|container)", re.IGNORECASE)


class InventoryUnknown(Exception):
    """Docker could not say what the host runs: the current rules stay, and the next cycle reads it again."""


def network_inventory(result) -> str | None:
    """The rental bridge, or None when Docker says the network is absent; anything else is unknown."""
    if result.exit_status == 0:
        bridge = rental_bridge(result.stdout)
        if bridge is None:
            raise InventoryUnknown(f"unreadable network inspect: {(result.stdout or '').strip()[:100]}")
        return bridge
    if _ABSENT_NETWORK.search(result.stderr or ""):
        return None
    raise InventoryUnknown(error_of(result) or "network inspect failed")


def rental_containers(result) -> list[str]:
    """Running pod and filler containers on the host from ``docker ps``, labelled or created before the label."""
    if result.exit_status != 0:
        raise InventoryUnknown(error_of(result) or "docker ps failed")
    return [name for name in (result.stdout or "").split() if RENTAL_CONTAINER_NAME.fullmatch(name)]


def pod_inventory(result) -> list[str]:
    """Networks of the listed running pods other than the rental one; a pod Docker says is gone is absent, any other
    failure is unknown."""
    if result.exit_status != 0:
        lines = [line for line in (result.stderr or "").splitlines() if line.strip()]
        if not lines or not all(_ABSENT_CONTAINER.search(line) for line in lines):
            raise InventoryUnknown(error_of(result) or "docker inspect failed")
    return legacy_network_ids(result.stdout)


def legacy_bridge_inventory(result) -> list[str]:
    """Host interfaces of the legacy pods' bridge networks from ``docker network inspect`` ("<id> <driver> <bridge-name
    option>" per line). Other drivers have no bridge to match; a network Docker says is gone is absent; any other
    failure is unknown."""
    return list(dict.fromkeys(bridges_by_network(result).values()))


def bridges_by_network(result) -> dict[str, str]:
    """``legacy_bridge_inventory``'s bridges by network ID."""
    if result.exit_status != 0:
        lines = [line for line in (result.stderr or "").splitlines() if line.strip()]
        if not lines or not all(_ABSENT_NETWORK.search(line) for line in lines):
            raise InventoryUnknown(error_of(result) or "legacy network inspect failed")
    bridges: dict[str, str] = {}
    for line in (result.stdout or "").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 2 or not _NETWORK_ID.fullmatch(parts[0]):
            raise InventoryUnknown(f"unreadable network inspect: {line.strip()[:100]}")
        if parts[1] == "bridge":
            bridges[parts[0]] = rental_bridge(" ".join(parts[:1] + parts[2:]))
    return bridges
_NETWORK_ID = re.compile(r"[0-9a-f]{12,64}")


def rental_bridge(inspect_stdout: str) -> str | None:
    """Host interface of the rental network from ``docker network inspect`` ("<id> <bridge-name option>")."""
    parts = (inspect_stdout or "").split()
    if parts and _NETWORK_ID.fullmatch(parts[0]):
        if len(parts) > 1 and _IFNAME.fullmatch(parts[1]):
            return parts[1]
        return f"br-{parts[0][:12]}"
    return None


def legacy_network_ids(inspect_stdout: str) -> list[str]:
    """IDs of the networks running rental containers are on other than the rental one; anything else is dropped."""
    ids: list[str] = []
    for raw in (inspect_stdout or "").split():
        if _NETWORK_ID.fullmatch(raw) and raw not in ids:
            ids.append(raw)
    return ids


def is_rental_network(name: str) -> bool:
    """The shared rental network, or a per-pod one (``lium-rentals-<pod>``)."""
    return name == RENTAL_NETWORK_NAME or name.startswith(f"{RENTAL_NETWORK_NAME}-")


# The host's iptables whose DOCKER-USER reads, tried in order (plain `iptables` for a host without -nft/-legacy).
# A backend is absent only when its binary is missing (127) or iptables says the chain does not exist; any other
# failed probe is kept in ERRS, so a later backend's absence is never taken for the whole host's.
# $HOST_NS is empty when the script runs where iptables is local (tests).
_BACKEND_PROBE = (
    "IPT=; ERRS=; FOUND=; for B in iptables-nft iptables-legacy iptables; do "
    'ERR=$($HOST_NS $B -L DOCKER-USER -n 2>&1 >/dev/null) && { IPT="$HOST_NS $B"; break; }; '
    '[ $? -eq 127 ] || { FOUND=1; case "$ERR" in *"No chain"*|*"does not exist"*) ;; '
    # some builds list a missing chain as incompatible: absent only while FORWARD reads and jumps to no DOCKER-USER
    "*ncompatible*) F=$($HOST_NS $B -S FORWARD 2>&1) && ! printf '%s\\n' \"$F\" | grep -qE -- ' -[jg] DOCKER-USER( |$)' "
    '|| ERRS="$ERRS$B: $ERR; ";; *) ERRS="$ERRS$B: $ERR; ";; esac; }; '
    "done"
)

# Every helper step names itself on stderr before it runs, and a failed step reports its exit status and the host's
# iptables version and backend: the error then names the step even when the shell itself is killed (``error_of``).
STEP_MARK = "@step "
_STEP_FUNCS = (
    f'step() {{ echo "{STEP_MARK}$1" >&2; }}; '
    'fail() { RC=$?; V=; [ -z "$IPT" ] || V=" ($($IPT --version 2>/dev/null))"; echo "${1:+$1: }exit $RC$V" >&2; exit 4; }'
)


def _steps(steps: list[tuple[str, str]]) -> list[str]:
    return [_STEP_FUNCS, *(f"step {name}; {command}" for name, command in steps)]



# Detach the old releases' jumps (never read or flush their chains: another iptables build may have written them). One
# that stays is reported on stdout, apart from whether our own rules applied.
_DETACH_OLD_JUMPS = (
    f"for C in {' '.join(OLD_CHAINS)}; do while $IPT -D DOCKER-USER -j $C 2>/dev/null; do :; done; "
    'ERR=$($IPT -C DOCKER-USER -j $C 2>&1); RC=$?; '
    'if [ $RC -eq 1 ]; then case "$ERR" in *ncompatible*) ;; *) continue;; esac; fi; '
    'echo "old jump to $C not detached: ${ERR:-still present}"; done'
)


# Targets a DOCKER-USER rule ahead of our jump may have without letting link-local traffic past it.
_NOT_LETTING_THROUGH = ("DROP", "REJECT", "LOG", "NFLOG", "MARK", "CONNMARK")
# match options whose value is free text, printed ahead of the target: their value is never a word of the rule
_TEXT_OPTIONS = ("--comment", "--string", "--hex-string")
# FORWARD's own jump to the new chain goes just ahead of the first rule that can let traffic through: the host's rules
# that only drop, reject, log or mark stay ahead of it, and none of the host's rules moves. Our chains only drop and
# otherwise return, so nothing the host's rules block can get through by being reached later.
# An iptables that cannot list FORWARD (while -C and -I work) never stops the drops: the listing reads as empty, once
# reported on stdout, and our drop-only jump goes first; Docker's missing jump is appended (see _ENSURE_DOCKER_USER).
_READ_FORWARD = f'FWD=$($IPT -S FORWARD) || {{ FWD=; [ -n "$FU" ] || echo "{FORWARD_UNLISTED}"; FU=1; }}'
_FORWARD_AT = (
    f"{_READ_FORWARD}; "
    "AT=$(printf '%s\\n' \"$FWD\" | awk '$1 != \"-A\" { next } "
    # as _rule_tokens and _target read it: a quoted value is one word, and a free-text option's value is skipped
    '{ s = $0; gsub(/"([^"\\\\]|\\\\.)*"/, "Q", s); nw = split(s, w, " "); t = ""; '
    f'for (i = 3; i < nw; i++) {{ if (w[i] ~ /^({"|".join(_TEXT_OPTIONS)})$/) {{ i++; continue }} '
    'if (w[i] == "-j" || w[i] == "-g") { t = w[i + 1]; break } } } '
    f't == "" || t ~ /^({"|".join(_NOT_LETTING_THROUGH)})$/ {{ n++; next }} {{ exit }} END {{ print n + 1 }}\')'
)

# No DOCKER-USER in any backend while an iptables answers: create it with the host's own ``iptables`` (the one dockerd
# uses). A failed probe stays an error (4); only a host without any iptables is 3. A FORWARD without a jump to
# DOCKER-USER gets one (the rules there see no forwarded traffic otherwise), placed like our own FORWARD jump: behind
# the host's leading drop-only rules, so nothing DOCKER-USER accepts takes effect ahead of them; the host's jump stays.
_ENSURE_DOCKER_USER = (
    '[ -n "$IPT" ] || { [ -n "$ERRS" ] && { printf %s "$ERRS" >&2; exit 4; }; '
    'for B in iptables iptables-nft iptables-legacy; do $HOST_NS $B -L FORWARD -n >/dev/null 2>&1 && '
    '{ IPT="$HOST_NS $B"; break; }; done; '
    f'[ -n "$IPT" ] || {{ echo "{NO_IPTABLES}" >&2; exit 3; }}; '
    "$IPT -N DOCKER-USER 2>/dev/null; "
    '$IPT -L DOCKER-USER -n >/dev/null || { echo "DOCKER-USER not created" >&2; exit 4; }; }; '
    "$IPT -C FORWARD -j DOCKER-USER 2>/dev/null; RC=$?; "
    f'[ $RC -eq 0 ] || {{ [ $RC -eq 1 ] && {{ {_FORWARD_AT}; '
    # an unlisted FORWARD (a readable one always has its -P line) hides the host's rules: append, never ahead of them
    'if [ -z "$FWD" ]; then $IPT -A FORWARD -j DOCKER-USER; else $IPT -I FORWARD "$AT" -j DOCKER-USER; fi; }; } || '
    'fail "FORWARD jump to DOCKER-USER not ensured"'
)
# A read changes nothing: no DOCKER-USER chain is reported (exit 3), never created.
_NEED_DOCKER_USER = (
    '[ -n "$IPT" ] || { [ -n "$ERRS" ] && { printf %s "$ERRS" >&2; exit 4; }; '
    f'echo "{NO_DOCKER_USER}" >&2; exit 3; }}'
)


def _first_ours(listing: str, chains: tuple[str, str]) -> str:
    """The first of ``chains`` the ``-S`` listing in shell variable ``listing`` jumps to unconditionally."""
    return (
        f"printf '%s\\n' \"${listing}\" | awk '$1 == \"-A\" && NF == 4 && $3 == \"-j\" && "
        f'($4 == "{chains[0]}" || $4 == "{chains[1]}") {{ print $4; exit }}\''
    )


def _unhook(hook: str, var: str) -> str:
    """Every jump to the chain in ``var`` out of ``hook``, then a check that none is left (1 is "no such rule"; any
    other failed check is a failed read, never taken for an unreferenced chain)."""
    return (
        f"while $IPT -D {hook} -j {var} 2>/dev/null; do :; done; $IPT -C {hook} -j {var} 2>/dev/null; RC=$?; "
        f'[ $RC -eq 1 ] || {{ echo "jump to {var} not removed: exit $RC" >&2; exit 4; }}'
    )


_FORWARD_OURS = _first_ours("FWD", FORWARD_CHAINS)
_FORWARD_JUMP = f'{_FORWARD_AT}; $IPT -I FORWARD "$AT" -j $FNEW || fail "FORWARD jump not inserted"'
# targets that set the mark a rule ahead may match
_SETS_MARK = ("MARK", "CONNMARK", "TPROXY")
# The chain in force: the first of our two that DOCKER-USER jumps to unconditionally, whatever is ahead of it. The swap
# keeps that jump until the other chain is ready; the read decides, per bridge, whether a rule ahead lets traffic past.
_ACTIVE_CHAIN = (
    'RULES=$($IPT -S DOCKER-USER) || { echo "DOCKER-USER not readable" >&2; exit 4; }; '
    f'ACTIVE=$({_first_ours("RULES", CHAINS)})'
)
# The host's own chains a FORWARD or DOCKER-USER rule ahead of ours jumps to, and those they jump to, each listed on its
# own so a rule ahead is judged by what its chain does. Never the whole table: a chain elsewhere that this iptables
# cannot list (an older release's, another tool's) must not fail the read. A chain it cannot list is left out, and a
# jump to it counts as letting traffic through. A target that is no chain (ACCEPT, MARK) lists nothing.
# built-in verdicts, never a chain of the host's
_VERDICTS = ("ACCEPT", "RETURN", "QUEUE", "NFQUEUE")
_JUMPS = '{for (i = 3; i < NF; i++) if ($i == "-j") print $(i + 1)}'
_AHEAD_CHAINS = (
    "TODO=$({ printf '%s\\n' \"$FWD\" | awk '$0 == \"-A FORWARD -j DOCKER-USER\" {exit} $1 == \"-A\" "
    + _JUMPS
    + "'; printf '%s\\n' \"$RULES\" | awk '$1 == \"-A\" && NF == 4 && $3 == \"-j\" && "
    + f'($4 == "{CHAINS[0]}" || $4 == "{CHAINS[1]}") {{exit}} $1 == "-A" '
    + _JUMPS
    + "'; }); SEEN=' '; "
    "while [ -n \"$TODO\" ]; do NEXT=''; for C in $TODO; do "
    'case "$SEEN" in *" $C "*) continue ;; esac; SEEN="$SEEN$C "; '
    'L=$($IPT -S "$C" 2>/dev/null) || continue; '
    "printf '%s\\n' \"$L\"; "
    "NEXT=\"$NEXT $(printf '%s\\n' \"$L\" | awk '$1 == \"-A\" " + _JUMPS + "')\"; "
    'done; TODO=$NEXT; done'
)
# between the DOCKER-USER listing and the chain's in the read's output
_CHAIN_MARK = "# chain in force"
# after DOCKER-USER's chain: the chain FORWARD jumps to itself
_FORWARD_CHAIN_MARK = "# forward chain in force"
# between the FORWARD listing and the DOCKER-USER one
_FORWARD_MARK = "# docker-user listing"
# ahead of the FORWARD listing: the host's routes, then its raw and mangle rules, each "# unread" when not read
_ROUTES_MARK = "# routes"
_MARKS_MARK = "# marks"
_HOST_MARK = "# forward listing"
_UNREAD = "# unread"
PROTOCOLS = ("tcp", "udp")


def drop_rule(iface: str, proto: str, cidr: str = LINK_LOCAL_CIDR) -> str:
    """One rule of the set: ``proto`` from bridge ``iface`` to ``cidr``, other than DNS, is dropped."""
    return f"-i {iface} -d {cidr} -p {proto} ! --dport 53 -j DROP"


def ssh_count_rules(bridge: str) -> tuple[str, str]:
    """The two counting rules of a pod-own bridge, as ``-S`` prints them: renter to pod (rx), then pod to renter (tx).
    Matched on the bridge, never the pod's address, which changes on a restart or a Move; a pod's own outbound
    ``:22`` connection (``-i <bridge> --dport 22``) is not counted."""
    return f"-o {bridge} -p tcp -m tcp --dport 22", f"-i {bridge} -p tcp -m tcp --sport 22"


def new_connection_count_rule(bridge: str) -> str:
    """Counts each new outbound connection (any protocol) a pod-own bridge opens, as ``-S`` prints it; measurement
    only, nothing is dropped or slowed. Only a flow's first packet: a one-way udp flow's later packets stay NEW (no
    reply seen), but its conntrack entry is CONFIRMED once that first packet leaves."""
    return f"-i {bridge} -m conntrack --ctstate NEW ! --ctstatus CONFIRMED"


def _count_rules(bridge: str) -> tuple[str, ...]:
    return (*ssh_count_rules(bridge), new_connection_count_rule(bridge))


def ssh_count_step(bridges: list[str]) -> str:
    """Reconcile ``COUNT_CHAIN`` to exactly the rules of ``bridges``: add the missing ones, delete those of bridges that
    left, never flush (a flush zeroes the counters liumd reads). Its jump goes right behind the egress jump the swap
    just put first, so the read never finds it ahead of our drops. Measurement only: a failure is reported on stdout
    and never fails the apply."""
    # 1 is "no such rule": any other failed check adds nothing, since a second copy would count those bytes twice
    def ensure(chain: str, rule: str, add: str, label: str) -> str:
        return (
            f"$IPT -C {chain} {rule} 2>/dev/null; RC=$?; [ $RC -eq 0 ] || {{ [ $RC -eq 1 ] && $IPT {add} {rule}; }} || "
            f'echo "{COUNT_FAILED}: {label}"'
        )

    # Pass each counter rule as arguments once. Repeating the check, append and diagnostic
    # per rule can push the nested helper command over the kernel's single-argument limit.
    counter = ensure(COUNT_CHAIN, '"$@"', f"-A {COUNT_CHAIN}", "$*")
    per_bridge = "; ".join(f"ensure_count {r}" for r in _count_rules('"$COUNT_BRIDGE"'))
    jump = f"-j {COUNT_CHAIN}"
    keep = "".join(f"*' {r} '*) continue ;; " for b in bridges for r in _count_rules(b))
    return "; ".join(
        [
            f"$IPT -N {COUNT_CHAIN} 2>/dev/null",
            ensure("DOCKER-USER", jump, "-I DOCKER-USER 2", jump),
            f"ensure_count() {{ {counter}; }}",
            f"if L=$($IPT -S {COUNT_CHAIN} 2>/dev/null); then printf '%s\\n' \"$L\" | while read -r OP C RULE; do "
            f'[ "$OP" = -A ] || continue; case " $RULE " in {keep}esac; '
            f'$IPT -D {COUNT_CHAIN} $RULE || echo "{COUNT_FAILED}: $RULE"; done; '
            f'else echo "{COUNT_FAILED}: chain not listed"; fi',
            f"for COUNT_BRIDGE in {shlex.join(bridges)}; do {per_bridge}; done",
        ]
    )


def _bridge_drops(iface: str, forward_only: bool) -> str:
    chains = ("$FNEW",) if forward_only else ("$NEW", "$FNEW")
    return " && ".join(
        f"$IPT -A {chain} {drop_rule(iface, proto, cidr)}"
        for cidr in METADATA_CIDRS
        for proto in PROTOCOLS
        for chain in chains
    ) + " || fail"


def _drop_steps(
    bridge: str | None, legacy_bridges: list[str], forward_only: bool = False, *,
    forward_chains: tuple[str, str] = FORWARD_CHAINS,
    primary_installed: bool = False,
) -> list[tuple[str, str]]:
    """The apply's steps: DOCKER-USER's pair and FORWARD's, or FORWARD's alone (``forward_only``). FORWARD's pair holds
    its own drops only. It never jumps to DOCKER-USER, whose rules ahead of ours a provider may set to accept, nor to
    CHAINS: a release that knows only CHAINS deletes them in its cleanup, and iptables refuses to delete a chain another
    one still jumps to."""
    a, b = CHAINS
    fa, fb = forward_chains
    forward_ours = _first_ours("FWD", forward_chains)
    # a FORWARD that cannot be listed still answers whether each chain is jumped to: the rebuilt one is the chain
    # nothing jumps to, never a guess that could be the one in force; an unanswered check rebuilds neither
    pick_forward = (
        f'{_READ_FORWARD}; if [ -n "$FWD" ]; then FACTIVE=$({forward_ours}); else '
        f"$IPT -C FORWARD -j {fa} 2>/dev/null; RA=$?; $IPT -C FORWARD -j {fb} 2>/dev/null; RB=$?; "
        f'case "$RA$RB" in 01) FACTIVE={fa} ;; 10) FACTIVE={fb} ;; 11) FACTIVE= ;; '
        f'*) fail "FORWARD not readable: chain in force unknown" ;; esac; fi; '
        f'if [ "$FACTIVE" = {fa} ]; then FNEW={fb}; FOLD={fa}; else FNEW={fa}; FOLD={fb}; fi'
    )
    if forward_only:
        steps = [
            ("probe", _BACKEND_PROBE),
            ("docker-user", _ENSURE_DOCKER_USER),
            ("chains", f"for C in {fa} {fb}; do $IPT -N $C 2>/dev/null; done"),
            ("pick", pick_forward),
            ("unhook-new", _unhook("FORWARD", "$FNEW")),
            ("flush-new", "$IPT -F $FNEW || fail"),
        ]
    else:
        steps = [
            ("probe", _BACKEND_PROBE),
            ("docker-user", _ENSURE_DOCKER_USER),
            ("chains", f"for C in {a} {b} {fa} {fb}; do $IPT -N $C 2>/dev/null; done"),
            ("read", 'RULES=$($IPT -S DOCKER-USER) || fail "DOCKER-USER not readable"'),
            (
                "pick",
                f"ACTIVE=$(printf '%s\\n' \"$RULES\" | awk '$1 == \"-A\" && $3 == \"-j\" && "
                f"($4 == \"{a}\" || $4 == \"{b}\") {{ print $4; exit }}'); "
                f'if [ "$ACTIVE" = {a} ]; then NEW={b}; OLD={a}; else NEW={a}; OLD={b}; fi; {pick_forward}',
            ),
            ("unhook-new", f"{_unhook('DOCKER-USER', '$NEW')}; {_unhook('FORWARD', '$FNEW')}"),
            ("flush-new", "$IPT -F $NEW || fail; $IPT -F $FNEW || fail"),
        ]
    bridges = list(dict.fromkeys(([bridge] if bridge else []) + legacy_bridges))
    if bridges:
        steps.append(("rule", f"for BR in {shlex.join(bridges)}; do {_bridge_drops('$BR', forward_only)}; done"))
    if forward_only:
        # The compatibility jump follows the independent guard installed immediately above it.
        jump = _FORWARD_JUMP
        if primary_installed:
            # Inline apply just installed the primary even when FORWARD cannot be listed.
            jump = f'{_FORWARD_AT}; $IPT -I FORWARD "$((AT + 1))" -j $FNEW || fail "compatibility jump not inserted"'
        elif forward_chains == _PREVIOUS_FORWARD_CHAINS:
            # On boot the primary copy may not have run yet. Never skip a provider rule.
            a, b = FORWARD_CHAINS
            jump = (
                f"{_FORWARD_AT}; "
                """if printf '%s\\n' "$FWD" | awk -v at="$AT" '$1=="-A" && ++n==at && NF==4 && $3=="-j" """
                f"""&& ($4=="{a}" || $4=="{b}") {{ found=1 }} END {{ exit !found }}'; then AT=$((AT + 1)); fi; """
                '$IPT -I FORWARD "$AT" -j $FNEW || fail "compatibility jump not inserted"'
            )
        return steps + [
            ("forward-jump", jump),
            ("unhook-old", "while $IPT -D FORWARD -j $FOLD 2>/dev/null; do :; done"),
            ("flush-old", "$IPT -F $FOLD || fail"),
        ]
    return steps + [
        ("swap", "$IPT -I DOCKER-USER -j $NEW || fail"),
        ("forward-jump", _FORWARD_JUMP),
        (
            "unhook-old",
            "while $IPT -D DOCKER-USER -j $OLD 2>/dev/null; do :; done; "
            "while $IPT -D FORWARD -j $FOLD 2>/dev/null; do :; done",
        ),
        ("flush-old", "$IPT -F $OLD || fail; $IPT -F $FOLD || fail"),
        ("old-releases", _DETACH_OLD_JUMPS),
    ]


def link_local_drop_script(
    bridge: str | None, legacy_bridges: list[str], host_root: str = HOST_ROOT, counted: list[str] | None = None
) -> str:
    """Host DOCKER-USER rules: drop rental egress to link-local, except DNS, reconciled to exactly this set.

    Matched by the bridge the traffic comes in on, never by source address: a renter with NET_ADMIN can add
    another address, but not move its veth to another bridge. Two DROP rules (tcp and udp, both ``! --dport 53``)
    per bridge instead of a DROP plus an ACCEPT, so the result does not depend on rule order. ``bridge`` and
    ``legacy_bridges`` come from ``rental_bridge`` and are shell-safe.

    The first of our jumps in DOCKER-USER is the protection in force and stays until the other chain is rebuilt
    and swapped in; a swap killed after its insert leaves two jumps, and the next run keeps the first one
    (the newer) and takes the other out before flushing it.
    """
    lines = _steps(_drop_steps(bridge, legacy_bridges))
    # the same rules, run by systemd on the host before dockerd starts any container after a reboot. Tried again for
    # BOOT_WAIT_SECONDS: rules that can never apply (no iptables) must not keep Docker, and so the validator, off the
    # host. The mark next to the script stays from the start until they apply, so a late or timed-out copy is reported
    late = '"${0%/*}/' + BOOT_LATE.rsplit("/", 1)[1] + '"'

    def boot(forward_only: bool, chains: tuple[str, str] = FORWARD_CHAINS) -> str:
        # Write literal per-bridge rules for existing boot readers. Expand on the host so
        # neither copy puts the whole inventory times the rule set into one argument.
        steps = _drop_steps(bridge, legacy_bridges, forward_only, forward_chains=chains)
        boot_lines = _steps([(name, "@DROPS@" if name == "rule" else cmd) for name, cmd in steps])
        script = (
            f"{{ : > {late}; }} 2>/dev/null; E=$(( $(date +%s) + ${{LIUM_EGRESS_BOOT_WAIT:-{BOOT_WAIT_SECONDS}}} )); "
            "until ( " + "; ".join(["HOST_NS=", *boot_lines, "exit 0"]) + ' ); do [ "$(date +%s)" -lt "$E" ] || '
            f"exit 1; sleep 1; done; rm -f {late}; exit 0"
        )

        before, marker, after = script.partition("@DROPS@; ")
        if not marker:
            return f"printf '%s\\n' {shlex.quote(script)}"
        bridges = list(dict.fromkeys(([bridge] if bridge else []) + legacy_bridges))
        template = shlex.quote(_bridge_drops("%s", forward_only) + "; ")
        # One argument per placeholder, for each bridge in the inventory.
        args = " ".join(['"$BR"'] * template.count("%s"))
        return (
            f"( printf '%s' {shlex.quote(before)} && "
            f"for BR in {shlex.join(bridges)}; do printf {template} {args} || exit 1; done && "
            f"printf '%s\\n' {shlex.quote(after)} )"
        )

    # the FORWARD copy rebuilds FORWARD's pair only: a release that knows only CHAINS may rewrite the first copy with
    # newer bridges since, which this copy must never replace with its own older set
    boots = (boot(False), boot(True), boot(True, _PREVIOUS_FORWARD_CHAINS))
    mark = shlex.quote(host_root + BOOT_LATE)
    return "; ".join(
        [
            *lines,
            f"step boot-late; if [ -f {mark} ]; then echo '{BOOT_LATE_LINE}'; rm -f {mark}; fi",
            f"step boot-restore; {_boot_restore(boots, host_root)}",
            # Older validators only inspect the original pair. Reconcile it with current
            # bridges after the independent v2 guard is live, including removal of stale drops.
            *(
                f"step {name}; {cmd}"
                for name, cmd in _drop_steps(
                    bridge, legacy_bridges, True, forward_chains=_PREVIOUS_FORWARD_CHAINS, primary_installed=True
                )
                if name not in ("probe", "docker-user")
            ),
            # after the boot copy, and not in it: counters need no restore before dockerd, the next apply adds them
            *([f"step ssh-count; {ssh_count_step(counted)}"] if counted is not None else []),
            "exit 0",
        ]
    )


NO_BOOT_UNIT = "boot restore not installed: no systemd docker.service"
BOOT_AFTER = "firewalld.service nftables.service iptables.service netfilter-persistent.service"


# (script, unit, drop-in, what its lines end with): each copy's unit starts after the one before it, never beside it
BOOT_COPIES = (
    (BOOT_SCRIPT, BOOT_UNIT, BOOT_DROPIN, ""),
    (BOOT_FORWARD_SCRIPT, BOOT_FORWARD_UNIT, BOOT_FORWARD_DROPIN, FORWARD_COPY),
)


def _systemd_docker(host_root: str) -> str:
    """The start of an if-chain that ends in ``else`` only on a host whose systemd has docker.service loaded."""
    return (
        f"if [ ! -d {shlex.quote(host_root + '/run/systemd/system')} ]; then echo '{NO_BOOT_UNIT}'; "
        # a state that cannot be read is not taken for "no docker.service": the pod start refuses on it
        "elif ! boot_unit_state=$($HOST_NS systemctl show -p LoadState --value docker.service 2>/dev/null) || "
        '[ -z "$boot_unit_state" ]; then echo \'boot restore not installed: docker.service state not read\'; '
        f'elif [ "$boot_unit_state" != loaded ]; then echo \'{NO_BOOT_UNIT}\'; else '
    )


def _boot_restore(boots: tuple[str, ...], host_root: str) -> str:
    """Install each of ``boots`` as its copy in ``BOOT_COPIES``: a unit of its own that ``docker.service`` requires and
    starts after; daemon-reload when a file is new or systemd has not loaded it yet. Nothing of Docker's own start
    settings is changed."""
    installs = "; ".join(_boot_install(boot, host_root, i) for i, boot in enumerate(boots[:-1]))
    # A compatibility unit runs last and must only rebuild its own pair.
    compatibility = _boot_install(boots[-1], host_root, len(BOOT_COPIES))
    # one reload for every copy that changed or is not loaded yet
    reload = (
        'if [ -n "$RELOAD" ] && ! $HOST_NS systemctl daemon-reload; then '
        "echo 'boot restore not installed: docker.service drop-in not loaded'; fi"
    )
    return (
        f"{_systemd_docker(host_root)}RELOAD=; FORWARD_WRITTEN=; {installs}; "
        f'if [ -n "$FORWARD_WRITTEN" ]; then {compatibility}; fi; {reload}; fi'
    )


def _boot_install(boot: str, host_root: str, i: int) -> str:
    if i == len(BOOT_COPIES):
        path = _PREVIOUS_FORWARD_BOOT
        unit_path = "/etc/systemd/system/lium-rental-egress-forward-boot.service"
        dropin_path = "/etc/systemd/system/docker.service.d/lium-rental-egress-forward.conf"
        what = " (compatibility copy)"
    else:
        path, unit_path, dropin_path, what = BOOT_COPIES[i]
    # Refresh the older reader whenever the forward script was replaced,
    # even if another script or systemd file failed to install.
    mark_written = " && FORWARD_WRITTEN=1" if path == BOOT_FORWARD_SCRIPT else ""
    # Bind repeated paths once to keep the 32-bridge helper within the kernel argument limit.
    paths = f"BS={shlex.quote(host_root + path)} BD={shlex.quote(host_root + dropin_path)} BU={shlex.quote(host_root + unit_path)}"
    script, dropin, own = '"$BS"', '"$BD"', '"$BU"'
    # A previous installer can leave a directory at the old script's .tmp path.
    staged = f"{script}.tmp" if i < len(BOOT_COPIES) else f"{script}.tmp.$$"
    dirs = " ".join(shlex.quote(host_root + p.rsplit("/", 1)[0]) for p in (path, dropin_path))
    name = unit_path.rsplit("/", 1)[1]
    after = "".join(f" {BOOT_COPIES[j][1].rsplit('/', 1)[1]}" for j in range(i))
    # printf makes the newlines, so the command stays on one line
    # dockerd restarts rental containers itself (unless-stopped), past the validator's pre-start guard: After= keeps
    # dockerd from starting until the boot copy has put the rules back or given up. Wants=, not Requires=: a copy that
    # fails or times out must still let Docker start, or the validator can never reach the host to repair it. The
    # start timeout is on this unit only, so Docker's own and the provider's settings stay.
    # No RemainAfterExit: the copy runs again on every Docker start, as before. After= the host firewall services
    # Docker itself orders after: their start flushes the ruleset, so the copy must write the rules after they load
    unit = shlex.quote(
        f"[Unit]\\nDescription=Lium rental egress rules{what}\\nAfter={BOOT_AFTER}{after}\\n"
        f"[Service]\\nType=oneshot\\nTimeoutStartSec={BOOT_WAIT_SECONDS + 60}\\nExecStart=/bin/sh {path}\\n"
    )
    hook = shlex.quote(f"[Unit]\\nWants={name}\\nAfter={name}\\n")
    need = "$HOST_NS systemctl show -p NeedDaemonReload --value"
    # reported here; a pod start refuses on it (apply_rules with a required network), so no pod Docker would
    # restart at boot is started without the boot copy
    return (
        f"{paths}; if ! mkdir -p {dirs}; then echo 'boot restore not installed: directories not created{what}'; "
        f"elif ! {{ {boot} > {staged} && mv -f {staged} {script}{mark_written}; }}; then "
        f"echo 'boot restore not installed: boot rules not written{what}'; "
        f"elif ! {{ printf {unit} > {own}.tmp && printf {hook} > {dropin}.tmp; }}; then "
        f"echo 'boot restore not installed: drop-in not written{what}'; "
        # same bytes: still reloaded while systemd has not loaded them (an earlier run's reload failed); skipped only
        # when both queries succeed and answer exactly "no", so a query that failed never passes for loaded
        f"elif cmp {own}.tmp {own} >/dev/null 2>&1 && cmp {dropin}.tmp {dropin} >/dev/null 2>&1 && "
        f"rm -f {own}.tmp {dropin}.tmp && R=$({need} {name} 2>/dev/null) && [ \"$R\" = no ] && "
        f'R=$({need} docker.service 2>/dev/null) && [ "$R" = no ]; then :; '
        f"elif ! {{ {{ [ ! -e {own}.tmp ] || mv -f {own}.tmp {own}; }} && {{ [ ! -e {dropin}.tmp ] || "
        f"mv -f {dropin}.tmp {dropin}; }}; }}; then "
        f"echo 'boot restore not installed: docker.service drop-in not loaded{what}'; else RELOAD=1; fi"
    )


def boot_restore_read_script(bridges: list[str], host_root: str = HOST_ROOT) -> str:
    """Read only: one ``boot restore not installed: ...`` line for each way a boot copy ``_boot_restore`` installs is
    not in place for ``bridges`` (``NO_BOOT_UNIT`` on a host without a systemd docker.service), nothing when it is. The
    FORWARD copy must hold each drop in the FORWARD chain, which a copy without the FORWARD guard never has."""
    reads = "; ".join(_boot_read(bridges, host_root, i) for i in range(len(BOOT_COPIES)))
    return f"{_systemd_docker(host_root)}{reads}; fi"


def _boot_read(bridges: list[str], host_root: str, i: int) -> str:
    path, unit_path, dropin_path, what = BOOT_COPIES[i]
    script, dropin, own = (shlex.quote(host_root + p) for p in (path, dropin_path, unit_path))
    name = unit_path.rsplit("/", 1)[1]
    need = "$HOST_NS systemctl show -p NeedDaemonReload --value"
    # Expand only the bridge name. The FORWARD script contains the literal shell variable $FNEW.
    prefix = "'$FNEW '" if what else ""
    # The first copy's path is shared with /1 executors, which rewrite it with link-local drops alone at any time; the
    # other metadata ranges are required in the FORWARD copy, whose path no /1 release writes and which runs after it.
    cidrs = METADATA_CIDRS if what else (LINK_LOCAL_CIDR,)
    checks = "; ".join(
        f'grep -qF -- {prefix}"{drop_rule("$BOOT_BRIDGE", proto, cidr)}" {script} || '
        f'echo "boot restore not installed: boot rules lack the {proto} drop of $BOOT_BRIDGE to {cidr}{what}"'
        for cidr in cidrs
        for proto in PROTOCOLS
    )
    # The helper travels as one argument, so emit the checks once per copy.
    lacks = f"for BOOT_BRIDGE in {shlex.join(bridges)}; do {checks}; done" if bridges else ":"
    return (
        f"if [ ! -f {script} ]; then echo 'boot restore not installed: boot rules not written{what}'; "
        f"elif [ ! -f {own} ] || [ ! -f {dropin} ]; then echo 'boot restore not installed: drop-in not written{what}'; "
        f'elif ! R=$({need} {name} 2>/dev/null) || [ "$R" != no ] || ! R=$({need} docker.service 2>/dev/null) || '
        f"[ \"$R\" != no ]; then echo 'boot restore not installed: docker.service drop-in not loaded{what}'; "
        f"else {lacks}; fi"
    )


def _boot_clear(host_root: str) -> str:
    """Replace an installed boot copy with a no-op: the drop-in keeps naming it, and a Docker start never brings back
    the rules of a rental that has ended."""
    paths = [copy[0] for copy in BOOT_COPIES] + [_PREVIOUS_FORWARD_BOOT]
    return f"rm -f {shlex.quote(host_root + BOOT_LATE)}; " + "; ".join(
        _retire_boot_script(host_root + path) for path in paths
    )


def _remove_chain_steps(chains: tuple[str, ...]) -> list[tuple[str, str]]:
    steps = []
    for chain in chains:
        # a chain iptables says does not exist is done; one that exists must lose its jumps, rules and itself. Some
        # builds list a missing chain with another error: a chain that can then be created did not exist (it is removed
        # again); one that cannot is a real failed read.
        steps.append((
            f"remove-{chain}",
            f"if ERR=$($IPT -n -L {chain} 2>&1 >/dev/null); then "
            f"for C in DOCKER-USER FORWARD; do while $IPT -D $C -j {chain} 2>/dev/null; do :; done; "
            f"if $IPT -C $C -j {chain} 2>/dev/null; then echo 'jump to {chain} not removed' >&2; exit 4; fi; done; "
            f"$IPT -F {chain} || fail; $IPT -X {chain} || fail; "
            'else case "$ERR" in *"No chain"*|*"does not exist"*) ;; '
            f'*) if $IPT -N {chain} 2>/dev/null; then $IPT -X {chain} || fail; '
            'else echo "$ERR" >&2; exit 4; fi;; esac; fi'
        ))
    return steps


def _retire_boot_script(path: str) -> str:
    script = shlex.quote(path)
    return (
        f"if [ -f {script} ]; then printf 'exit 0\\n' > {script}.tmp && mv -f {script}.tmp {script} || "
        "{ echo 'boot rules not cleared' >&2; exit 4; }; fi"
    )


def link_local_cleanup_script(host_root: str = HOST_ROOT) -> str:
    """Remove our chains, their DOCKER-USER jumps and the boot copy of the rules: run when a host has nothing left to
    guard."""
    clear = _boot_clear(host_root)
    steps = [
        ("probe", _BACKEND_PROBE),
        # nothing to clean only when an iptables said so on every backend; a probe that failed otherwise may hide our
        # jumps, and no iptables at all (a PID 1 that is not the host's) proves nothing: 3, so the helper reads the host
        (
            "backend",
            '[ -n "$IPT" ] || { [ -n "$ERRS" ] && { printf %s "$ERRS" >&2; exit 4; }; '
            f'[ -n "$FOUND" ] && {{ {clear}; exit 0; }}; '
            f'echo "{NO_IPTABLES}" >&2; exit 3; }}',
        ),
    ]
    # FORWARD's pair first: its jump goes ahead of the host's rules, so it must not outlive DOCKER-USER's drops
    steps.extend(_remove_chain_steps(FORWARD_CHAINS + _PREVIOUS_FORWARD_CHAINS + CHAINS))
    # the counting chain goes with them; one iptables cannot list is left (measurement only, never an error here)
    steps.append((
        "remove-count",
        f"if $IPT -n -L {COUNT_CHAIN} >/dev/null 2>&1; then while $IPT -D DOCKER-USER -j {COUNT_CHAIN} 2>/dev/null; "
        f"do :; done; $IPT -F {COUNT_CHAIN} && $IPT -X {COUNT_CHAIN} || echo '{COUNT_FAILED}: chain not removed'; fi",
    ))
    steps += [("old-releases", _DETACH_OLD_JUMPS), ("boot-clear", clear)]
    return "; ".join(_steps(steps)) + "; exit 0"


def locked_script(script: str, generation: str | None = None) -> str:
    """``script`` under the host lock. The lock is on fd 9 of the shell running the iptables calls, which inherit it,
    so it is released only when the last of them exits: no timeout can free it while a mutation still runs.

    With ``generation`` (what ``HOST_GENERATION`` held before the caller's inventory) the script runs only if no other
    run has changed the rules since (else ``STALE_INVENTORY_EXIT``), and the generation is bumped after it. The wait is
    ``timeout`` around a plain ``flock``: busybox's flock (the alpine helper) has no ``-w``."""
    lock_dir = shlex.quote(HOST_LOCK.rsplit("/", 1)[0])
    locked = (
        f"{_STEP_FUNCS}; step lock; "
        f"mkdir -p {lock_dir} && exec 9>>{HOST_LOCK} || exit 5; "
        f"timeout -s KILL {LOCK_WAIT_SECONDS} flock 9 || {{ echo 'host lock not taken' >&2; exit 5; }}; "
    )
    if generation is None:
        return locked + script
    gen, tmp = shlex.quote(HOST_GENERATION), shlex.quote(f"{HOST_GENERATION}.tmp")
    return locked + (
        f"step generation; G=$(cat {gen} 2>/dev/null); "
        f'[ "${{G:-0}}" = {shlex.quote(generation)} ] || '
        f"{{ echo 'host rules changed since this inventory' >&2; exit {STALE_INVENTORY_EXIT}; }}; "
        # bumped before any rule changes, atomically: a run that cannot record it (a full /run) changes nothing and
        # fails, so an older inventory can never pass the check above after newer rules went in
        f"echo $((${{G:-0}} + 1)) > {tmp} && mv -f {tmp} {gen} || "
        f"{{ echo 'rule generation not recorded' >&2; exit 4; }}; "
        f"( {script} )"
    )


def _reporting_exit(command: str, what: str) -> str:
    """``command``, then its status as the exit; a signal exit (a crash or a kill) is reported on stderr first."""
    return f'{command}; RC=$?; [ $RC -le 128 ] || echo "{what} ended by signal $((RC - 128))" >&2; exit $RC'


def helper_command(script: str, generation: str | None = None) -> str:
    """What the executor runs: ``script`` under the lock, killed at ``HELPER_RUN_SECONDS``."""
    return _reporting_exit(
        f"timeout -s KILL {HELPER_RUN_SECONDS} /bin/sh -c {shlex.quote(locked_script(script, generation))}",
        "helper shell",
    )


def _helper(script: str, generation: str | None = None) -> str:
    # No helper container on the shipped executor, so no image pull that a registry (Docker Hub's anonymous rate limit)
    # can refuse. The shell, flock and timeout are the executor image's; only iptables resolves in the host root, the one
    # binary dockerd itself needs there
    # the script once, in a variable both routes run: written out twice it doubled the command, and the shell gets the
    # whole command as one argument, which the kernel caps at 128 KiB (E2BIG, nothing applied)
    inner = f"INNER={shlex.quote(f'HOST_NS={shlex.quote(HOST_NS)} {helper_command(script, generation)}')}"
    in_helper = _reporting_exit(f'{NON_ROOT_HELPER} /bin/sh -c "$INNER"', "helper container")
    # the lock directory in the host's /run through PID 1
    lock_dir = shlex.quote(HOST_LOCK.rsplit("/", 1)[0])
    tools = " && ".join(f"command -v {tool} >/dev/null" for tool in ("nsenter", "flock", "timeout"))
    # PID 1 must be the host's: in another mount namespace than the executor (``pid: host``), or no container at all. A
    # private PID 1 would give this route its own lock and rule generation, never the host's (DAH-6737)
    host_pid1 = f'{{ [ "$(readlink /proc/1/ns/mnt)" != "$(readlink /proc/self/ns/mnt)" ] || [ ! -e {CONTAINER_MARK} ]; }}'
    # and the host's DOCKER-USER must answer from here: the route is chosen once, before any read or change, so the
    # rule generation is always read and bumped where the rules are written (DAH-6737)
    # (or a host iptables without the chain yet, which the script creates)
    reach = f"{{ HOST_NS={shlex.quote(HOST_NS)}; {_BACKEND_PROBE}; [ -n \"$IPT\" ] || [ -z \"$ERRS\" -a -n \"$FOUND\" ]; }}"
    direct = f'[ "$(id -u)" = 0 ] && {host_pid1} && mkdir -p {lock_dir} 2>/dev/null && {tools} && {reach}'
    return f'{inner}; if ! {{ {direct}; }}; then {in_helper}; fi; eval "$INNER"'


# An executor that cannot run the script on the host itself (another user than root, a PID 1 that is not the host's,
# or an image without nsenter, flock or timeout) still reaches dockerd, which runs as root: the same script runs in the
# alpine helper the validator already uses on every node, privileged with the host's PIDs, so it reaches the same host
# lock and the host's own iptables through PID 1 (DAH-6737). busybox there has sh, flock, timeout and nsenter.
# Docker's mark in every container's root: an executor without it runs on the host itself, so its PID 1 is the host's
CONTAINER_MARK = "/.dockerenv"
# the validator's core.docker_utils.ALPINE_HELPER_IMAGE (a test holds them equal)
ALPINE_HELPER_IMAGE = "docker.io/library/alpine:3.19"
NON_ROOT_HELPER = f"/usr/bin/docker run --rm --privileged --pid=host --network host {ALPINE_HELPER_IMAGE}"


def link_local_read_script() -> str:
    """Print the rules of the chains in force: DOCKER-USER's (a host where FORWARD jumps to DOCKER-USER) and the one
    FORWARD jumps to itself; nothing when neither is reached. Reads only."""
    return "; ".join(
        [
            _BACKEND_PROBE,
            _NEED_DOCKER_USER,
            _ACTIVE_CHAIN,
            'FWD=$($IPT -S FORWARD) || { echo "FORWARD not readable" >&2; exit 4; }',
            # rules no forwarded packet reaches are not in force: DOCKER-USER's chain only behind FORWARD's jump there
            "printf '%s\\n' \"$FWD\" | grep -qx -- '-A FORWARD -j DOCKER-USER' || ACTIVE=",
            f"OWN=$({_FORWARD_OURS})",
            # what a rule ahead is judged by: where the host routes link-local (an -o match), and the rules that can
            # set a mark (a --mark match); either one unread counts as matching anything
            f"echo '{_ROUTES_MARK}'; $HOST_NS ip -4 route show table all 2>/dev/null || echo '{_UNREAD}'",
            f"echo '{_MARKS_MARK}'; {{ $IPT -t raw -S && $IPT -t mangle -S; }} 2>/dev/null || echo '{_UNREAD}'",
            f"echo '{_HOST_MARK}'",
            "printf '%s\\n' \"$FWD\"",
            _AHEAD_CHAINS,
            f"echo '{_FORWARD_MARK}'",
            "printf '%s\\n' \"$RULES\"",
            f"echo '{_CHAIN_MARK}'",
            '[ -z "$ACTIVE" ] || $IPT -S $ACTIVE || exit 4',
            f"echo '{_FORWARD_CHAIN_MARK}'",
            '[ -z "$OWN" ] || $IPT -S $OWN || exit 4',
        ]
    )


def _chunks(tokens: list[str]) -> frozenset[str] | None:
    """A rule as its set of "[!]option value" parts, ``-m <module>`` left out; None for anything unparsable."""
    chunks, negate, i = set(), "", 0
    while i < len(tokens):
        token = tokens[i]
        if token == "!":
            negate = "! "
        elif token.startswith("-") and i + 1 < len(tokens):
            if token != "-m":
                chunks.add(f"{negate}{token} {tokens[i + 1]}")
            negate = ""
            i += 1
        else:
            return None
        i += 1
    return frozenset(chunks)


def _rule_tokens(line: str) -> list[str]:
    """An ``iptables -S`` line's words as iptables quotes them: a quoted value (a comment) is one word, never words of
    the rule. A line that cannot be read so is taken as a rule that may let anything through."""
    try:
        return shlex.split(line)
    except ValueError:
        return [*line.split()[:2], "-j", "UNREADABLE"]


def _target(tokens: list[str]) -> str | None:
    """What a rule jumps or goes to (``-j``/``-g``), None for a rule with neither. A free-text match value (a comment)
    is skipped: one that reads ``-j`` is never the target."""
    i = 0
    while i < len(tokens) - 1:
        if tokens[i] in _TEXT_OPTIONS:
            i += 2
            continue
        if tokens[i] in ("-j", "-g"):
            return tokens[i + 1]
        i += 1
    return None


def _iface_is(value: str, name: str) -> bool:
    """Whether an ``-i``/``-o`` value names interface ``name`` (``+`` a prefix, as iptables reads it)."""
    return name.startswith(value[:-1]) if value.endswith("+") else name == value


def _mark_needed(value: str) -> bool:
    """Whether a ``--mark value[/mask]`` match needs a mark set: an unmarked packet never matches it."""
    mark, _, mask = value.partition("/")
    try:
        return (int(mark, 0) & int(mask or "0xffffffff", 0)) != 0
    except ValueError:
        return False


# drops are tcp and udp only; iptables -S prints a protocol by name
_DROPPED_PROTOCOLS = ("tcp", "udp", "6", "17", "all", "0")


def _overlaps_metadata(value: str) -> bool:
    """Whether the address or range ``value`` overlaps any range our drops drop (ValueError when unparsable)."""
    net = ipaddress.ip_network(value, strict=False)
    return any(net.overlaps(ipaddress.ip_network(cidr)) for cidr in METADATA_CIDRS)


def _matches(tokens: list[str], bridge: str, out_devs: frozenset[str] | None = None, marked: bool = True) -> bool:
    """Whether a rule's conditions can match traffic our drops for ``bridge`` drop (tcp or udp in from ``bridge`` to
    link-local, other than DNS). Each of these keeps it off that traffic: another in-interface; an out-interface no
    route to link-local leaves by (``out_devs``; None: any); a protocol other than tcp or udp; DNS only; a destination
    outside link-local; only RELATED/ESTABLISHED states; or a mark when no rule that can match this traffic sets one
    (``marked``): a packet from a rental's namespace arrives unmarked, as the veth crossing clears it. A free-text
    match value (a comment) is never read as a condition, whatever it says."""
    text, j = set(), 0
    while j < len(tokens):  # walked as _target walks: a comment whose value is "--comment" skips one word only
        if tokens[j] in _TEXT_OPTIONS:
            text.add(j + 1)
            j += 1
        j += 1
    for i, token in enumerate(tokens[:-1]):
        if i in text or (i > 0 and tokens[i - 1] == "!" and i - 1 not in text):
            continue
        value = tokens[i + 1]
        if token == "-i" and not _iface_is(value, bridge):
            return False
        if token == "-o" and out_devs is not None and not any(_iface_is(value, dev) for dev in out_devs):
            return False
        if token == "-p" and value not in _DROPPED_PROTOCOLS:
            return False
        if token == "--mark" and not marked and _mark_needed(value):
            return False
        if token == "--dport" and value == "53":
            return False
        # replies of flows already let through: a new link-local connection is never RELATED or ESTABLISHED, so it
        # still reaches the drops
        if token in ("--ctstate", "--state") and set(value.split(",")) <= {"RELATED", "ESTABLISHED"}:
            return False
        if token == "-d":
            try:
                if not _overlaps_metadata(value):
                    return False
            except (TypeError, ValueError):  # an IPv6 or unparsable address: taken as able to match
                pass
    return True


def _lets_through_from(
    tokens: list[str],
    bridge: str,
    chains: dict[str, list[list[str]]] | None = None,
    seen: frozenset[str] = frozenset(),
    out_devs: frozenset[str] | None = None,
    marked: bool = True,
) -> bool:
    """Whether a DOCKER-USER rule ahead of our jump can let past it traffic our drops for ``bridge`` would drop: any
    rule that jumps elsewhere, unless its conditions keep it off that traffic (``_matches``). A ``-j`` to a chain of
    ``chains`` (rules by chain) comes back to the next rule on that chain's RETURN or end, so it lets through only what
    a rule of that chain does; a ``-g`` never comes back, so it counts as letting through."""
    target = _target(tokens)
    if target in (None, *_NOT_LETTING_THROUGH) or not _matches(tokens, bridge, out_devs, marked):
        return False
    if chains and target in chains and target not in _VERDICTS and "-j" in tokens and target not in seen:
        return any(
            _target(rule) != "RETURN" and _lets_through_from(rule, bridge, chains, seen | {target}, out_devs, marked)
            for rule in chains[target]
        )
    return True


_ROUTE_TYPES = ("unicast", "local", "broadcast", "multicast", "throw", "unreachable", "prohibit", "blackhole", "nat", "anycast")


def _route_devs(routes: str) -> frozenset[str]:
    """Interfaces a route to any of link-local leaves by (``ip -4 route show table all``), default routes included."""
    devs, covers = set(), False
    for line in routes.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if not line[0].isspace() and tokens[0] != "nexthop":  # a multipath route's next hops are lines of their own
            dst = tokens[1] if tokens[0] in _ROUTE_TYPES and len(tokens) > 1 else tokens[0]
            try:
                covers = dst == "default" or _overlaps_metadata(dst)
            except ValueError:
                covers = True  # unparsable: taken as covering
        if covers and "dev" in tokens[:-1]:
            devs.add(tokens[tokens.index("dev") + 1])
    return frozenset(devs)


def _host_view(host: str) -> tuple[frozenset[str] | None, list[list[str]] | None]:
    """(interfaces a route to link-local leaves by, the raw and mangle rules) from the read's host section; None for
    either one not read."""
    routes, _, marks = host.partition(_MARKS_MARK)
    routes = routes.partition(_ROUTES_MARK)[2]
    out_devs = None if not host or _UNREAD in routes else _route_devs(routes)
    rules = None if not host or _UNREAD in marks else [_rule_tokens(line)[2:] for line in marks.splitlines() if line.startswith("-A ")]
    return out_devs, rules


def _ahead_of(listing: str, chain: str, targets, ahead: list[list[str]]) -> bool:
    """Add to ``ahead`` the rules of ``chain`` (``iptables -S`` lines) before its first unconditional jump to one of
    ``targets``; whether there is such a jump."""
    for line in listing.splitlines():
        tokens = _rule_tokens(line)
        if tokens[:2] != ["-A", chain]:
            continue
        if len(tokens) == 4 and tokens[2] == "-j" and tokens[3] in targets:
            return True
        ahead.append(tokens[2:])
    return False


def miss_reasons(read_stdout: str, bridges: list[str]) -> dict[str, str]:
    """The bridges of ``bridges`` whose drop the chain in force lacks (``iptables -S`` output, either rule order), each
    with why: the drops are not there, or which rule ahead of them lets its traffic through.
    A rule with any extra condition is not counted: it would drop less than the set's. Nothing after a rule that can
    let traffic through is counted either: an ACCEPT or RETURN ahead of a drop lets the traffic past it. With the read's
    DOCKER-USER listing ahead of the chain's, a bridge whose traffic a rule ahead of our jump can let through is
    missing too; with the FORWARD listing ahead of both, so is one a FORWARD rule ahead of the DOCKER-USER jump can let
    through, and every bridge when FORWARD has no such jump. With the host's routes and raw/mangle rules ahead of all
    three, a rule ahead is judged by where link-local is routed and by which marks this traffic can carry. FORWARD's own
    jump to a chain of ours (``FORWARD_CHAINS``, listed last) is a second guard, judged by the FORWARD rules ahead of
    that jump only: a bridge either guard keeps is not missing."""
    host, mark, rest = (read_stdout or "").partition(_HOST_MARK)
    if not mark:
        host, rest = "", host
    out_devs, mark_rules = _host_view(host)
    forward, mark, rest = rest.partition(_FORWARD_MARK)
    if not mark:
        forward, rest = "", forward
    chains: dict[str, list[list[str]]] = {}  # every chain of the listing, an empty one too
    for line in forward.splitlines():
        tokens = _rule_tokens(line)
        if len(tokens) > 1 and tokens[0] in ("-N", "-A"):
            chains.setdefault(tokens[1], []).extend([tokens[2:]] if tokens[0] == "-A" else [])
    listing, mark, chain = rest.partition(_CHAIN_MARK)
    if not mark:
        listing, chain = "", listing
    chain, _, forward_chain = chain.partition(_FORWARD_CHAIN_MARK)
    # each guard: (the rules ahead of it, how many of those are FORWARD's, its chain's listing)
    guards: list[tuple[list[list[str]], int, str]] = []
    ahead: list[list[str]] = []
    if forward and _ahead_of(forward, "FORWARD", FORWARD_CHAINS, ahead):
        guards.append((ahead, len(ahead), forward_chain))
    ahead = []
    if not forward or _ahead_of(forward, "FORWARD", ("DOCKER-USER",), ahead):
        in_forward = len(ahead)
        _ahead_of(listing, "DOCKER-USER", CHAINS, ahead)
        guards.append((ahead, in_forward, chain))
    if not guards:
        # no jump to DOCKER-USER or to our chain: none of our drops sees a forwarded packet
        return dict.fromkeys(bridges, "no FORWARD jump to DOCKER-USER")
    # every rule that may set a mark before the filter rules ahead: the raw and mangle ones, and the filter ones listed
    setters = (
        None
        if mark_rules is None
        else mark_rules + [r for g in guards for r in g[0]] + [rule for rules in chains.values() for rule in rules]
    )

    def marked(bridge: str) -> bool:
        return setters is None or any(
            _target(rule) in _SETS_MARK and _matches(rule, bridge, out_devs) for rule in setters
        )

    def reason(bridge: str, ahead: list[list[str]], in_forward: int, present: set) -> str | None:
        lacking = [proto for proto in PROTOCOLS if _chunks(drop_rule(bridge, proto).split()) not in present]
        if lacking:
            return f"no {'/'.join(lacking)} drop in the chain in force"
        for i, rule in enumerate(ahead):
            if _lets_through_from(rule, bridge, chains, out_devs=out_devs, marked=marked(bridge)):
                where = "FORWARD" if i < in_forward else "DOCKER-USER"
                return f"{where} rule ahead lets it through: {' '.join(rule)[:200]}"
        return None

    found = [(ahead, in_forward, _present_drops(listing)) for ahead, in_forward, listing in guards]
    missing = {}
    for bridge in bridges:
        whys = [reason(bridge, *guard) for guard in found]
        if all(whys):
            missing[bridge] = whys[0]  # FORWARD's own guard's reason first: it is the one this release keeps
    return missing


def _present_drops(chain: str) -> set:
    """The drops of a chain's ``-S`` listing that are in force: none after a rule that can let traffic through."""
    present = set()
    for line in chain.splitlines():
        tokens = _rule_tokens(line)
        if len(tokens) > 2 and tokens[0] == "-A":
            if _target(tokens) != "DROP":
                if _target(tokens) in (None, *_NOT_LETTING_THROUGH):
                    continue  # a log, count or reject lets nothing past the drops after it
                break
            chunks = _chunks(tokens[2:])
            if chunks is not None:
                present.add(chunks)
    return {
        rule
        for rule in present
        if f"-d {LINK_LOCAL_CIDR}" in rule
        and all((rule - {f"-d {LINK_LOCAL_CIDR}"} | {f"-d {cidr}"}) in present for cidr in METADATA_CIDRS)
    }


async def inventory(
    run: Runner, required_network_id: str | None = None
) -> tuple[str | None, list[str], bool, list[str], list[str]]:
    """(rental bridge, the other rental bridges, whether ``required_network_id`` resolved to none of them, the bridges
    a read judges) as Docker shows them host-wide; InventoryUnknown when it cannot say. The others are every pod's own
    bridge (labelled ``POD_NETWORK_LABEL=pod``, its pod started or not), those of running pods on any other network,
    and the required one whatever its labels; last, the pod-own bridges (labelled ones: one pod each, so their SSH count is
    that pod's). The judged ones are the rental bridge, those of running rentals and the
    required one: a pod bridge no rental runs on carries no traffic, and its pod's start reads it back first, so a
    concurrent create's new bridge whose apply has not run yet is never another create's miss. Every command
    ``exec``s Docker, so a timeout's kill reaches the CLI itself and no stalled child holds the output."""
    bridge = network_inventory(
        await run(
            f"exec /usr/bin/docker network inspect {RENTAL_NETWORK_NAME} "
            f"-f '{{{{.Id}}}} {{{{index .Options \"{BRIDGE_NAME_OPTION}\"}}}}'"
        )
    )
    network_ids: list[str] = []
    # host-wide, never one registration's rental: every miner reporting this host must reconcile the same set,
    # or an idle registration would drop the rules of another registration's legacy pod
    names = rental_containers(await run("exec /usr/bin/docker ps --format '{{.Names}}'"))
    if names:
        # running pods created before the rental network stay on their own network until they stop
        for network_id in pod_inventory(
            await run(
                "exec /usr/bin/docker inspect -f '{{if .State.Running}}{{range $k, $v := .NetworkSettings.Networks}}"
                f"{{{{if ne $k \"{RENTAL_NETWORK_NAME}\"}}}}{{{{$v.NetworkID}}}} {{{{end}}}}{{{{end}}}}{{{{end}}}}' "
                f"{' '.join(shlex.quote(name) for name in names)}"
            )
        ):
            if network_id not in network_ids:
                network_ids.append(network_id)
    judged_ids = network_ids + ([required_network_id] if required_network_id else [])
    # every pod's own bridge, its pod stopped or not started yet, so a start never runs on an unguarded bridge
    labelled = await run(f"exec /usr/bin/docker network ls -q --no-trunc --filter label={POD_NETWORK_LABEL}=pod")
    if labelled.exit_status != 0:
        raise InventoryUnknown(error_of(labelled) or "pod network list failed")
    pod_ids = legacy_network_ids(labelled.stdout)
    network_ids += [nid for nid in pod_ids if nid not in network_ids]
    if required_network_id and required_network_id not in network_ids:
        network_ids.append(required_network_id)
    legacy: list[str] = []
    pod_bridges: list[str] = []
    judged = [bridge] if bridge else []
    required_missing = bool(required_network_id)
    if network_ids:
        nets = await run(
            "exec /usr/bin/docker network inspect "
            f"-f '{{{{.Id}}}} {{{{.Driver}}}} {{{{index .Options \"{BRIDGE_NAME_OPTION}\"}}}}' "
            f"{' '.join(network_ids)}"
        )
        by_id = bridges_by_network(nets)
        legacy = list(dict.fromkeys(by_id.values()))
        required_missing = bool(required_network_id) and required_network_id not in by_id
        judged = list(dict.fromkeys(judged + [by_id[nid] for nid in judged_ids if nid in by_id]))
        pod_bridges = list(dict.fromkeys(by_id[nid] for nid in pod_ids if nid in by_id))
    return bridge, legacy, required_missing, judged, pod_bridges


async def host_generation(run: Runner) -> str:
    """What ``HOST_GENERATION`` holds now ("0" before any run), read where the rules are written."""
    result = await run(_helper(f"cat {shlex.quote(HOST_GENERATION)} 2>/dev/null; :"))
    generation = (result.stdout or "").strip() or "0"
    if result.exit_status != 0 or not generation.isdigit():
        raise InventoryUnknown(error_of(result) or f"unreadable rule generation: {generation[:50]}")
    return generation


async def apply_rules(
    run: Runner, attempts: int | None = INVENTORY_ATTEMPTS, required_network_id: str | None = None
) -> tuple[dict | None, str | None]:
    """Reconcile the rules to what the host runs: (what was guarded, error); None when there is neither a rental
    network nor a legacy rental, after removing any rules left from one.

    The rules are applied only if no other run (the executor's or a validator's) changed them since this inventory
    began; otherwise the host is read again (``attempts`` times, then InventoryUnknown; None: until the caller's own
    timeout). With ``required_network_id`` (a validator's pre-start guard), that bridge is inventoried whatever its
    labels, and it is an error unless it resolved to a bridge in the applied rules or the boot copy is not installed,
    so a pod never starts on a bridge the drop was not applied to."""
    tries = 0
    while True:
        generation = await host_generation(run)
        bridge, legacy, required_missing, _, pod_bridges = await inventory(run, required_network_id)
        guarded = None if bridge is None and not legacy else {"bridge": bridge, "legacy_bridges": legacy}
        # rules from a rental that has since ended must not outlive it (Docker reuses its address)
        script = (
            link_local_cleanup_script() if guarded is None
            else link_local_drop_script(bridge, legacy, counted=pod_bridges)
        )
        result = await run(_helper(script, generation))
        if result.exit_status != STALE_INVENTORY_EXIT:
            break
        tries += 1
        if attempts is not None and tries >= attempts:
            raise InventoryUnknown("the host's rules kept changing during the inventory")
    lines = (result.stdout or "").splitlines()
    if boot := [line for line in lines if line.startswith("boot restore")]:
        logger.warning(f"Rental egress rules not restored before dockerd after a reboot: {boot}")
        if guarded is not None:
            guarded["boot_restore"] = boot
    if BOOT_LATE_LINE in lines:
        logger.warning("Rental egress: Docker started before the boot copy put the rules back")
        if guarded is not None:
            guarded["boot_late"] = True
    if FORWARD_UNLISTED in lines:
        logger.warning("Rental egress: FORWARD could not be listed; our jump went first, Docker's (if missing) last")
        if guarded is not None:
            guarded["forward_unlisted"] = True
    if uncounted := [line for line in lines if line.startswith(COUNT_FAILED)]:
        logger.warning(f"Rental egress: SSH counting rules not reconciled: {uncounted}")
    if left := [line for line in lines if line.startswith("old jump")]:
        logger.warning(f"Rental egress: an old release's jump was not detached: {left}")
        if guarded is not None:
            guarded["old_jumps_left"] = left
    error = error_of(result)
    if error is None and required_missing:
        error = f"the pod's bridge {required_network_id[:12]} is not in the applied rules"
    # Docker restarts a started pod at boot on its own (unless-stopped): never start one where the boot copy is missing
    if error is None and required_network_id is not None and (not_installed := [b for b in boot if b != NO_BOOT_UNIT]):
        error = not_installed[0]
    return guarded, error


async def verify_rules(
    run: Runner, bridges: list[str] | None = None, required_network_id: str | None = None
) -> tuple[dict | None, str | None]:
    """Read the rules back without changing anything: ({bridge, legacy_bridges, missing}, None) once read, (None, None)
    when there is nothing to guard, (None, error) when the rules could not be read (no DOCKER-USER chain included).
    ``bridges`` names the bridges to read and skips the inventory; else the inventory's judged ones are read (the
    rental bridge, running rentals' and the required one). ``required_network_id`` (a pod's own bridge, read back
    before its start) is inventoried whatever its labels, and is an error when it resolves to no bridge."""
    if bridges is None:
        bridge, legacy, required_missing, bridges, _ = await inventory(run, required_network_id)
        if required_missing:
            return None, f"the pod's bridge {required_network_id[:12]} is not a rental bridge on the host"
        if bridge is None and not legacy:
            return None, None
        if not bridges:
            # only bridges no rental runs on: nothing carries traffic, and each start reads its own back
            return {"bridge": bridge, "legacy_bridges": legacy, "missing": [], "boot": []}, None
    else:
        bridge, legacy = bridges[0], bridges[1:]
    # under the host lock, as every apply: a read between a swap's jump change and its flush would see an emptied chain
    result = await run(_helper(link_local_read_script()))
    error = error_of(result)
    if error is not None:
        return None, error
    why = miss_reasons(result.stdout, bridges)
    found = {"bridge": bridge, "legacy_bridges": legacy, "missing": list(why)}
    if why:
        found["why"] = why
        # already a miss: no boot-copy read can make it a present or an unread one
        return found, None
    # a pod Docker restarts at boot (unless-stopped) never starts where the boot copy is not in place, as apply_rules;
    # read on every read, so the periodic one hides a node the pre-start one would refuse every create on
    boot = await run(_helper(boot_restore_read_script(bridges)))
    if (error := error_of(boot)) is not None:
        return None, error
    found["boot"] = [line for line in (boot.stdout or "").splitlines() if line.startswith("boot restore")]
    return found, None


def error_of(result) -> str | None:
    """A failed run's stderr; for a helper, led by the step it was in and its exit status (and signal, if killed)."""
    if result.exit_status == 0:
        return None
    lines = (result.stderr or "").splitlines()
    steps = [line[len(STEP_MARK) :] for line in lines if line.startswith(STEP_MARK)]
    text = "\n".join(line for line in lines if not line.startswith(STEP_MARK)).strip()
    if not steps:
        return text[-300:] or f"exit {result.exit_status}"
    status = f"exit {result.exit_status}"
    if result.exit_status > 128:
        status += f", signal {result.exit_status - 128}"
    return f"step {steps[-1]} ({status})" + (f": {text[-250:]}" if text else "")


