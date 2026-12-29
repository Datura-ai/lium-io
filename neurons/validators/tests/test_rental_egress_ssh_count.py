"""Per-pod counting rules and the limit on new connections (LIUM-SSH-COUNT): reconciled with the egress apply, never
flushed, never failing it."""

import os
import shutil
import subprocess
import sys

import pytest
from datura import rental_egress
from datura.rental_egress import COUNT_CHAIN, COUNT_FAILED, link_local_cleanup_script, link_local_drop_script

# Rules kept as the exact specs they were added with, in order; -I takes a position; every call is logged
_STUB = r"""#!/bin/sh
echo "$*" >> "$STATE/ops"
[ "$1" = -n ] && shift
op=$1; chain=$2; shift 2
f="$STATE/$chain"
[ "$op $chain" = "${FAIL_ON:-}" ] && exit 4
[ "$op $*" = "${FAIL_RULE:-}" ] && exit 2
case "|${FAIL_CALL:-}|" in *"|$op $chain $*|"*) exit 4 ;; esac
case "$op" in
  -L) [ -f "$f" ] || { echo "iptables: No chain/target/match by that name." >&2; exit 1; } ;;
  -N) [ -f "$f" ] && exit 1; : > "$f" ;;
  -S) [ -f "$f" ] || exit 1; echo "-N $chain"; sed "s/^/-A $chain /" "$f" ;;
  -C) [ -f "$f" ] || exit 2; grep -qxF -- "$*" "$f" || exit 1 ;;
  -A) echo "$*" >> "$f" ;;
  -I) case "$1" in [0-9]*) pos=$1; shift ;; *) pos=1 ;; esac
      awk -v p="$pos" -v r="$*" 'NR == p {print r} {print} END {if (NR < p) print r}' "$f" > "$f.t"; mv "$f.t" "$f" ;;
  -D) grep -qxF -- "$*" "$f" || exit 1
      awk -v r="$*" '$0 == r && !d {d = 1; next} 1' "$f" > "$f.t"; mv "$f.t" "$f" ;;
  -F) : > "$f" ;;
  -X) rm "$f" ;;
esac
"""

A, B = "br-aaaaaaaaaaaa", "br-bbbbbbbbbbbb"


def _host(tmp_path):
    bin_dir, state, root = tmp_path / "bin", tmp_path / "state", tmp_path / "root"
    for d in (bin_dir, state, root):
        d.mkdir()
    for name in ("iptables-nft", "iptables-legacy", "iptables"):
        (bin_dir / name).write_text(_STUB)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("")
    (state / "FORWARD").write_text("-j DOCKER-USER\n")
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}, state, str(root)


def _run(script, env):
    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _rules(state, chain=COUNT_CHAIN):
    return (state / chain).read_text().splitlines()


def _forward_chain(state):
    """The rules of the chain FORWARD jumps to first."""
    return _rules(state, _rules(state, "FORWARD")[0].removeprefix("-j "))


def test_each_pod_bridge_gets_its_rules_behind_the_drops_of_forwards_chain(tmp_path):
    env, state, root = _host(tmp_path)

    _run(link_local_drop_script("br-0123456789ab", ["docker0", A], root, counted=[A]), env)

    assert _rules(state) == list(rental_egress._count_rules(A))
    # only the last one, the limit, has a target
    assert [rule for rule in _rules(state) if "-j" in rule] == [rental_egress.new_connection_limit_rule(A)]
    assert _rules(state)[-1] == rental_egress.new_connection_limit_rule(A)
    *drops, jump = _forward_chain(state)
    assert jump == f"-j {COUNT_CHAIN}"
    assert len(drops) == 6 and all(rule.endswith("-j DROP") for rule in drops)
    assert _rules(state, "DOCKER-USER") == [f"-j {rental_egress.CHAINS[0]}"]


def test_a_rule_of_the_host_that_accepts_a_pods_traffic_stays_behind_the_limit(tmp_path):
    env, state, root = _host(tmp_path)
    (state / "FORWARD").write_text("-s 172.16.0.0/12 -j ACCEPT\n-j DOCKER-USER\n")

    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    assert _rules(state, "FORWARD")[1:] == ["-s 172.16.0.0/12 -j ACCEPT", "-j DOCKER-USER"]
    assert _forward_chain(state)[-1] == f"-j {COUNT_CHAIN}"


def test_the_jump_of_an_earlier_release_goes_so_nothing_counts_twice(tmp_path):
    env, state, root = _host(tmp_path)
    (state / "DOCKER-USER").write_text(f"-j {COUNT_CHAIN}\n-j RETURN\n")
    (state / COUNT_CHAIN).write_text("")

    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    assert _rules(state, "DOCKER-USER") == [f"-j {rental_egress.CHAINS[0]}", "-j RETURN"]


@pytest.mark.parametrize("fails", ["-A LIUM-EGRESS-FWD-A -j", "-D DOCKER-USER -j", "-C DOCKER-USER -j"])
@pytest.mark.parametrize("earlier", [f"-j {COUNT_CHAIN}\n", ""])
def test_the_counting_chain_keeps_exactly_one_jump_when_the_host_refuses_a_step(tmp_path, fails, earlier):
    env, state, root = _host(tmp_path)
    (state / "DOCKER-USER").write_text(f"{earlier}-j RETURN\n")
    script = link_local_drop_script("br-0123456789ab", [A], root, counted=[A])

    def jumps():
        return [*_forward_chain(state), *_rules(state, "DOCKER-USER")].count(f"-j {COUNT_CHAIN}")

    refused = {**env, "FAIL_CALL": f"{fails} {COUNT_CHAIN}"}
    reported = []
    for _ in range(3):  # both chains of the swap
        reported += [line for line in _run(script, refused).splitlines() if line.startswith(COUNT_FAILED)]
        assert jumps() == 1
    assert reported or fails.startswith("-D")  # nothing to delete, nothing refused

    assert COUNT_FAILED not in _run(script, env)  # the next apply without a refusal heals it
    assert jumps() == 1 and _forward_chain(state)[-1] == f"-j {COUNT_CHAIN}"


def test_a_check_that_errors_after_a_refused_append_adds_no_second_jump(tmp_path):
    env, state, root = _host(tmp_path)
    (state / "DOCKER-USER").write_text(f"-j {COUNT_CHAIN}\n-j RETURN\n")
    env["FAIL_CALL"] = f"-A LIUM-EGRESS-FWD-A -j {COUNT_CHAIN}|-C DOCKER-USER -j {COUNT_CHAIN}"

    out = _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env).splitlines()

    assert f"-j {COUNT_CHAIN}" not in _forward_chain(state)
    assert _rules(state, "DOCKER-USER").count(f"-j {COUNT_CHAIN}") == 1
    assert f"{COUNT_FAILED}: no jump" in out and f"{COUNT_FAILED}: DOCKER-USER not read" in out


def test_a_docker_start_keeps_the_jump_and_the_counting_rules(tmp_path):
    env, state, root = _host(tmp_path)
    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    # what the FORWARD boot copy runs
    steps = rental_egress._drop_steps("br-0123456789ab", [A], forward_only=True)
    _run("; ".join([*rental_egress._steps(steps), "exit 0"]), env)

    assert _forward_chain(state)[-1] == f"-j {COUNT_CHAIN}"
    assert _rules(state) == list(rental_egress._count_rules(A))


def test_after_a_reboot_the_counts_and_the_limit_stand_before_docker_starts_a_pod(tmp_path):
    env, state, root = _host(tmp_path)
    (tmp_path / "root/run/systemd/system").mkdir(parents=True)
    systemctl = tmp_path / "bin/systemctl"
    systemctl.write_text('#!/bin/sh\ncase "$1 $3" in "show NeedDaemonReload") echo no ;; show*) echo loaded ;; esac\n')
    systemctl.chmod(0o755)
    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    for chain in [*rental_egress.CHAINS, *rental_egress.FORWARD_CHAINS, COUNT_CHAIN, "DOCKER-USER"]:
        (state / chain).unlink()
    (state / "FORWARD").write_text("")
    for _ in range(2):  # the reboot, then a restart of Docker alone
        for script in (rental_egress.BOOT_SCRIPT, rental_egress.BOOT_FORWARD_SCRIPT):  # the units' order
            _run(f"sh {root}{script}", env)

        assert _rules(state) == list(rental_egress._count_rules(A))
        assert _forward_chain(state)[-1] == f"-j {COUNT_CHAIN}"


def test_each_pod_bridge_counts_all_its_new_outbound_connections(tmp_path):
    env, state, root = _host(tmp_path)

    _run(link_local_drop_script("br-0123456789ab", ["docker0", A], root, counted=[A]), env)

    rule = rental_egress.new_connection_count_rule(A)
    assert rule in _rules(state)
    # leaving the pod's bridge, first packet of a flow only; no target, and nothing a reader of the SSH pair matches
    assert rule.startswith(f"-i {A} -m conntrack --ctstate NEW ! --ctstatus CONFIRMED")
    assert "-j" not in rule and ":22" not in rule and " 22" not in rule
    assert not [r for r in _rules(state) if "docker0" in r]


def test_a_second_apply_never_flushes_the_counting_chain_or_adds_a_second_copy(tmp_path):
    env, state, root = _host(tmp_path)
    for _ in range(3):  # the first apply, then both swap directions
        _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    ops = (state / "ops").read_text().splitlines()
    assert not [op for op in ops if op.startswith(f"-F {COUNT_CHAIN}")]
    assert _rules(state) == list(rental_egress._count_rules(A))
    assert _forward_chain(state).count(f"-j {COUNT_CHAIN}") == 1
    assert len(_rules(state, "FORWARD")) == 2  # one jump of ours, one to DOCKER-USER


def test_a_bridge_that_left_loses_its_rules_and_a_new_one_gets_them(tmp_path):
    env, state, root = _host(tmp_path)
    _run(link_local_drop_script("br-0123456789ab", [A, B], root, counted=[A, B]), env)

    _run(link_local_drop_script("br-0123456789ab", [B], root, counted=[B]), env)

    assert _rules(state) == list(rental_egress._count_rules(B))


def test_no_counted_list_leaves_the_counting_rules_alone():
    assert f"-A {COUNT_CHAIN}" not in (script := link_local_drop_script("br-0123456789ab", ["docker0"]))
    assert f"-D {COUNT_CHAIN}" not in script


def test_a_counting_failure_is_reported_and_never_fails_the_apply(tmp_path):
    env, state, root = _host(tmp_path)

    out = _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), {**env, "FAIL_ON": f"-A {COUNT_CHAIN}"})

    assert f"{COUNT_FAILED}: {rental_egress.ssh_count_rules(A)[0]}" in out.splitlines()
    assert _rules(state) == []


def test_a_host_that_cannot_add_the_limit_reports_it_and_keeps_the_counts(tmp_path):
    env, state, root = _host(tmp_path)
    limit = rental_egress.new_connection_limit_rule(A)

    out = _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), {**env, "FAIL_RULE": f"-A {limit}"})

    assert f"{COUNT_FAILED}: {limit}" in out.splitlines()
    assert _rules(state) == [rule for rule in rental_egress._count_rules(A) if rule != limit]


def test_an_earlier_release_takes_the_limit_out_after_a_rollback():
    # it keeps each rule whose text holds one of its own
    limit = rental_egress.new_connection_limit_rule(A)
    assert not [r for r in (*rental_egress.ssh_count_rules(A), rental_egress.new_connection_count_rule(A)) if r in limit]


def test_a_limit_with_other_numbers_is_replaced(tmp_path):
    env, state, root = _host(tmp_path)
    old = rental_egress.new_connection_limit_rule(A).replace("300/sec", "200/sec")
    (state / COUNT_CHAIN).write_text(f"{old}\n")

    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    assert _rules(state) == list(rental_egress._count_rules(A))


def test_a_check_that_errors_adds_no_second_copy(tmp_path):
    # 1 is "no such rule"; any other failed check must not add a rule that may already be there (double counting)
    env, state, root = _host(tmp_path)
    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    out = _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), {**env, "FAIL_ON": f"-C {COUNT_CHAIN}"})

    assert _rules(state) == list(rental_egress._count_rules(A))
    assert any(line.startswith(COUNT_FAILED) for line in out.splitlines())


def test_cleanup_removes_the_counting_chain_and_its_jump(tmp_path):
    env, state, root = _host(tmp_path)
    _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), env)

    _run(link_local_cleanup_script(root), env)

    assert not (state / COUNT_CHAIN).exists()
    assert f"-j {COUNT_CHAIN}" not in _rules(state, "DOCKER-USER")


# A pod's namespace behind an interface named like its bridge, forwarded to a sink, with the kernel's own iptables, on a
# host whose own rules accept the traffic ahead of DOCKER-USER. argv: the apply. Prints per phase, summed up since the start: connections that got through, counted as new and
# dropped, and packets of the open flow (port 999) that got through; last, the seconds the steady phase took.
_KERNEL = r"""
import subprocess, sys, time
sh = lambda c: subprocess.run(c, shell=True, check=True, capture_output=True, text=True).stdout
pod = subprocess.Popen(["unshare", "-n", "sleep", "120"])
time.sleep(0.5)
IN = f"nsenter -t {pod.pid} -n "
sh(f"ip link add br-aaaaaaaaaaaa type veth peer name eth0 netns {pod.pid}; ip addr add 10.99.0.1/24 dev br-aaaaaaaaaaaa; "
   "ip link set br-aaaaaaaaaaaa up; ip link add sink type dummy; ip addr add 10.98.0.1/24 dev sink; ip link set sink up; "
   "ip neigh add 10.98.0.9 lladdr 02:00:00:00:00:09 dev sink; sysctl -qw net.ipv4.ip_forward=1; "
   "iptables -N DOCKER-USER; iptables -A FORWARD -o sink -p udp ! --dport 999 -j ACCEPT; "
   "iptables -A FORWARD -o sink -p udp --dport 999 -j ACCEPT; iptables -A FORWARD -j DOCKER-USER")
sh(IN + "sh -c 'ip addr add 10.99.0.2/24 dev eth0; ip link set eth0 up; ip route add default via 10.99.0.1'")
def apply():
    out = sh(sys.argv[1])
    assert "not applied" not in out, out  # iptables-nft 1.8.7 prints a rule its -C finds
SEND = '''
import socket, sys, time
first, n, rate, flow = map(int, sys.argv[1:])
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("", 5000))
t = time.monotonic()
for i in range(n):
    s.sendto(b"x", ("10.98.0.9", first + i))
    if flow: s.sendto(b"x", ("10.98.0.9", 999))
    if rate and i % 10 == 9: time.sleep(max(0, t + (i + 1) / rate - time.monotonic()))
    elif not rate and i % 100 == 99: time.sleep(0.002)
'''
def show():
    rows = lambda chain, word: [int(l.split()[0]) for l in sh(f"iptables -vxnL {chain}").splitlines() if word in l]
    (passed, flow), (new, dropped) = rows("FORWARD", " sink "), rows("LIUM-SSH-COUNT", "ctstate")
    print(passed, new, dropped, flow)
def send(first, n, rate, flow=0):
    subprocess.run([*IN.split(), sys.executable, "-c", SEND, str(first), str(n), str(rate), str(flow)], check=True)
try:
    apply()
    send(1000, 500, 250); show()      # below the limit
    send(2000, 9000, 0); show()       # a burst below 10,000
    send(999, 1, 0)                   # opens the flow
    send(20000, 40000, 0); show()     # uses the burst up
    apply()
    show()                            # a second apply
    t = time.monotonic()
    send(61000, 3000, 1000, flow=1)   # three seconds at 1,000 a second, a packet of the open flow with each
    seconds = time.monotonic() - t
    show(); print(seconds)
finally:
    pod.kill()
"""


@pytest.mark.skipif(
    not shutil.which("iptables") or not shutil.which("sudo") or subprocess.run(["sudo", "-n", "true"]).returncode,
    reason="needs root and iptables",
)
def test_the_kernel_drops_only_the_excess_and_no_packet_of_an_open_connection(tmp_path):
    script = link_local_drop_script(None, [A], str(tmp_path), counted=[A])
    done = subprocess.run(
        ["sudo", "-n", "unshare", "-n", sys.executable, "-c", _KERNEL, script],
        capture_output=True, text=True, timeout=110,
    )
    assert done.returncode == 0, done.stderr
    *phases, seconds = done.stdout.splitlines()
    below, burst, used_up, again, steady = [tuple(map(int, line.split())) for line in phases]

    assert below == (500, 500, 0, 0)
    assert burst == (9500, 9500, 0, 0)
    assert again == used_up  # a second apply keeps the counters
    # every new connection is counted, the dropped ones too; the open flow's first packet is one of them
    assert [new for _, new, *_ in (used_up, steady)] == [49501, 52501]
    assert all(passed + dropped + 1 == new for passed, new, dropped, _ in (used_up, steady))
    assert abs(steady[0] - used_up[0] - 300 * float(seconds)) < 300
    assert steady[3] - used_up[3] == 3000  # the open flow lost nothing while new connections were dropped
