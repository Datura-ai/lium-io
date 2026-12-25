"""Per-pod SSH counting rules (LIUM-SSH-COUNT): reconciled with the egress apply, never flushed, never failing it."""

import os
import subprocess

from datura import rental_egress
from datura.rental_egress import COUNT_CHAIN, COUNT_FAILED, link_local_cleanup_script, link_local_drop_script

# Rules kept as the exact specs they were added with, in order; -I takes a position; every call is logged
_STUB = r"""#!/bin/sh
echo "$*" >> "$STATE/ops"
[ "$1" = -n ] && shift
op=$1; chain=$2; shift 2
f="$STATE/$chain"
[ "$op $chain" = "${FAIL_ON:-}" ] && exit 4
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


def test_each_pod_bridge_gets_its_two_counting_rules_behind_the_egress_jump(tmp_path):
    env, state, root = _host(tmp_path)

    _run(link_local_drop_script("br-0123456789ab", ["docker0", A], root, counted=[A]), env)

    assert _rules(state) == list(rental_egress._count_rules(A))
    # counting only: no target, and the shared and docker0 bridges get none
    assert all("-j" not in rule for rule in _rules(state))
    docker_user = _rules(state, "DOCKER-USER")
    assert docker_user[0] in (f"-j {chain}" for chain in rental_egress.CHAINS)
    assert docker_user[1] == f"-j {COUNT_CHAIN}"


def test_each_pod_bridge_counts_its_new_outbound_connections_without_dropping_any(tmp_path):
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
    assert _rules(state, "DOCKER-USER").count(f"-j {COUNT_CHAIN}") == 1
    assert _rules(state, "DOCKER-USER")[0] != f"-j {COUNT_CHAIN}"  # the swap's jump stays first


def test_a_bridge_that_left_loses_its_rules_and_a_new_one_gets_them(tmp_path):
    env, state, root = _host(tmp_path)
    _run(link_local_drop_script("br-0123456789ab", [A, B], root, counted=[A, B]), env)
    assert _rules(state) == [*rental_egress._count_rules(A), *rental_egress._count_rules(B)]

    _run(link_local_drop_script("br-0123456789ab", [B], root, counted=[B]), env)

    assert _rules(state) == list(rental_egress._count_rules(B))

    _run(link_local_drop_script("br-0123456789ab", [], root, counted=[]), env)
    assert _rules(state) == []


def test_no_counted_list_leaves_the_apply_as_it_was():
    assert COUNT_CHAIN not in link_local_drop_script("br-0123456789ab", ["docker0"])


def test_a_counting_failure_is_reported_and_never_fails_the_apply(tmp_path):
    env, state, root = _host(tmp_path)

    out = _run(link_local_drop_script("br-0123456789ab", [A], root, counted=[A]), {**env, "FAIL_ON": f"-A {COUNT_CHAIN}"})

    assert f"{COUNT_FAILED}: {rental_egress.ssh_count_rules(A)[0]}" in out.splitlines()
    assert _rules(state) == []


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
