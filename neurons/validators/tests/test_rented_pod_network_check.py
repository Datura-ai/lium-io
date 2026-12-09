"""DAH-5264 — RentedPodNetworkCheck: a per-pod summary of tracked connections, read on the host; never fails."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import asyncssh
import pytest
from neurons.validators.src.services.task.checks.rented_pod_network import (
    RentedPodNetworkCheck,
    parse_summary,
    read_command,
    socket_read_command,
)
from neurons.validators.src.services.task.messages import RentedPodNetworkMessages as Msg
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from tests.helpers import build_state

SETTINGS = "neurons.validators.src.services.task.checks.rented_pod_network.settings"

TABLE = """\
ipv4     2 tcp      6 117 SYN_SENT src=172.17.0.2 dst=10.0.0.1 sport=40001 dport=2083 [UNREPLIED] src=10.0.0.1 dst=192.168.1.5 sport=2083 dport=40001 mark=0 zone=0 use=2
ipv4     2 tcp      6 117 SYN_SENT src=172.17.0.2 dst=10.0.0.2 sport=40002 dport=2083 [UNREPLIED] src=10.0.0.2 dst=192.168.1.5 sport=2083 dport=40002 mark=0 zone=0 use=2
ipv4     2 tcp      6 431999 ESTABLISHED src=172.17.0.2 dst=151.101.0.223 sport=40003 dport=443 src=151.101.0.223 dst=192.168.1.5 sport=443 dport=40003 [ASSURED] mark=0 zone=0 use=2
ipv4     2 udp      17 29 src=172.17.0.2 dst=10.0.0.3 sport=5000 dport=53 [UNREPLIED] src=10.0.0.3 dst=192.168.1.5 sport=53 dport=5000 mark=0 zone=0 use=2
ipv4     2 tcp      6 300 ESTABLISHED src=172.17.0.9 dst=1.1.1.1 sport=1 dport=443 src=1.1.1.1 dst=172.17.0.9 sport=443 dport=1 [ASSURED] mark=0 zone=0 use=2
"""
TABLE += "".join(
    f"ipv4 2 tcp 6 117 SYN_SENT src=172.17.0.2 dst=10.1.0.{i} sport=4{i:04d} dport=22 [UNREPLIED] "
    f"src=10.1.0.{i} dst=192.168.1.5 sport=22 dport=4{i:04d} mark=0 zone=0 use=2\n"
    for i in range(12)
)


def test_read_command_summarises_a_real_table(tmp_path):
    table = tmp_path / "nf_conntrack"
    table.write_text(TABLE)
    out = subprocess.run(
        ["sh", "-c", read_command(["172.17.0.2", "172.17.0.4"], table=str(table))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pods = parse_summary(out, {"172.17.0.2": "pod_a", "172.17.0.4": "pod_b"})
    a, b = pods
    assert a == {
        "container": "pod_a",
        "flows": 16,
        "unreplied_flows": 15,
        "destinations": 16,
        "unreplied_destinations": 15,
        "top_unreplied_ports": [{"port": "22", "flows": 12}],
    }
    assert b["flows"] == 0 and b["container"] == "pod_b"


def test_read_command_bounds_its_state_and_marks_truncation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "neurons.validators.src.services.task.checks.rented_pod_network._MAX_KEYS", 5
    )
    table = tmp_path / "nf_conntrack"
    table.write_text(TABLE)
    out = subprocess.run(
        ["sh", "-c", read_command(["172.17.0.2"], table=str(table))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.startswith("T\n")
    (pod,) = parse_summary(out, {"172.17.0.2": "pod_a"})
    assert pod["flows"] == 16
    assert pod["destinations"] + pod["unreplied_destinations"] <= 5


def test_read_command_keeps_the_busiest_port_past_500_summary_rows(tmp_path):
    rows = [(port, 10) for port in range(1000, 1600)] + [(2000, 1000)]
    table = tmp_path / "nf_conntrack"
    table.write_text(
        "".join(
            f"ipv4 2 tcp 6 117 SYN_SENT src=172.17.0.2 dst=10.2.{i // 250}.{i % 250} sport=1 dport={port} "
            f"[UNREPLIED] src=10.2.0.1 dst=192.168.1.5 sport={port} dport=1 mark=0 zone=0 use=2\n"
            for port, n in rows
            for i in range(n)
        )
    )
    out = subprocess.run(
        ["sh", "-c", read_command(["172.17.0.2"], table=str(table))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert len(out.splitlines()) > 500
    (pod,) = parse_summary(out, {"172.17.0.2": "pod_a"})
    assert pod["top_unreplied_ports"][0] == {"port": "2000", "flows": 1000}


def test_read_command_keeps_a_read_failure():
    # readable, but reading it fails with an I/O error
    res = subprocess.run(
        ["sh", "-c", read_command(["172.17.0.2"], table="/proc/self/mem")], capture_output=True
    )
    assert res.returncode not in (0, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_status", "reason"),
    [
        (0, Msg.SUMMARY.reason),
        (1, Msg.UNREAD.reason),
        (2, Msg.UNREAD.reason),
        (127, Msg.UNREAD.reason),
        (-1, Msg.UNREAD.reason),
    ],
)
async def test_only_a_successful_read_is_a_summary(context_factory, exit_status, reason):
    # an empty table read successfully is zero traffic; a failed or killed read is no evidence
    result = await _run(_ctx(context_factory, _ssh("", table_exit=exit_status)))
    assert result.passed is True
    assert result.event.reason_code == reason


@pytest.mark.asyncio
async def test_truncated_summary_is_flagged(context_factory):
    result = await _run(_ctx(context_factory, _ssh("T\nS 172.17.0.2 9 3 5 3\n")))
    assert result.event.what_we_saw["truncated"] is True


def test_read_command_without_table_exits_3(tmp_path):
    res = subprocess.run(["sh", "-c", read_command(["172.17.0.2"], table=str(tmp_path / "x"))])
    assert res.returncode == 3


def _ssh(
    summary="",
    table_exit=0,
    sockets="",
    sockets_exit=0,
    inspect="/pod_1 4242 172.17.0.2\n",
    raise_exc=None,
):
    commands = []

    async def run(cmd, *args, **kwargs):
        commands.append(cmd)
        if raise_exc is not None:
            raise raise_exc
        if cmd.startswith("/usr/bin/docker inspect"):
            return SimpleNamespace(exit_status=0, stdout=inspect, stderr="")
        if cmd.startswith("e=0;"):  # the socket fallback
            return SimpleNamespace(exit_status=sockets_exit, stdout=sockets, stderr="")
        return SimpleNamespace(exit_status=table_exit, stdout=summary, stderr="")

    return SimpleNamespace(run=run, commands=commands)


def _rentals_snapshot(address="172.17.0.2", pid=4242):
    return {
        "snapshot": {
            "containers": [
                {
                    "id": "a" * 64,
                    "name": "pod_1",
                    "state": "running",
                    "host_pid": pid,
                    "lium": {"owned": True, "pod_id": "1", "container_type": "pod"},
                    "labels": {"io.lium.pod_id": "1"},
                    "resources": {},
                    "network": {
                        "mode": f"lium-rentals-{pid}",
                        "host": False,
                        "networks": [
                            {
                                "name": f"lium-rentals-{pid}",
                                "network_id": "n",
                                "ip_address": address,
                            }
                        ],
                        "ports": [
                            {"container_port": "22/tcp", "host_ip": "0.0.0.0", "host_port": 20022}
                        ],
                    },
                }
            ],
            "self_container_id": None,
            "errors": [],
            "bounds": {},
        },
        "nonce": "nonce",
        "executor_uuid": "executor-123",
        "collected_at": 1_800_000_000,
        "elapsed_ms": 10,
        "build_sha": "abc1234",
        "round_trip_ms": 20,
    }


def _ctx(context_factory, ssh, pods=True, pid_mode="host", names=("pod_1",), snapshot=None):
    rented = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[
                    RentedPod(pod_id=str(i), container_name=n, status="RUNNING")
                    for i, n in enumerate(names, 1)
                ]
                if pods
                else [],
            )
        }
    )
    specs = {"executor_pid_mode": pid_mode} if pid_mode is not None else {}
    return context_factory(
        state=build_state(rented_data=rented, specs=specs, rentals_snapshot=snapshot), ssh=ssh
    )


async def _run(ctx, limit=256, rentals=False):
    with patch(SETTINGS) as s:
        s.RENTED_POD_OUTBOUND_FANOUT_DESTINATIONS = limit
        s.VALIDATOR_LIUMD_RENTALS = rentals
        return await RentedPodNetworkCheck().run(ctx)


@pytest.mark.asyncio
async def test_summary_below_limit(context_factory):
    result = await _run(_ctx(context_factory, _ssh("S 172.17.0.2 9 3 5 3\n")))
    assert result.passed is True
    assert result.event.reason_code == Msg.SUMMARY.reason
    assert result.event.what_we_saw["pods"][0]["unreplied_destinations"] == 3


@pytest.mark.asyncio
async def test_the_snapshot_path_keeps_the_summary(context_factory):
    summary = "S 172.17.0.2 9 3 5 3\n"
    old = await _run(_ctx(context_factory, _ssh(summary)))
    ssh = _ssh(summary)
    new = await _run(_ctx(context_factory, ssh, snapshot=_rentals_snapshot()), rentals=True)
    assert new.passed is True
    assert new.event.reason_code == old.event.reason_code == Msg.SUMMARY.reason
    assert new.event.what_we_saw["pods"] == old.event.what_we_saw["pods"]
    assert new.event.what_we_saw["facts_source"] == "liumd_snapshot"
    assert not any(cmd.startswith("/usr/bin/docker inspect") for cmd in ssh.commands)


@pytest.mark.asyncio
async def test_the_snapshot_path_keeps_the_socket_fallback(context_factory):
    ssh = _ssh(table_exit=3, sockets="S 4242 900 800 850 800 2\n")
    result = await _run(
        _ctx(context_factory, ssh, snapshot=_rentals_snapshot(pid=4242)), rentals=True
    )
    assert result.event.reason_code == Msg.FANOUT.reason
    assert result.event.what_we_saw["source"] == "sockets"
    assert result.event.what_we_saw["pods"][0]["raw_sockets"] == 2
    assert not any(cmd.startswith("/usr/bin/docker inspect") for cmd in ssh.commands)


@pytest.mark.asyncio
async def test_a_pod_missing_from_the_snapshot_falls_back_to_docker_inspect(context_factory):
    ssh = _ssh("S 172.17.0.2 9 3 5 3\n")
    missing = _rentals_snapshot()
    missing["snapshot"]["containers"] = []
    result = await _run(_ctx(context_factory, ssh, snapshot=missing), rentals=True)
    assert result.event.reason_code == Msg.SUMMARY.reason
    assert any(cmd.startswith("/usr/bin/docker inspect") for cmd in ssh.commands)
    assert "facts_source" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_flag_off_keeps_the_docker_inspect_path(context_factory):
    ssh = _ssh("S 172.17.0.2 9 3 5 3\n")
    result = await _run(_ctx(context_factory, ssh, snapshot=_rentals_snapshot()))
    assert result.event.reason_code == Msg.SUMMARY.reason
    assert any(cmd.startswith("/usr/bin/docker inspect") for cmd in ssh.commands)
    assert "facts_source" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_every_summary_is_logged_at_info(context_factory, caplog):
    with caplog.at_level("INFO"):
        await _run(_ctx(context_factory, _ssh("S 172.17.0.2 9 3 5 3\n")))
        await _run(_ctx(context_factory, _ssh("S 172.17.0.2 4 1 2 1\n")))
    logged = [
        r.msg.extra["pods"][0]["flows"]
        for r in caplog.records
        if r.levelname == "INFO" and getattr(r.msg, "message", None) == Msg.SUMMARY.event
    ]
    assert logged == [9, 4]


@pytest.mark.asyncio
async def test_many_unreplied_destinations_warn_but_pass(context_factory):
    result = await _run(
        _ctx(context_factory, _ssh("S 172.17.0.2 900 800 850 800\nP 172.17.0.2 2083 700\n"))
    )
    assert result.passed is True
    assert result.event.reason_code == Msg.FANOUT.reason
    assert result.event.what_we_saw["pods"][0]["top_unreplied_ports"] == [
        {"port": "2083", "flows": 700}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ssh",
    [
        _ssh(table_exit=3),
        _ssh(table_exit=3, sockets_exit=1, sockets="S 4242 1 0 1 0 0\n"),
        _ssh(table_exit=3, inspect="/pod_1 0 172.17.0.2\n"),
        _ssh(inspect="/pod_1 <no value>\n"),
        _ssh(raise_exc=asyncssh.ConnectionLost("gone")),
        _ssh(
            table_exit=3,
            inspect="/pod_1 4242 172.17.0.2\n/pod_2 4343 172.17.0.3\n",
            sockets="S 4242 1 0 1 0 0\n",
        ),
    ],
)
async def test_unreadable_never_fails(context_factory, ssh):
    result = await _run(_ctx(context_factory, ssh, names=("pod_1", "pod_2")))
    assert result.passed is True
    assert result.event.reason_code == Msg.UNREAD.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("pid_mode", ["", "private", None])
async def test_executor_outside_host_pid_namespace_is_unread(context_factory, pid_mode):
    result = await _run(_ctx(context_factory, _ssh("S 172.17.0.2 9 3 5 3\n"), pid_mode=pid_mode))
    assert result.passed is True
    assert result.event.reason_code == Msg.UNREAD.reason


@pytest.mark.asyncio
async def test_not_rented(context_factory):
    result = await _run(_ctx(context_factory, _ssh(), pods=False))
    assert result.event.reason_code == Msg.NOT_RENTED.reason


HDR = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def _sock(i, local, remote, st):
    return f"{i:4d}: {local} {remote} {st} 00000000:00000000 00:00000000 00000000     0        0 {i} 1\n"


def _fake_proc(tmp_path, pid=4242):
    net = tmp_path / str(pid) / "net"
    net.mkdir(parents=True)
    tcp = [
        _sock(0, "00000000:1F90", "00000000:0000", "0A"),  # listening: not a connection
        _sock(1, "020011AC:9C41", "DF006597:01BB", "01"),  # established to 151.101.0.223:443
        _sock(2, "020011AC:9C42", "DF006597:01BB", "06"),  # time-wait, same destination
    ] + [
        _sock(3 + i, "020011AC:A000", f"{i:02X}00010A:0016", "02") for i in range(12)
    ]  # SYN_SENT :22
    (net / "tcp").write_text(HDR + "".join(tcp))
    (net / "tcp6").write_text(
        HDR + _sock(0, "0" * 32 + ":A001", "0000000000000000FFFF0000DF006597:01BB", "01")
    )
    (net / "udp").write_text(
        HDR
        + _sock(0, "020011AC:1388", "00000000:0000", "07")  # unconnected
        + _sock(1, "020011AC:1389", "0300000A:0035", "01")  # connected to 10.0.0.3:53
    )
    (net / "raw").write_text(HDR + _sock(0, "020011AC:0001", "00000000:0000", "07"))
    return tmp_path


def test_socket_read_command_summarises_real_proc_tables(tmp_path):
    proc = _fake_proc(tmp_path)
    out = subprocess.run(
        ["sh", "-c", socket_read_command([4242, 999], proc=str(proc))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (pod,) = parse_summary(out, {"4242": "pod_a"})
    assert pod == {
        "container": "pod_a",
        "flows": 16,
        "unreplied_flows": 12,
        "destinations": 15,
        "unreplied_destinations": 12,
        "top_unreplied_ports": [{"port": "22", "flows": 12}],
        "raw_sockets": 1,
    }


@pytest.mark.asyncio
async def test_missing_connection_table_falls_back_to_pod_sockets(context_factory):
    ssh = _ssh(table_exit=3, sockets="S 4242 900 800 850 800 2\nP 4242 22 700\n")
    result = await _run(_ctx(context_factory, ssh))
    assert result.passed is True
    assert result.event.reason_code == Msg.FANOUT.reason
    what = result.event.what_we_saw
    assert what["source"] == "sockets"
    assert what["pods"][0]["raw_sockets"] == 2
    assert what["pods"][0]["top_unreplied_ports"] == [{"port": "22", "flows": 700}]


@pytest.mark.asyncio
async def test_no_readable_socket_table_is_unread(context_factory):
    result = await _run(_ctx(context_factory, _ssh(table_exit=3, sockets="")))
    assert result.event.reason_code == Msg.UNREAD.reason
