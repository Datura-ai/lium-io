import asyncio
from types import SimpleNamespace

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from services import roce_link_probe
from services.task.models import JobResult


def roce_host(uuid: str, roce_address: str, is_rented: bool = False) -> JobResult:
    return JobResult(
        executor_info=ExecutorSSHInfo(
            uuid=uuid,
            address="192.0.2.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
        ),
        score=0,
        job_score=0,
        job_batch_id="batch",
        log_status="info",
        log_text="",
        is_rented=is_rented,
        spec={
            "infiniband_ports": [
                {"link_layer": "Ethernet", "state": "4: ACTIVE", "gids": [f"::ffff:{roce_address}"]}
            ]
        },
    )


def uuids_of(pair: tuple[JobResult, JobResult]) -> frozenset[str]:
    return frozenset(host.executor_info.uuid for host in pair)


def test_a_pair_both_hosts_already_carry_is_not_measured_again():
    a, b, c = (roce_host(uuid, f"10.0.1.{index + 1}") for index, uuid in enumerate("abc"))
    measurement = {"gigabits_per_second": 9.0, "peer_address": "", "measured_at": ""}
    a.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "b"}]
    b.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "a"}]
    # one side only: the other host's result was replaced after the measurement, so measure again
    c.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "a"}]

    rounds = roce_link_probe._rounds_not_measured_yet([a, b, c])

    assert {uuids_of(pair) for one_round in rounds for pair in one_round} == {frozenset("ac"), frozenset("bc")}
    assert all(rounds)


@pytest.mark.parametrize(
    ("server_arch", "client_arch"),
    [("aarch64", "aarch64"), ("x86_64", "x86_64"), (None, None), ("aarch64", "x86_64"), ("x86_64", "aarch64")],
)
def test_each_side_runs_the_probe_built_for_its_cpu(monkeypatch, server_arch, client_arch):
    # prod 21-23 Dec 2026: all 785 runs on GB10 failed with "no matching manifest for linux/arm64/v8"
    server, client = roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2")
    server.spec["machine_arch"], client.spec["machine_arch"] = server_arch, client_arch
    commands: list[str] = []

    class RecordingSSH:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def run(self, command, check, timeout):
            commands.append(command)
            return SimpleNamespace(stdout="", stderr="", exit_status=0)

    monkeypatch.setattr(roce_link_probe, "_connected", lambda info, pkey: RecordingSSH())
    monkeypatch.setattr(roce_link_probe.asyncssh, "import_private_key", lambda key: None)

    asyncio.run(roce_link_probe._measure_pair(server, client, "key", {}))

    runs = [command for command in commands if "docker run" in command]
    assert len(runs) == 2
    for command, arch in zip(runs, (server_arch, client_arch)):
        tag = "0.0.2-arm64" if arch == "aarch64" else "0.0.1"
        assert f" daturaai/lium-rdma-probe:{tag} " in command
