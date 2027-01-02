import asyncio
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from services import overlay_path_probe
from services.const import LIUM_INFRA_CONTAINER_PREFIXES
from services.docker_service import DockerService
from services.overlay_path_probe import OverlayPath
from services.redis_service import RedisWrites, create_started_at_key

from tests.test_roce_link_probe_rounds import roce_host


class FakeSSH:
    def __init__(self, client_output: str = "", server_exit_status: int = 0, port_state: str = "free"):
        self.commands: list[str] = []
        self.client_output = client_output
        self.server_exit_status = server_exit_status
        self.port_state = port_state

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def run(self, command, check, timeout):
        self.commands.append(command)
        if "/proc/1/net/udp" in command:
            return SimpleNamespace(stdout=f"{self.port_state}\n", stderr="", exit_status=0)
        if " run --rm -d " in command:
            return SimpleNamespace(stdout="id\n", stderr="", exit_status=self.server_exit_status)
        if " run --rm " in command:
            return SimpleNamespace(stdout=self.client_output, stderr="", exit_status=0)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


class FakeCreateLock:
    def __init__(self, redis: "FakeRedis", executor_id: str):
        self.redis = redis
        self.executor_id = executor_id

    async def acquire(self, blocking: bool) -> bool:
        assert not blocking
        if self.executor_id in self.redis.locked:
            return False
        self.redis.locked.add(self.executor_id)
        return True

    async def release(self) -> None:
        self.redis.locked.remove(self.executor_id)


class FakeRedis:
    def __init__(self, renting: str = "", just_rented: str = "", locked: str = ""):
        self.renting = renting
        self.just_rented = just_rented
        self.locked = {locked} - {""}
        self.kept: dict[str, str] = {}
        self.lifetimes: set[int | None] = set()
        self.down = False

    def executor_create_lock(self, executor_id: str, ttl_seconds: float) -> FakeCreateLock:
        return FakeCreateLock(self, executor_id)

    async def renting_in_progress(self, miner_hotkey: str, executor_id: str) -> bool:
        return executor_id == self.renting

    async def get(self, key: str) -> bytes | None:
        return b"1.0" if key == create_started_at_key("miner", self.just_rented) else None

    async def mget(self, keys: list[str]) -> list[bytes | None]:
        if self.down:
            raise ConnectionError("redis is down")
        return [self.kept[key].encode() if key in self.kept else None for key in keys]

    async def write_atomically(self, writes: RedisWrites) -> None:
        if self.down:
            raise ConnectionError("redis is down")
        for write in writes.ops:
            key, value = write.args
            self.kept[key] = value
            self.lifetimes.add(write.kwargs["ex"])


def _probe(monkeypatch, server: FakeSSH, client: FakeSSH, redis: FakeRedis | None = None) -> OverlayPath:
    connections = {"a": server, "b": client}
    monkeypatch.setattr(overlay_path_probe, "_connected", lambda info, pkey: connections[info.uuid])
    return asyncio.run(
        overlay_path_probe._probe_pair(
            roce_host("a", "10.0.1.1"),
            roce_host("b", "10.0.1.2"),
            "10.0.1.1",
            "10.0.1.2",
            None,
            redis or FakeRedis(),
            "miner",
        )
    )


@pytest.mark.parametrize("replies", [0, 5])
def test_the_replies_the_client_counted_are_reported(monkeypatch, replies):
    path = _probe(monkeypatch, FakeSSH(), FakeSSH(client_output=f"replies={replies}\n"))

    assert path.replies == replies


def test_a_server_container_that_did_not_start_says_nothing_of_the_path(monkeypatch):
    path = _probe(monkeypatch, FakeSSH(server_exit_status=125), FakeSSH(client_output="replies=0\n"))

    assert path.replies is None


def test_both_containers_publish_the_overlay_port_and_end_by_themselves(monkeypatch):
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")

    _probe(monkeypatch, server, client)

    assert server.commands[-1] == overlay_path_probe.REMOVE_CONTAINER
    for ssh in (server, client):
        [run] = [command for command in ssh.commands if " run --rm " in command]
        assert "--entrypoint timeout" in run and "-p 51820:51820/udp" in run
        assert "&& net=lium-rentals; " in run and " --network $net " in run


def test_an_arm_pair_runs_the_image_the_link_probe_pulled_there(monkeypatch):
    hosts = {uuid: roce_host(uuid, address) for uuid, address in (("a", "10.0.1.1"), ("b", "10.0.1.2"))}
    connections = {"a": FakeSSH(), "b": FakeSSH(client_output="replies=5\n")}
    for host in hosts.values():
        host.spec["machine_arch"] = "aarch64"
    monkeypatch.setattr(overlay_path_probe, "_connected", lambda info, pkey: connections[info.uuid])

    asyncio.run(
        overlay_path_probe._probe_pair(
            hosts["a"], hosts["b"], "10.0.1.1", "10.0.1.2", None, FakeRedis(), "miner"
        )
    )

    for ssh in connections.values():
        [run] = [command for command in ssh.commands if " run --rm " in command]
        assert " daturaai/lium-rdma-probe:0.0.2-arm64 " in run


def test_the_server_sends_to_the_client_before_it_hears_from_it():
    """A host that takes only replies drops the client's datagrams until its own container has sent one."""
    script = overlay_path_probe._ECHO_SERVER.replace("0.0.0.0", "127.0.0.2")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.bind(("127.0.0.3", 51820))
        client.settimeout(10)
        server = subprocess.Popen([sys.executable, "-c", script, "127.0.0.3"])
        try:
            data, address = client.recvfrom(64)
            assert (data, address) == (b"lium-peer", ("127.0.0.2", 51820))
            client.sendto(b"lium-overlay-0", address)
            while data == b"lium-peer":
                data = client.recv(64)
        finally:
            server.kill()
    assert data == b"lium-overlay-0"


@pytest.mark.parametrize("echoes", [True, False])
def test_the_servers_own_packets_do_not_use_up_the_clients_reads(echoes):
    """As many queued `lium-peer` packets as the client sends datagrams once made a good pair show 0 replies."""
    script = overlay_path_probe._ECHO_CLIENT.replace("0.0.0.0", "127.0.0.4")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
        server.bind(("127.0.0.3", 51820))
        server.settimeout(10)
        with subprocess.Popen([sys.executable, "-c", script, "127.0.0.3"], stdout=subprocess.PIPE, text=True) as client:
            for _ in range(overlay_path_probe.DATAGRAMS):
                data, address = server.recvfrom(64)
                for _ in range(overlay_path_probe.DATAGRAMS):
                    server.sendto(b"lium-peer", address)
                if echoes:
                    server.sendto(data, address)
            output, _ = client.communicate(timeout=10)
    assert output == f"replies={overlay_path_probe.DATAGRAMS if echoes else 0}\n"


def _container_starts(ssh: FakeSSH) -> int:
    return sum(" run --rm " in command for command in ssh.commands)


@pytest.mark.parametrize("busy_side", ["server", "client"])
def test_a_held_overlay_port_is_left_alone(monkeypatch, busy_side):
    server = FakeSSH(port_state="busy" if busy_side == "server" else "free")
    client = FakeSSH(port_state="busy" if busy_side == "client" else "free")

    path = _probe(monkeypatch, server, client)

    assert path.replies is None
    assert _container_starts(server) == _container_starts(client) == 0


def test_our_own_container_of_a_failed_round_does_not_hold_the_port(monkeypatch):
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")

    _probe(monkeypatch, server, client)

    for ssh in (server, client):
        first = ssh.commands[0]
        assert first.index(overlay_path_probe.REMOVE_CONTAINER_AND_WAIT) < first.index("/proc/1/net/udp")


@pytest.mark.parametrize("taken_by", ["renting", "just_rented", "locked"])
@pytest.mark.parametrize("host, server_starts", [("a", 0), ("b", 1)])
def test_no_container_starts_on_a_host_that_a_renter_took(monkeypatch, taken_by, host, server_starts):
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")

    path = _probe(monkeypatch, server, client, FakeRedis(**{taken_by: host}))

    assert path.replies is None
    assert _container_starts(server) == server_starts and _container_starts(client) == 0
    if server_starts:
        assert server.commands[-1] == overlay_path_probe.REMOVE_CONTAINER


@pytest.mark.parametrize("fails", [False, True])
def test_a_container_starts_only_under_the_create_lock_of_its_host(monkeypatch, fails):
    redis = FakeRedis()
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")
    held_at_start: list[set[str]] = []
    for ssh in (server, client):
        run = ssh.run

        async def watched(command, check, timeout, run=run):
            if " run --rm " in command:
                held_at_start.append(set(redis.locked))
                if fails:
                    raise OSError("connection lost")
            return await run(command, check, timeout)

        ssh.run = watched

    if fails:
        with pytest.raises(OSError):
            _probe(monkeypatch, server, client, redis)
    else:
        _probe(monkeypatch, server, client, redis)

    assert held_at_start == ([{"a"}] if fails else [{"a"}, {"b"}])
    assert redis.locked == set()


@pytest.mark.asyncio
async def test_a_cluster_rent_removes_the_probe_before_it_checks_the_port():
    ssh = SimpleNamespace(commands=[])

    async def run(command):
        ssh.commands.append(command)
        return SimpleNamespace(stdout="")

    ssh.run = run

    await DockerService._assert_cluster_overlay_port_free(ssh, {})

    [command] = ssh.commands
    assert command.index("docker rm -f lium_roce_probe_overlay") < command.index("docker ps")


def test_a_rent_waits_until_a_removal_in_progress_ends(tmp_path):
    """Docker refuses a second `rm` of a container that is being removed, and the port is still held then."""
    calls = tmp_path / "calls"
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$1" >> {calls}\n[ "$1" = rm ] && exit 1\n[ $(grep -c container {calls}) -lt 3 ]\n'
    )
    docker.chmod(0o755)

    subprocess.run(
        ["/bin/sh", "-c", overlay_path_probe.REMOVE_CONTAINER_AND_WAIT],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, check=True, timeout=10,
    )

    assert calls.read_text().split() == ["rm", "container"] * 3


@pytest.mark.parametrize("slow_call", ["renting_in_progress", "release"])
def test_a_slow_redis_neither_outlives_the_lock_nor_holds_the_sweep(monkeypatch, slow_call):
    monkeypatch.setattr(overlay_path_probe, "REDIS_TIMEOUT_SECONDS", 0.01)

    async def hang(*_):
        await asyncio.sleep(60)

    monkeypatch.setattr(FakeRedis if slow_call == "renting_in_progress" else FakeCreateLock, slow_call, hang)
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")
    began = time.monotonic()

    if slow_call == "release":
        assert _probe(monkeypatch, server, client).replies == 5
    else:
        with pytest.raises(TimeoutError):
            _probe(monkeypatch, server, client)
        assert _container_starts(server) == 0

    assert time.monotonic() - began < 5


def test_a_start_that_hangs_on_opening_its_channel_ends_with_the_lock_held(monkeypatch):
    monkeypatch.setattr(overlay_path_probe, "COMMAND_TIMEOUT_SECONDS", 0.05)
    redis, server = FakeRedis(), FakeSSH()
    run = server.run

    async def hang_on_start(command, check, timeout):
        if " run --rm " in command:
            await asyncio.sleep(60)
        return await run(command, check, timeout)

    server.run = hang_on_start
    began = time.monotonic()

    with pytest.raises(TimeoutError):
        _probe(monkeypatch, server, FakeSSH(), redis)

    assert time.monotonic() - began < 5 and redis.locked == set()


def test_the_container_name_is_excused_by_the_provider_load_gate():
    assert overlay_path_probe.OVERLAY_PROBE_CONTAINER_NAME.startswith(LIUM_INFRA_CONTAINER_PREFIXES)


@pytest.mark.parametrize("local_address, state", [("00000000:CA6C", "busy"), ("00000000:0035", "free")])
def test_the_overlay_port_state_comes_from_the_local_address(tmp_path, local_address, state):
    table = tmp_path / "udp"
    table.write_text(f"  sl  local_address rem_address\n  1: {local_address} 00000000:CA6C 07\n")
    awk = "awk" + overlay_path_probe._OVERLAY_PORT_STATE.split("|| awk", 1)[1]

    completed = subprocess.run(
        awk.replace("/proc/1/net/udp6", "/dev/null").replace("/proc/1/net/udp", str(table)),
        shell=True, capture_output=True, text=True,
    )

    assert completed.stdout.strip() == state


def _measured(hosts: list, gigabits_per_second: float | None) -> list:
    for host in hosts:
        host.spec["roce_link_measurements"] = [
            {"peer_executor_uuid": peer.executor_info.uuid, "gigabits_per_second": gigabits_per_second}
            for peer in hosts
            if peer is not host
        ]
    return hosts


async def _swept(monkeypatch, hosts: list, path_of=None, redis: FakeRedis | None = None) -> list[str]:
    """The hosts of every probed pair; `path_of(server, client)` is what the pair shows, by default no answer at all."""
    probed: list[str] = []

    async def probe(server, client, *_):
        pair = (server.executor_info.uuid, client.executor_info.uuid)
        probed.extend(pair)
        if path_of is None:
            raise OSError("unreachable")
        return OverlayPath(**{"server_overlay_port": "free", "client_overlay_port": "free", "error": "", **path_of(*pair)})

    monkeypatch.setattr(overlay_path_probe, "_probe_pair", probe)
    monkeypatch.setattr(overlay_path_probe.asyncssh, "import_private_key", lambda key: None)
    await overlay_path_probe.probe_and_log(hosts, "key", {}, time.monotonic(), redis or FakeRedis(), "miner")
    return sorted(probed)


def _measured_pairs(hosts: list) -> set[str]:
    return {
        "-".join(sorted((host.executor_info.uuid, link["peer_executor_uuid"])))
        for host in hosts
        for link in host.spec["roce_link_measurements"]
        if link["gigabits_per_second"] is not None
    }


def _segment(size: int) -> list:
    return _measured([roce_host(f"h{index}", f"10.0.1.{index + 1}") for index in range(size)], 97.8)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [None, {"replies": 5}, {"replies": None, "error": "taken by a renter"}])
async def test_each_host_meets_three_peers_and_keeps_its_links_without_a_failure(monkeypatch, path):
    hosts = _segment(6)
    before = _measured_pairs(hosts)

    probed = await _swept(monkeypatch, hosts, path and (lambda *_: path))

    assert probed == sorted([host.executor_info.uuid for host in hosts] * 3)
    assert _measured_pairs(hosts) == before and len(before) == 15


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [5, 6])
@pytest.mark.parametrize("busy", [False, True])
async def test_a_host_without_an_overlay_loses_every_link_and_its_peers_keep_theirs(monkeypatch, size, busy):
    hosts = _segment(size)

    def path_of(server, client):
        if "h2" not in (server, client):
            return {"replies": 5}
        if busy:
            return {"replies": None, "server_overlay_port" if server == "h2" else "client_overlay_port": "busy"}
        return {"replies": 0}

    await _swept(monkeypatch, hosts, path_of)

    names = [host.executor_info.uuid for host in hosts if host.executor_info.uuid != "h2"]
    assert _measured_pairs(hosts) == {f"{a}-{b}" for a in names for b in names if a < b}


@pytest.mark.asyncio
async def test_a_good_host_that_met_only_the_two_failing_hosts_keeps_its_links(monkeypatch):
    hosts = _segment(5)
    failing = {"h0", "h2"}
    met_by_h3 = set()

    def path_of(*pair):
        if "h3" in pair:
            met_by_h3.update(set(pair) - {"h3"})
        return {"replies": 0 if failing & set(pair) else 5}

    await _swept(monkeypatch, hosts, path_of)

    assert met_by_h3 == failing
    good = sorted({host.executor_info.uuid for host in hosts} - failing)
    assert _measured_pairs(hosts) == {f"{a}-{b}" for a in good for b in good if a < b}


@pytest.mark.asyncio
@pytest.mark.parametrize("taken_by", ["renting", "just_rented"])
@pytest.mark.parametrize("path", [{"replies": 0}, {"replies": None, "server_overlay_port": "busy"}])
async def test_a_host_a_renter_took_during_the_cycle_costs_no_link(monkeypatch, taken_by, path):
    hosts = _segment(2)

    await _swept(monkeypatch, hosts, lambda *_: path, FakeRedis(**{taken_by: "h0"}))

    assert _measured_pairs(hosts) == {"h0-h1"}


def test_the_echo_server_outlives_the_slowest_client_start(monkeypatch):
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")

    _probe(monkeypatch, server, client)

    [run] = [command for command in server.commands if " run --rm -d " in command]
    lifetime = int(run.split("--entrypoint timeout ")[1].split()[1])
    assert lifetime > overlay_path_probe.COMMAND_TIMEOUT_SECONDS + 2 * overlay_path_probe.REDIS_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_one_silent_pair_costs_only_its_own_link(monkeypatch):
    hosts = _segment(4)

    await _swept(monkeypatch, hosts, lambda *pair: {"replies": 0 if set(pair) == {"h0", "h1"} else 5})

    assert _measured_pairs(hosts) == {"h0-h2", "h0-h3", "h1-h2", "h1-h3", "h2-h3"}


@pytest.mark.asyncio
async def test_what_was_seen_counts_when_the_cycle_ends_the_sweep(monkeypatch):
    hosts = _segment(2)
    monkeypatch.setattr(overlay_path_probe, "budget_left_for_probe", lambda started: 0.05)
    monkeypatch.setattr(overlay_path_probe, "PROBE_MINIMUM_BUDGET_SECONDS", 0)
    probe_every_round = overlay_path_probe._probe_every_round

    async def then_hang(*args):
        await probe_every_round(*args)
        await asyncio.sleep(60)

    monkeypatch.setattr(overlay_path_probe, "_probe_every_round", then_hang)

    await _swept(monkeypatch, hosts, lambda *_: {"replies": 0})

    assert _measured_pairs(hosts) == set()


@pytest.mark.asyncio
async def test_a_pair_with_no_measured_rdma_link_is_not_probed(monkeypatch):
    hosts = [roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2")]

    assert await _swept(monkeypatch, _measured(hosts, None)) == []


@pytest.mark.asyncio
async def test_no_probe_when_the_cycle_has_no_time_left(monkeypatch):
    hosts = [roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2")]
    monkeypatch.setattr(overlay_path_probe, "budget_left_for_probe", lambda started: 5.0)
    monkeypatch.setattr(overlay_path_probe, "_probe_every_round", lambda *_: pytest.fail("probed"))

    await overlay_path_probe.probe_and_log(hosts, "key", {}, 0.0, FakeRedis(), "miner")


@pytest.mark.asyncio
@pytest.mark.parametrize("size, cycles", [(4, 1), (5, 2), (6, 2), (13, 5)])
async def test_every_pair_is_probed_in_as_few_cycles_as_three_rounds_a_cycle_allow(monkeypatch, size, cycles):
    redis = FakeRedis()

    for _ in range(cycles):
        await _swept(monkeypatch, _segment(size), lambda *_: {"replies": 5}, redis)

    assert len(redis.kept) == size * (size - 1) // 2
    assert redis.lifetimes == {overlay_path_probe.REMEMBERED_PROBE_SECONDS}


@pytest.mark.asyncio
async def test_hosts_with_a_held_port_do_not_keep_the_other_pairs_from_the_probe(monkeypatch):
    redis = FakeRedis()
    probed_pairs: list[set[str]] = []

    def path_of(*pair):
        probed_pairs.append(set(pair))
        return {"replies": 5} if set(pair) == {"h0", "h1"} else {"replies": None, "server_overlay_port": "busy"}

    for _ in range(2):
        await _swept(monkeypatch, _segment(5), path_of, redis)

    assert {"h0", "h1"} in probed_pairs


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [4, 5, 6])
async def test_a_segment_where_no_pair_answers_has_no_link_after_two_cycles(monkeypatch, size):
    redis = FakeRedis()
    await _swept(monkeypatch, _segment(size), lambda *_: {"replies": 0}, redis)
    measured_again = _segment(size)

    await _swept(monkeypatch, measured_again, lambda *_: {"replies": 0}, redis)

    assert _measured_pairs(measured_again) == set()


@pytest.mark.asyncio
async def test_the_one_pair_that_answers_in_a_silent_segment_keeps_its_link(monkeypatch):
    redis = FakeRedis()

    def path_of(*pair):
        return {"replies": 5 if set(pair) == {"h0", "h1"} else 0}

    await _swept(monkeypatch, _segment(5), path_of, redis)
    measured_again = _segment(5)

    await _swept(monkeypatch, measured_again, path_of, redis)

    assert _measured_pairs(measured_again) == {"h0-h1"}


@pytest.mark.asyncio
async def test_an_answer_older_than_the_kept_time_no_longer_holds_the_link(monkeypatch):
    redis = FakeRedis()
    await _swept(monkeypatch, _segment(2), lambda *_: {"replies": 0}, redis)
    later = time.time() + overlay_path_probe.REMEMBERED_ANSWER_SECONDS + 1
    monkeypatch.setattr(overlay_path_probe.time, "time", lambda: later)
    measured_again = _segment(2)

    await _swept_without_time(monkeypatch, measured_again, redis)

    assert _measured_pairs(measured_again) == {"h0-h1"}


async def _swept_without_time(monkeypatch, hosts: list, redis: FakeRedis) -> None:
    monkeypatch.setattr(overlay_path_probe, "budget_left_for_probe", lambda started: 5.0)
    await _swept(monkeypatch, hosts, lambda *_: pytest.fail("probed"), redis)


@pytest.mark.asyncio
async def test_a_silent_pair_stays_without_a_link_in_a_cycle_that_has_no_time_for_the_probe(monkeypatch):
    redis = FakeRedis()
    await _swept(monkeypatch, _segment(4), lambda *pair: {"replies": 0 if set(pair) == {"h0", "h1"} else 5}, redis)
    measured_again = _segment(4)

    await _swept_without_time(monkeypatch, measured_again, redis)

    assert _measured_pairs(measured_again) == {"h0-h2", "h0-h3", "h1-h2", "h1-h3", "h2-h3"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_path, link_is_back",
    [({"replies": 5}, True), ({"replies": 0}, False), ({"replies": None, "error": "no container"}, False)],
)
async def test_only_a_reply_gives_a_silent_pair_its_link_back(monkeypatch, later_path, link_is_back):
    redis = FakeRedis()
    await _swept(monkeypatch, _segment(2), lambda *_: {"replies": 0}, redis)
    measured_again = _segment(2)

    await _swept(monkeypatch, measured_again, lambda *_: later_path, redis)

    assert (_measured_pairs(measured_again) == {"h0-h1"}) is link_is_back


@pytest.mark.asyncio
async def test_without_redis_the_cycle_changes_no_link(monkeypatch):
    redis = FakeRedis()
    redis.down = True
    hosts = _segment(4)

    probed = await _swept(monkeypatch, hosts, lambda *_: {"replies": 0}, redis)

    assert probed == [] and len(_measured_pairs(hosts)) == 6


@pytest.mark.asyncio
async def test_a_pair_whose_probe_fails_every_time_does_not_keep_the_other_pairs_from_the_probe(monkeypatch):
    redis = FakeRedis()
    probed_pairs: list[set[str]] = []

    def path_of(*pair):
        probed_pairs.append(set(pair))
        if "h0" in pair:
            raise OSError("unreachable")
        return {"replies": 5}

    for _ in range(2):
        await _swept(monkeypatch, _segment(6), path_of, redis)

    assert len({frozenset(pair) for pair in probed_pairs}) == 15


@pytest.mark.asyncio
async def test_two_groups_that_reach_only_their_own_hosts_keep_the_links_inside_each_group(monkeypatch):
    redis = FakeRedis()
    groups = [{"h0", "h4"}, {"h1", "h2", "h3", "h5"}]

    def path_of(*pair):
        return {"replies": 5 if any(set(pair) <= group for group in groups) else 0}

    for _ in range(4):
        hosts = _segment(6)
        await _swept(monkeypatch, hosts, path_of, redis)

    assert _measured_pairs(hosts) == {"h0-h4", "h1-h2", "h1-h3", "h1-h5", "h2-h3", "h2-h5", "h3-h5"}
