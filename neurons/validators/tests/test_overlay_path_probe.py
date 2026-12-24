import asyncio
from types import SimpleNamespace

from services import overlay_path_probe
from services.redis_service import create_started_at_key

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

    def executor_create_lock(self, executor_id: str, ttl_seconds: float) -> FakeCreateLock:
        return FakeCreateLock(self, executor_id)

    async def renting_in_progress(self, miner_hotkey: str, executor_id: str) -> bool:
        return executor_id == self.renting

    async def get(self, key: str) -> bytes | None:
        return b"1.0" if key == create_started_at_key("miner", self.just_rented) else None


def test_an_arm_pair_runs_the_image_the_link_probe_pulled_there(monkeypatch):
    hosts = {uuid: roce_host(uuid, address) for uuid, address in (("a", "10.0.1.1"), ("b", "10.0.1.2"))}
    connections = {"a": FakeSSH(), "b": FakeSSH(client_output="replies=5\n")}
    for host in hosts.values():
        host.spec["machine_arch"] = "aarch64"
    monkeypatch.setattr(overlay_path_probe, "_connected", lambda info, pkey: connections[info.uuid])

    asyncio.run(overlay_path_probe._probe_pair(hosts["a"], hosts["b"], "10.0.1.1", None, FakeRedis(), "miner"))

    for ssh in connections.values():
        [run] = [command for command in ssh.commands if " run --rm " in command]
        assert " daturaai/lium-rdma-probe:0.0.2-arm64 " in run
