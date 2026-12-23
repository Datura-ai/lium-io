"""Shared helpers for the lium-io e2e suites (run inside the tester container, PYTHONPATH=/app/src)."""

import json
import os
import time

import requests
from bittensor_wallet import Keypair

ENV = os.environ
MINER_URL = f"http://{ENV['E2E_MINER_IP']}:{ENV['E2E_MINER_PORT']}"
EXECUTOR_URL = f"http://{ENV['E2E_EXECUTOR_IP']}:{ENV['E2E_EXECUTOR_PORT']}"
EXECUTOR_IP = ENV["E2E_EXECUTOR_IP"]
EXECUTOR_PORT = int(ENV["E2E_EXECUTOR_PORT"])
EXECUTOR_SSH_PORT = int(ENV["E2E_EXECUTOR_SSH_PORT"])
EXECUTOR_UUID = ENV["E2E_EXECUTOR_UUID"]
DEAD_EXECUTOR_UUID = ENV["E2E_DEAD_EXECUTOR_UUID"]
DEAD_EXECUTOR_IP = ENV["E2E_DEAD_EXECUTOR_IP"]
MINER_IP = ENV["E2E_MINER_IP"]
MINER_PORT = int(ENV["E2E_MINER_PORT"])
VALIDATOR_HOTKEY = ENV["E2E_VALIDATOR_HOTKEY"]
MINER_HOTKEY = ENV["E2E_MINER_HOTKEY"]
POOL_HOTKEY = ENV["E2E_POOL_HOTKEY"]
GPU = ENV.get("E2E_GPU", "") not in ("", "0", "false")
ARTIFACTS = "/e2e/artifacts"


def run(coro):
    """Run a coroutine on the tester's single event loop (tests/conftest.py)."""
    import asyncio

    return asyncio.get_event_loop().run_until_complete(coro)


def sign(kp: Keypair, message: str) -> str:
    return f"0x{kp.sign(message).hex()}"


def ssh_keypair() -> tuple[str, str]:
    """A fresh OpenSSH ed25519 key pair (private PEM text, public line) — what the validator mints per cycle."""
    import asyncssh

    key = asyncssh.generate_private_key("ssh-ed25519")
    return key.export_private_key().decode(), key.export_public_key().decode().strip()


async def ssh_run(host: str, port: int, username: str, private_key: str, command: str, timeout: float = 30) -> tuple[int, str]:
    """Run one command over SSH with a private key; returns (exit_status, stdout). Raises on auth failure."""
    import asyncio

    import asyncssh

    async with asyncio.timeout(timeout):
        async with asyncssh.connect(
            host, port=port, username=username, client_keys=[asyncssh.import_private_key(private_key)], known_hosts=None
        ) as conn:
            result = await conn.run(command, check=False)
            return result.exit_status, result.stdout


def wait_for(fn, timeout: float, interval: float = 2.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = fn()
            if last:
                return last
        except Exception as exc:  # noqa: BLE001 — the caller wants the condition, not the transient
            last = exc
        time.sleep(interval)
    raise AssertionError(f"{what} not met after {timeout}s (last: {last!r})")


def write_artifact(name: str, data) -> None:
    os.makedirs(ARTIFACTS, exist_ok=True)
    with open(os.path.join(ARTIFACTS, name), "w") as f:
        if isinstance(data, str):
            f.write(data)
        else:
            json.dump(data, f, indent=2, default=str)


def http(method: str, url: str, **kw) -> requests.Response:
    kw.setdefault("timeout", 30)
    return requests.request(method, url, **kw)
