"""A rented pod's SSH answers only once the key exchange completes, not on the identification line alone.

A host can pass the banner and then stall the key exchange, so a renter's login hangs before the server's
host key arrives; the probe (and the create's SSH answer check that shares it) must read that as no answer.
"""

from __future__ import annotations

import asyncio

import asyncssh
import pytest
from protocol.vc_protocol.validator_requests import PodSshResult
from services.task.checks.rented_pod_ssh import ConnectOutcome, tcp_connect_fault

SSH2 = b"SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13\r\n"


@pytest.mark.asyncio
async def test_a_banner_whose_key_exchange_never_completes_is_no_banner():
    held: list[asyncio.StreamWriter] = []

    async def banner_then_silence(_reader, writer):
        writer.write(SSH2)
        await writer.drain()
        held.append(writer)  # never answers the client's KEXINIT

    server = await asyncio.start_server(banner_then_silence, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        assert await tcp_connect_fault("127.0.0.1", port, timeout=1.0) == ConnectOutcome(
            PodSshResult.NO_BANNER
        )
    finally:
        for writer in held:
            writer.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        b"SSH-2.0-\xff\xfe\xfd\r\n",  # identification line that is not valid text
        SSH2 + b"\x00\x00\x00\x0c\x0a\x14" + b"\xff" * 10,  # a KEXINIT packet that does not decode
        SSH2 + b"\xff" * 64,  # binary garbage after the identification line
    ],
)
async def test_a_malformed_reply_is_no_banner(reply):
    async def answer_with(_reader, writer):
        writer.write(reply)
        await writer.drain()
        await asyncio.sleep(0.2)
        writer.close()

    server = await asyncio.start_server(answer_with, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        assert await tcp_connect_fault("127.0.0.1", port, timeout=2.0) == ConnectOutcome(
            PodSshResult.NO_BANNER
        )
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_a_server_that_completes_the_key_exchange_is_banner():
    # no login is tried: a server that refuses every key still answers once its host key arrives
    server = await asyncssh.create_server(
        asyncssh.SSHServer,
        "127.0.0.1",
        0,
        server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
    )
    port = server.sockets[0].getsockname()[1]
    try:
        assert await tcp_connect_fault("127.0.0.1", port, timeout=5.0) == ConnectOutcome(
            PodSshResult.BANNER
        )
    finally:
        server.close()
        await server.wait_closed()
