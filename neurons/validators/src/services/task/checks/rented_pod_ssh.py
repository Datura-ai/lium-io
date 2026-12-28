"""One SSH probe of a rented pod's mapped port, from outside the container.

``services/pod_ssh_probe.py`` calls it once per listed rented pod with an ssh_port at the start of each cycle. The
result is an observation the validator reports with the node's result, never a verdict: nothing here
changes a score.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import NamedTuple

import asyncssh
from asyncssh.packet import SSHPacket
from asyncssh.public_key import get_public_key_algs
from protocol.vc_protocol.validator_requests import PodSshResult

from ...node_host import dial_public, open_public_connection


class ConnectOutcome(NamedTuple):
    result: PodSshResult
    # The OS error behind a failed connect (ECONNREFUSED, EHOSTUNREACH, …); None otherwise.
    errno: int | None = None


async def _dial(host: str, port: int) -> socket.socket:
    """``dial_public``, on a new connection after one second and again after two. Some routes lose every packet of one
    connection and carry the next; the kernel's own retries keep the source port, so they are lost with it."""
    for _ in range(2):
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(1):
                return await dial_public(host, port)
    return await dial_public(host, port)


async def tcp_connect_fault(host: str, port: int, timeout: float) -> ConnectOutcome:
    """Connect to ``host:port`` and complete the SSH key exchange on that one connection, without a login.

    ``banner`` means the server's host key arrived: the identification line was read and the key
    exchange finished, which is the point a renter's login gets to before it authenticates. The
    identification line alone is not enough: a mapped port is answered by docker-proxy on the host
    (it accepts even when nothing listens inside the container, then closes), and a host can send the
    line and then stall the key exchange, so a renter's login hangs while the line looked fine.

    ``timeout`` is one deadline for the connect and the key exchange together. A connect that does not
    complete by then is ``timeout``; one the host turns away (any ``OSError``) is ``refused`` with its
    errno; a peer that accepts and then closes, sends something other than SSH, or does not finish the
    key exchange within the rest of the deadline is ``no_banner``. A server whose host key types asyncssh
    does not know can finish it only with a newer client: that one is ``banner`` too.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    try:
        async with asyncio.timeout_at(deadline):
            sock = await _dial(host, port)
    except TimeoutError:
        return ConnectOutcome(PodSshResult.TIMEOUT)
    except OSError as exc:
        return ConnectOutcome(PodSshResult.REFUSED, exc.errno)
    try:
        async with asyncio.timeout_at(deadline):
            key = await asyncssh.get_server_host_key(host, port, sock=sock, config=None)
    except Exception:  # any failed key exchange, a malformed reply's ValueError too, is no answer
        key = None
    finally:
        sock.close()
    answered = key is not None or await _host_key_types_unknown_to_us(host, port, deadline)
    return ConnectOutcome(PodSshResult.BANNER if answered else PodSshResult.NO_BANNER)


async def _host_key_types_unknown_to_us(host: str, port: int, deadline: float) -> bool:
    """The server sends its algorithm list (KEXINIT, RFC 4253 7.1), and asyncssh knows none of its host key types."""
    writer = None
    try:
        async with asyncio.timeout_at(deadline):
            reader, writer = await open_public_connection(host, port)
            writer.write(b"SSH-2.0-lium\r\n")
            await reader.readuntil(b"SSH-2.0-")
            await reader.readline()
            size = int.from_bytes(await reader.readexactly(4))
            packet = SSHPacket(await reader.readexactly(min(size, 35000)))  # RFC 4253's maximum
        packet.get_byte()  # padding length
        if packet.get_byte() != 20:  # SSH_MSG_KEXINIT
            return False
        packet.get_bytes(16)  # cookie
        packet.get_namelist()  # key exchange algorithms
        host_key_types = packet.get_namelist()
        return any(host_key_types) and not set(host_key_types) & set(get_public_key_algs())
    except Exception:  # no list, or not a readable one
        return False
    finally:
        if writer is not None:
            writer.close()
