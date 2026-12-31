import asyncio
import logging
import ipaddress
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager

import aiohttp
import asyncssh
import pytest
from aiohttp import web

from neurons.validators.src.services import node_host
from neurons.validators.src.services.node_host import (
    NodeHostError,
    PublicHostResolver,
    dial_validated,
    for_payload_miner,
    node_owner,
    open_public_connection,
    public_host_connector,
    public_host_sock,
)


def _resolves_to(monkeypatch, *addresses, port=None):
    def fake_getaddrinfo(host, requested_port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port or requested_port)) for a in addresses
        ]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)


@pytest.fixture
def listener():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    yield server
    server.close()


@pytest.mark.asyncio
async def test_ip_literal_is_not_resolved(monkeypatch):
    # Arrange
    _resolves_to(monkeypatch)  # would raise if consulted

    # Act
    extra = await public_host_sock("8.8.8.8")  # a public IP literal: dialled as given

    # Assert
    assert extra == {}


@pytest.mark.asyncio
async def test_public_name_returns_a_socket_connected_to_the_validated_address(monkeypatch, listener):
    # Arrange: the name resolves to the local listener, treated as public for this test
    port = listener.getsockname()[1]
    _resolves_to(monkeypatch, "127.0.0.1", port=port)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))

    # Act
    extra = await public_host_sock("gpu-node1.example.net", port, connect_timeout=5)

    # Assert
    sock = extra["sock"]
    try:
        assert sock.getpeername() == ("127.0.0.1", port)
    finally:
        sock.close()


@pytest.mark.asyncio
async def test_open_public_connection_reaches_the_validated_address(monkeypatch, listener):
    # Arrange: the name resolves to the local listener, treated as public for this test
    port = listener.getsockname()[1]
    _resolves_to(monkeypatch, "127.0.0.1", port=port)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))

    # Act
    _, writer = await open_public_connection("gpu-node1.example.net", port)

    # Assert
    try:
        assert writer.get_extra_info("peername") == ("127.0.0.1", port)
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_open_public_connection_gives_up_a_dial_at_its_connect_timeout(monkeypatch):
    # a node that never answers the SYN: the port probe's dial ends at its own budget
    _resolves_to(monkeypatch, "127.0.0.1", port=9)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))

    async def never(loop, infos):
        await asyncio.sleep(60)

    monkeypatch.setattr(node_host, "_dial_first", never)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await open_public_connection("gpu-node1.example.net", 9, connect_timeout=0.2)
    assert time.monotonic() - started < 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["10.0.0.5", "127.0.0.1", "169.254.169.254", "192.168.1.2"])
async def test_name_with_a_non_public_address_is_refused(monkeypatch, bad):
    # Arrange
    _resolves_to(monkeypatch, "8.8.8.8", bad)

    # Act / Assert
    with pytest.raises(NodeHostError, match="non-public"):
        await public_host_sock("gpu-node1.example.net")


@pytest.mark.asyncio
async def test_unresolvable_name_is_refused(monkeypatch):
    # Arrange
    def fail(host, port, *args, **kwargs):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("socket.getaddrinfo", fail)

    # Act / Assert
    with pytest.raises(NodeHostError, match="does not resolve"):
        await public_host_sock("gone.example.net")


@pytest.mark.parametrize(
    "address", ["fec0::1", "64:ff9b::7f00:1", "100::1", "::ffff:127.0.0.1", "::ffff:169.254.169.254", "ff0e::1"]
)
def test_addresses_python_calls_global_but_are_not_public(address):
    """lium-io#2369 review: Python 3.11-3.12 call some of these global (site-local, NAT64 of 127.0.0.1)."""
    assert not node_host.is_public_ip(ipaddress.ip_address(address))


def test_a_dev_stack_admits_only_its_own_private_network(monkeypatch):
    monkeypatch.setattr(node_host, "ALLOWED_PRIVATE_NETWORKS", (ipaddress.ip_network("10.20.0.0/16"),))  # secret-scan: allow
    node_host._check_literal("10.20.30.40", 2200)  # secret-scan: allow
    for address in ("10.21.0.1", "172.16.9.9", "127.0.0.1", "169.254.169.254", "::1"):  # secret-scan: allow
        assert not node_host.is_public_ip(ipaddress.ip_address(address))
    with pytest.raises(node_host.NodeHostError):
        node_host._check_literal("10.21.0.1", 2200)  # secret-scan: allow


@pytest.mark.parametrize("address", ["::ffff:10.20.30.40", "64:ff9b::a14:1e28"])  # secret-scan: allow
def test_a_dev_stack_admits_the_mapped_and_nat64_forms_of_its_network(monkeypatch, address):
    monkeypatch.setattr(node_host, "ALLOWED_PRIVATE_NETWORKS", (ipaddress.ip_network("10.20.0.0/16"),))  # secret-scan: allow
    assert node_host.is_public_ip(ipaddress.ip_address(address))


def test_public_addresses_stay_public():
    assert node_host.is_public_ip(ipaddress.ip_address("8.8.8.8"))
    assert node_host.is_public_ip(ipaddress.ip_address("2001:4860:4860::8888"))
    # review 5981962325: an IPv6-only validator's DNS64 answer for a public A record stays reachable
    assert node_host.is_public_ip(ipaddress.ip_address("64:ff9b::808:808"))
    assert not node_host.is_public_ip(ipaddress.ip_address("64:ff9b::a9fe:a9fe"))  # its NAT64 metadata address is not


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "192.0.2.1", "::1", "[::1]", "fec0::1", "::ffff:127.0.0.1"])
async def test_a_node_registered_at_a_non_public_ip_is_refused_before_any_dial(monkeypatch, host):
    """A node's IP address is reported by its miner and dialled as given: a non-public one is refused like a hostname
    resolving there, on the SSH path (public_host_sock) and the HTTP path (PublicHostResolver)."""
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: pytest.fail("a literal is never looked up"))

    with pytest.raises(NodeHostError, match="not a public address"):
        await public_host_sock(host, 22)
    with pytest.raises(NodeHostError, match="not a public address"):
        await node_host.resolve_public_host(host, 22)


@pytest.mark.asyncio
async def test_a_node_registered_at_a_public_ip_is_dialled_as_given():
    assert await public_host_sock("8.8.8.8", 22) == {}
    assert await node_host.resolve_node_host("8.8.8.8", 22) == []


def test_is_ip_literal():
    assert node_host.is_ip_literal("203.0.113.9") and node_host.is_ip_literal("[2001:db8::1]")
    assert not node_host.is_ip_literal("gpu-node1.example.net")


@pytest.mark.asyncio
async def test_resolver_returns_only_the_checked_public_addresses(monkeypatch):
    # Arrange
    _resolves_to(monkeypatch, "8.8.8.8", "1.1.1.1")

    # Act
    results = await PublicHostResolver().resolve("gpu-node1.example.net", 8080, family=socket.AF_UNSPEC)

    # Assert
    assert sorted(r["host"] for r in results) == ["1.1.1.1", "8.8.8.8"]
    assert {(r["hostname"], r["port"]) for r in results} == {("gpu-node1.example.net", 8080)}


@pytest.mark.asyncio
async def test_resolver_refuses_a_name_with_a_metadata_address(monkeypatch):
    # Arrange
    _resolves_to(monkeypatch, "8.8.8.8", "169.254.169.254")

    # Act / Assert
    with pytest.raises(NodeHostError, match="non-public"):
        await PublicHostResolver().resolve("gpu-node1.example.net", 80)


@pytest.mark.asyncio
async def test_http_request_to_a_name_goes_to_the_checked_address_with_the_name_as_host(monkeypatch):
    # Arrange: a local server stands in for the node; the name resolves to it, treated as public
    seen_hosts = []

    async def handler(request):
        seen_hosts.append(request.host)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    lookups = []

    def fake_getaddrinfo(host, requested_port, *args, **kwargs):
        lookups.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", requested_port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))

    # Act
    try:
        async with aiohttp.ClientSession(connector=public_host_connector()) as session:
            async with session.get(f"http://gpu-node1.example.net:{port}/") as response:
                body = await response.text()
    finally:
        await runner.cleanup()

    # Assert
    assert body == "ok"
    assert seen_hosts == [f"gpu-node1.example.net:{port}"]
    assert lookups == ["gpu-node1.example.net"]


@pytest.mark.asyncio
async def test_http_request_to_a_name_with_a_private_address_is_never_sent(monkeypatch):
    # Arrange
    _resolves_to(monkeypatch, "10.0.0.5")

    # Act / Assert
    async with aiohttp.ClientSession(connector=public_host_connector()) as session:
        with pytest.raises(aiohttp.ClientConnectorError) as refused:
            await session.get("http://gpu-node1.example.net:8080/")
    # a caller that retries failed connects tells this lasting refusal apart from a passing DNS failure
    assert isinstance(refused.value.os_error, node_host.NonPublicAddressError)


async def _local_server(hits: list, redirect_to: str | None = None) -> tuple[web.AppRunner, int]:
    """A loopback HTTP server that counts its requests and, given ``redirect_to``, redirects there."""

    async def handler(request):
        hits.append(request.path)
        if redirect_to:
            raise web.HTTPFound(redirect_to)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
async def test_http_request_to_a_non_public_ip_literal_is_never_sent():
    """aiohttp dials an IP literal without asking the resolver; the connector itself refuses it."""
    hits: list = []
    runner, port = await _local_server(hits)
    try:
        async with aiohttp.ClientSession(connector=public_host_connector()) as session:
            with pytest.raises(aiohttp.ClientConnectorError) as refused:
                await session.get(f"http://127.0.0.1:{port}/version", allow_redirects=False)
    finally:
        await runner.cleanup()
    assert isinstance(refused.value.os_error, NodeHostError)
    assert hits == []


def _public_only_at(monkeypatch, node_port: int) -> None:
    """127.0.0.1 at ``node_port`` stands in for a public node; every other address keeps the real rule."""
    real = node_host._check_literal
    monkeypatch.setattr(
        node_host, "_check_literal", lambda host, port: None if port == node_port else real(host, port)
    )


@pytest.mark.asyncio
async def test_a_node_that_redirects_to_a_non_public_ip_literal_is_not_followed(monkeypatch):
    target_hits: list = []
    target, target_port = await _local_server(target_hits)
    node_hits: list = []
    node, node_port = await _local_server(node_hits, redirect_to=f"http://127.0.0.1:{target_port}/")
    _public_only_at(monkeypatch, node_port)
    try:
        async with aiohttp.ClientSession(connector=public_host_connector()) as session:
            with pytest.raises(aiohttp.ClientConnectorError) as refused:
                await session.get(f"http://127.0.0.1:{node_port}/")  # redirects followed, as by default
    finally:
        await node.cleanup()
        await target.cleanup()
    assert isinstance(refused.value.os_error, NodeHostError)
    assert node_hits == ["/"]
    assert target_hits == []


@pytest.mark.asyncio
async def test_a_node_session_never_follows_a_redirect_even_to_a_public_address(monkeypatch):
    target_hits: list = []
    target, target_port = await _local_server(target_hits)
    node_hits: list = []
    node, node_port = await _local_server(node_hits, redirect_to=f"http://127.0.0.1:{target_port}/")
    monkeypatch.setattr(node_host, "_check_literal", lambda host, port: None)  # both stand in for public addresses
    try:
        async with node_host.node_session() as session:
            with pytest.raises(aiohttp.ClientConnectionError, match="redirect"):
                await session.get(f"http://127.0.0.1:{node_port}/")
    finally:
        await node.cleanup()
        await target.cleanup()
    assert node_hits == ["/"]
    assert target_hits == []


@pytest.mark.asyncio
async def test_the_port_probe_does_not_follow_a_redirect(monkeypatch):
    from neurons.validators.src.services.executor_connectivity import port_tester
    from neurons.validators.src.services.executor_connectivity.models import PortPair

    target_hits: list = []
    target, target_port = await _local_server(target_hits)
    node_hits: list = []
    node, node_port = await _local_server(node_hits, redirect_to=f"http://127.0.0.1:{target_port}/")
    _allow_loopback_probes(monkeypatch)  # both stand in for public addresses
    try:
        ok = await port_tester.ProbeEngine().probe("127.0.0.1", PortPair(internal=1, external=node_port), "token")
    finally:
        await node.cleanup()
        await target.cleanup()
    assert not ok
    assert node_hits == ["/"]
    assert target_hits == []


async def _streaming_server(
    chunks: list[bytes], headers: dict[str, str] | None = None
) -> tuple[web.AppRunner, int, list[int]]:
    """A loopback node that writes ``chunks`` one by one; the list it returns counts the bytes it got out."""
    written: list[int] = []

    async def handler(request):
        resp = web.StreamResponse(headers=headers)
        await resp.prepare(request)
        try:
            for chunk in chunks:
                await resp.write(chunk)
                written.append(len(chunk))
        except ConnectionError:
            pass  # the probe stopped reading and closed the connection
        return resp

    app = web.Application()
    app.router.add_get("/", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1], written


def _allow_loopback_probes(monkeypatch) -> None:
    """The probe dials a loopback node here. port_tester imports `services.node_host`, a module object of its own next
    to this file's `neurons.validators.src.services.node_host`, so its address rule is lifted there."""
    from services import node_host as probe_node_host

    monkeypatch.setattr(probe_node_host, "_check_literal", lambda host, port: None)


async def _probe(port: int, monkeypatch) -> tuple[bool, list[int]]:
    from neurons.validators.src.services.executor_connectivity import port_tester
    from neurons.validators.src.services.executor_connectivity.models import PortPair

    _allow_loopback_probes(monkeypatch)
    # the body bytes the probe takes in: it reads the head with readuntil and the body with read
    real_read = asyncio.StreamReader.read
    read: list[int] = []

    async def counted(self, n=-1):
        data = await real_read(self, n)
        read.append(len(data))
        return data

    monkeypatch.setattr(asyncio.StreamReader, "read", counted)
    ok = await port_tester.ProbeEngine().probe("127.0.0.1", PortPair(internal=7, external=port), "token")
    return ok, read


@pytest.mark.asyncio
async def test_the_port_probe_fails_a_large_answer_having_read_only_the_cap(monkeypatch):
    from neurons.validators.src.services.executor_connectivity.port_tester import PROBE_BODY_LIMIT

    runner, port, written = await _streaming_server([b"token:7" + b" " * 65536] * 64)
    try:
        ok, read = await _probe(port, monkeypatch)
    finally:
        await runner.cleanup()
    assert not ok
    assert sum(read) == PROBE_BODY_LIMIT + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("pad, passes", [(256 - len("token:7"), True), (257 - len("token:7"), False)])
async def test_the_port_probe_reads_an_answer_of_up_to_the_cap_across_chunks(monkeypatch, pad, passes):
    runner, port, _ = await _streaming_server([b"tok", b"en:7", b" " * pad])
    try:
        ok, _ = await _probe(port, monkeypatch)
    finally:
        await runner.cleanup()
    assert ok is passes


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
@pytest.mark.parametrize("expanded", [b"token:7", b"token:7" + b" " * 10_000_000], ids=["the-answer", "a-bomb"])
async def test_the_port_probe_never_decompresses_an_answer(monkeypatch, encoding, expanded):
    """A compressed answer stays compressed: the cap counts the bytes on the wire, so a small body cannot expand into
    a large one inside the validator, and a compressed copy of the right answer does not pass."""
    import zlib

    packer = zlib.compressobj(wbits=31 if encoding == "gzip" else 15)
    body = packer.compress(expanded) + packer.flush()
    runner, port, _ = await _streaming_server([body], headers={"Content-Encoding": encoding})
    try:
        ok, read = await _probe(port, monkeypatch)
    finally:
        await runner.cleanup()
    assert not ok
    assert sum(read) == min(len(body), 256 + 1)


@pytest.mark.asyncio
async def test_the_port_probe_asks_for_an_uncompressed_answer(monkeypatch):
    """A proxy in front of a working port compresses whenever the request allows it; the probe never allows it, so the
    right answer arrives as sent and passes."""
    import zlib

    async def answer(request):
        if "gzip" in request.headers.get("Accept-Encoding", ""):
            packer = zlib.compressobj(wbits=31)
            return web.Response(body=packer.compress(b"token:7") + packer.flush(), headers={"Content-Encoding": "gzip"})
        return web.Response(body=b"token:7")

    app = web.Application()
    app.router.add_get("/", answer)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        ok, _ = await _probe(site._server.sockets[0].getsockname()[1], monkeypatch)
    finally:
        await runner.cleanup()
    assert ok


def _logged(caplog, level):
    return [(r.getMessage(), r.msg.extra) for r in caplog.records if r.levelno == level]


@pytest.mark.asyncio
async def test_pinned_dial_logs_the_address_dialed_for_the_name(monkeypatch, listener, caplog):
    # Arrange: the name resolves to the local listener, treated as public for this test
    port = listener.getsockname()[1]
    _resolves_to(monkeypatch, "127.0.0.1", port=port)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))

    # Act
    with caplog.at_level(logging.INFO, logger=node_host.logger.name):
        extra = await public_host_sock("gpu-node1.example.net", port, connect_timeout=5)
    extra["sock"].close()

    # Assert
    [(message, fields)] = _logged(caplog, logging.INFO)
    assert message == f"Dialed hostname node gpu-node1.example.net:{port} at 127.0.0.1"
    assert (fields["host"], fields["port"], fields["address"]) == ("gpu-node1.example.net", port, "127.0.0.1")


@pytest.mark.asyncio
async def test_blocking_dial_logs_the_address_dialed_for_the_name(monkeypatch, listener, caplog):
    # Arrange: the name resolves to the local listener, treated as public for this test
    port = listener.getsockname()[1]
    _resolves_to(monkeypatch, "127.0.0.1", port=port)
    monkeypatch.setattr("ipaddress.IPv4Address.is_global", property(lambda self: True))
    infos = await node_host.resolve_public_host("gpu-node1.example.net", port)

    # Act
    with caplog.at_level(logging.INFO, logger=node_host.logger.name):
        dial_validated(infos, 5).close()

    # Assert
    [(message, fields)] = _logged(caplog, logging.INFO)
    assert message == f"Dialed hostname node gpu-node1.example.net:{port} at 127.0.0.1"
    assert (fields["host"], fields["port"], fields["address"]) == ("gpu-node1.example.net", port, "127.0.0.1")


@pytest.mark.asyncio
async def test_resolver_logs_the_checked_addresses_for_the_name(monkeypatch, caplog):
    # Arrange
    _resolves_to(monkeypatch, "8.8.8.8", "1.1.1.1")

    # Act
    with caplog.at_level(logging.INFO, logger=node_host.logger.name):
        await PublicHostResolver().resolve("gpu-node1.example.net", 8080, family=socket.AF_UNSPEC)

    # Assert
    [(message, fields)] = _logged(caplog, logging.INFO)
    assert message == "Resolved hostname node gpu-node1.example.net:8080 to 1.1.1.1, 8.8.8.8"
    assert (fields["host"], fields["port"], fields["addresses"]) == (
        "gpu-node1.example.net",
        8080,
        ["1.1.1.1", "8.8.8.8"],
    )


@pytest.mark.asyncio
async def test_refused_name_logs_a_warning_with_the_offending_address(monkeypatch, caplog):
    # Arrange
    _resolves_to(monkeypatch, "8.8.8.8", "10.0.0.5")

    # Act
    with caplog.at_level(logging.INFO, logger=node_host.logger.name), pytest.raises(NodeHostError):
        await public_host_sock("gpu-node1.example.net", 22)

    # Assert
    [(message, fields)] = _logged(caplog, logging.WARNING)
    assert message == "Refused hostname node gpu-node1.example.net:22: resolves to a non-public address: 10.0.0.5"
    assert (fields["host"], fields["addresses"]) == ("gpu-node1.example.net", ["10.0.0.5"])
    assert _logged(caplog, logging.INFO) == []


@pytest.mark.asyncio
async def test_unresolvable_name_logs_a_warning_with_the_error(monkeypatch, caplog):
    # Arrange
    def fail(host, port, *args, **kwargs):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("socket.getaddrinfo", fail)

    # Act
    with caplog.at_level(logging.WARNING, logger=node_host.logger.name), pytest.raises(NodeHostError):
        await public_host_sock("gone.example.net", 22)

    # Assert
    [(message, fields)] = _logged(caplog, logging.WARNING)
    assert message == "Refused hostname node gone.example.net:22: does not resolve: [Errno -2] Name or service not known"
    assert fields["host"] == "gone.example.net"


@pytest.mark.asyncio
async def test_ip_literal_logs_nothing(caplog):
    # Arrange
    resolver = PublicHostResolver()

    # Act
    with caplog.at_level(logging.INFO, logger=node_host.logger.name):
        await public_host_sock("8.8.8.8")
        await resolver.resolve("8.8.8.8", 8080)

    # Assert
    assert caplog.records == []


@pytest.fixture
def stalled_dns(monkeypatch):
    """socket.getaddrinfo that never answers until the test ends; records the thread each lookup ran in."""
    release, threads = threading.Event(), []

    def stalled(*args, **kwargs):
        threads.append(threading.current_thread().name)
        release.wait(5)
        raise socket.gaierror(-3, "Temporary failure in name resolution")

    monkeypatch.setattr("socket.getaddrinfo", stalled)
    yield threads
    release.set()


@pytest.mark.asyncio
async def test_a_stalled_lookup_is_bounded_by_the_connect_timeout(stalled_dns):
    with pytest.raises(TimeoutError):
        await public_host_sock("gpu-node1.example.net", 22, connect_timeout=0.05)


@pytest.mark.asyncio
async def test_a_stalled_lookup_without_a_connect_timeout_is_refused_at_the_dns_deadline(stalled_dns, monkeypatch):
    # most callers (miner_service, docker_service, interactive_shell) pass no connect_timeout: before, they waited as long as the miner's DNS did
    monkeypatch.setattr(node_host, "NODE_DNS_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(NodeHostError, match="did not resolve within 0.05 s"):
        await public_host_sock("gpu-node1.example.net", 22)


@pytest.mark.asyncio
async def test_a_stalled_resolver_lookup_is_refused_at_the_dns_deadline(stalled_dns, monkeypatch):
    # the aiohttp resolver (port checks, local verify) had no deadline at all
    monkeypatch.setattr(node_host, "NODE_DNS_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(NodeHostError, match="did not resolve"):
        await PublicHostResolver().resolve("gpu-node1.example.net", 8080)


@pytest.mark.asyncio
async def test_stalled_node_lookups_never_occupy_the_default_executor(stalled_dns, monkeypatch):
    # a miner zone that never answers must not fill the pool the validator's own DNS (Redis, WebSocket) resolves in
    monkeypatch.setattr(node_host, "NODE_DNS_TIMEOUT_SECONDS", 0.05)
    loop = asyncio.get_running_loop()
    default_pool_used = []
    real_run_in_executor = loop.run_in_executor

    def watch(executor, *args):
        if executor is None:
            default_pool_used.append(args)
        return real_run_in_executor(executor, *args)

    monkeypatch.setattr(loop, "run_in_executor", watch)

    for _ in range(3):
        with pytest.raises(NodeHostError):
            await public_host_sock("gpu-node1.example.net", 22)
    with pytest.raises(NodeHostError):
        await PublicHostResolver().resolve("gpu-node1.example.net", 8080)

    assert default_pool_used == []
    assert stalled_dns and all(name.startswith("node-dns") for name in stalled_dns)


def _stall_names_containing(monkeypatch, marker):
    """socket.getaddrinfo that holds every name containing ``marker`` until released; others resolve to 1.1.1.1."""
    release = threading.Event()

    def lookup(host, port, *args, **kwargs):
        if marker in host:
            release.wait(5)
            raise socket.gaierror(-3, "Temporary failure in name resolution")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", port))]

    monkeypatch.setattr("socket.getaddrinfo", lookup)
    return release


async def _resolve_as(miner, host):
    with node_owner(miner):
        return await PublicHostResolver().resolve(host, 8080)


@pytest.mark.asyncio
async def test_a_miner_whose_dns_stalls_cannot_stop_another_miners_name_resolving(monkeypatch):
    # review of #1609: hostile hostname executors behind a deliberately slow zone filled the shared pool, and
    # every other miner's hostname node then hit the deadline and was hidden. Spreading the names over many
    # domains must not help: the quota belongs to the authenticated miner, not to anything in the name.
    monkeypatch.setattr(node_host, "NODE_DNS_TIMEOUT_SECONDS", 0.3)
    release = _stall_names_containing(monkeypatch, "evil")
    try:
        hostile = [
            asyncio.create_task(_resolve_as("hostile-hotkey", f"gpu.evil{i}.example"))
            for i in range(node_host.NODE_DNS_MAX_WORKERS + 8)
        ]
        await asyncio.sleep(0.05)

        [honest] = await _resolve_as("honest-hotkey", "gpu-node1.good.example")

        assert honest["host"] == "1.1.1.1"
        results = await asyncio.gather(*hostile, return_exceptions=True)
        assert all(isinstance(r, NodeHostError) for r in results)
        assert node_host._dns_busy.get("miner:hostile-hotkey", 0) <= node_host.NODE_DNS_PER_MINER
    finally:
        release.set()


@pytest.mark.asyncio
async def test_names_under_a_shared_public_suffix_do_not_share_a_quota(monkeypatch):
    # review of #1609: a key of the last two labels put every *.co.uk (and *.duckdns.org) name in one bucket,
    # so two stalled evil.co.uk lookups blocked gpu.good.co.uk
    monkeypatch.setattr(node_host, "NODE_DNS_TIMEOUT_SECONDS", 0.3)
    release = _stall_names_containing(monkeypatch, "evil")
    try:
        hostile = [asyncio.create_task(_resolve_as("hostile-hotkey", f"gpu{i}.evil.co.uk")) for i in range(8)]
        anonymous = [asyncio.create_task(_resolve_as(None, f"gpu{i}.evil.co.uk")) for i in range(8)]
        await asyncio.sleep(0.05)

        [honest] = await _resolve_as("honest-hotkey", "gpu.good.co.uk")
        [no_miner] = await _resolve_as(None, "gpu2.good.co.uk")

        assert honest["host"] == no_miner["host"] == "1.1.1.1"
        await asyncio.gather(*hostile, *anonymous, return_exceptions=True)
    finally:
        release.set()


def test_the_quota_key_is_the_miner_and_otherwise_the_whole_name():
    assert node_host.dns_quota_key("gpu.Evil.co.uk.") == "name:gpu.evil.co.uk"
    with node_owner("5Hotkey"):
        assert node_host.dns_quota_key("gpu.evil.co.uk") == "miner:5Hotkey"
    assert node_host.dns_quota_key("gpu.evil.co.uk") == "name:gpu.evil.co.uk"


@pytest.mark.asyncio
async def test_per_miner_handlers_attribute_their_tasks_lookups_to_the_payload_miner():
    class Payload:
        miner_hotkey = "5Hotkey"

    class Service:
        @for_payload_miner
        async def handle(self, payload, host):
            # the validation cycle runs each node in its own task: those lookups count against the miner too
            return await asyncio.create_task(asyncio.sleep(0, node_host.dns_quota_key(host)))

    assert await Service().handle(Payload(), "gpu.example") == "miner:5Hotkey"
    assert node_host.dns_quota_key("gpu.example") == "name:gpu.example"


@pytest.mark.asyncio
async def test_a_port_check_of_one_host_resolves_it_once_and_dials_each_port(monkeypatch):
    # review of #1609: the port check dials up to 300 ports of a node at once, each a lookup through 4 slots
    calls = []

    def lookup(host, port, *args, **kwargs):
        calls.append(host)
        time.sleep(0.05)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", port))]

    monkeypatch.setattr("socket.getaddrinfo", lookup)
    ports = range(20000, 20300)

    results = await asyncio.gather(*(_resolve_port("miner-hotkey", "gpu.node.example", p) for p in ports))

    assert calls == ["gpu.node.example"]
    assert [result["port"] for [result] in results] == list(ports)


async def _resolve_port(miner, host, port):
    with node_owner(miner):
        return await PublicHostResolver().resolve(host, port)


@pytest.mark.asyncio
async def test_a_lookup_waiting_for_its_miners_slot_sleeps_until_one_is_given_back(monkeypatch):
    # review of #1609: waiters polled the loop every 20 ms for as long as the miner's lookups stalled
    release = _stall_names_containing(monkeypatch, "evil")
    polls = []
    real_sleep = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__", "").endswith("node_host"):
            polls.append(delay)
        return await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    try:
        stalled = [
            asyncio.create_task(_resolve_as("miner-hotkey", f"gpu{i}.evil.example"))
            for i in range(node_host.NODE_DNS_PER_MINER)
        ]
        await real_sleep(0.05)
        waiting = asyncio.create_task(_resolve_as("miner-hotkey", "gpu.good.example"))
        await real_sleep(0.2)
        assert not waiting.done() and polls == []

        release.set()
        [resolved] = await asyncio.wait_for(waiting, 1)

        assert resolved["host"] == "1.1.1.1"
        await asyncio.gather(*stalled, return_exceptions=True)
    finally:
        release.set()


class _OpenServer(asyncssh.SSHServer):
    def begin_auth(self, username):
        return False


@asynccontextmanager
async def _command_connection(monkeypatch, handle):
    server = await asyncssh.listen(
        "127.0.0.1",
        0,
        server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
        server_factory=_OpenServer,
        process_factory=handle,
        encoding=None,
    )
    port = server.sockets[0].getsockname()[1]
    _public_only_at(monkeypatch, port)
    try:
        async with (
            asyncio.timeout(20),
            node_host.node_ssh_connect("127.0.0.1", port, known_hosts=None, username="root") as ssh,
        ):
            yield ssh
    finally:
        server.close()


@pytest.mark.asyncio
async def test_command_output_is_decoded_leniently_and_bounded(monkeypatch):
    from services.docker_service import DockerService

    monkeypatch.setattr(node_host, "MAX_COMMAND_OUTPUT", 5_000_000)

    async def handle(process):
        try:
            if process.command == "flood":
                while True:
                    process.stdout.write(b"x" * 65536)
                    await process.stdout.drain()
            process.stdout.write(b"caf\xe9\n" if process.command == "latin-1" else b"fine\n")
            process.exit(0)
        except (asyncssh.Error, OSError):
            pass  # the client ended the flood

    async with _command_connection(monkeypatch, handle) as ssh:
        latin = await ssh.run("latin-1")
        with pytest.raises(node_host.CommandOutputLimitError):
            await ssh.run("flood")
        streamed = await DockerService(None, None, None).execute_and_stream_logs(
            ssh, "flood", "build", "Building", raise_exception=False
        )
        fine = await ssh.run("fine", check=True)

    assert (latin.exit_status, latin.stdout) == (0, "caf\ufffd\n")
    assert streamed == (False, "Command output over the limit")
    assert fine.stdout == "fine\n"


@pytest.mark.asyncio
async def test_checked_inventory_requires_the_whole_listing(monkeypatch):
    row = b"/pod_a abc true no 1G 0 \n"
    monkeypatch.setattr(node_host, "MAX_COMMAND_OUTPUT", len(row))

    async def handle(process):
        process.stdout.write(row)
        process.stdout.write(b"/pod_b def true no 2G 0 \n")
        process.exit(0)

    async with _command_connection(monkeypatch, handle) as ssh:
        with pytest.raises(node_host.CommandOutputLimitError):
            await ssh.run("inventory", check=True)


@pytest.mark.asyncio
async def test_the_output_limit_counts_both_streams(monkeypatch):
    monkeypatch.setattr(node_host, "MAX_COMMAND_OUTPUT", 5)

    async def handle(process):
        process.stdout.write(b"xxxx")
        process.stderr.write(b"xx")
        process.exit(0)

    async with _command_connection(monkeypatch, handle) as ssh:
        with pytest.raises(node_host.CommandOutputLimitError):
            await ssh.run("both")


@pytest.mark.asyncio
async def test_each_inspector_reply_has_its_own_output_budget(monkeypatch):
    from services import inspector_validation_service as inspector

    monkeypatch.setattr(node_host, "MAX_COMMAND_OUTPUT", 64)
    monkeypatch.setattr(inspector, "MAX_COMMAND_OUTPUT", 64)
    monkeypatch.setattr(inspector, "sha256_from_path", lambda path: "checksum")
    monkeypatch.setattr(inspector.InspectorValidator, "load_library", lambda path: None)
    service = inspector.InspectorValidationService(response_max_bytes=128, stderr_capture_max_bytes=0)

    async def handle(process):
        for _ in range(2):
            await process.stdin.readline()
            process.stderr.write(b"w" * 50)
            process.stdout.write(b'{"ok":true,"result":"' + b"x" * 80 + b'"}\n')
        process.exit(0)

    async with _command_connection(monkeypatch, handle) as ssh:
        async with ssh.create_process("inspector") as process:
            for cmd in ("handshake-reply", "execute"):
                assert await service._send_message(process, {"cmd": cmd}) == "x" * 80


@pytest.mark.asyncio
async def test_streamer_drains_stderr_while_stdout_is_open(monkeypatch):
    from services.docker_service import DockerService

    async def handle(process):
        process.stderr.write(b"warning\n" * 2048)
        process.stdout.write(b"finished\n")
        process.exit(0)

    service = DockerService(None, None, None)
    async with _command_connection(monkeypatch, handle) as ssh:
        async with ssh.create_process("warnings", window=4096) as process:
            status, error = await service._stream_process_output(process, "build")
    assert not status and error == "warning\n" * 2048
    assert any(log["log_text"] == "finished" for log in service.logs_queue)


@pytest.mark.asyncio
async def test_a_failed_jupyter_launch_is_seen_before_a_long_stderr(monkeypatch):
    from services.docker_service import DockerService

    async def handle(process):
        process.stderr.write(b"FATAL first\n" + b"warning\n" * 10_001)
        process.exit(0)

    async with _command_connection(monkeypatch, handle) as ssh:
        status, error = await DockerService(None, None, None).execute_and_stream_logs(
            ssh, "noisy", "build", "Building", raise_exception=False
        )
    assert not status and error == "FATAL first\n" + "warning\n" * 10_001


@pytest.mark.asyncio
async def test_the_output_limit_counts_bytes(monkeypatch):
    monkeypatch.setattr(node_host, "MAX_COMMAND_OUTPUT", 8)

    async def handle(process):
        process.stdout.write("\u20ac".encode() * 3)
        process.exit(0)

    async with _command_connection(monkeypatch, handle) as ssh:
        with pytest.raises(node_host.CommandOutputLimitError):
            await ssh.run("euros")
