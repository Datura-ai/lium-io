"""The validator's dial helpers: every outbound connection is opened here, by one of two kinds.

- ``trusted_session``: an address from the validator's own settings (the backend, the portal, a registry).
- the node helpers (``node_session``, ``node_ssh_connect``, ``open_public_connection``, ``public_host_connector``): an
  address a miner or node supplies. It must be public (datura's ``is_public_ip``), a name is resolved once and the
  checked address is the one dialled, and a redirect is never followed.

ruff (TID251, root pyproject.toml) refuses the raw constructors anywhere else, so a new call site picks one.

A node registered by hostname (dynamic DNS) keeps the hostname as its address everywhere (its identity does not
change when the IP behind it does); the check only refuses a name that points anywhere but the public internet.
"""

import asyncio
import contextlib
import contextvars
import functools
import ipaddress
import logging
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import asyncssh
from aiohttp.abc import AbstractResolver, ResolveResult
from datura.public_address import carried_ipv4, is_public_ip as _is_public_ip

from core.utils import _m, get_extra_info

logger = logging.getLogger(__name__)


class NodeHostError(OSError):
    """The node's hostname does not resolve to public addresses only.

    An OSError so the connect site classifies it like any other failed dial: the node is reported
    EXECUTOR_SSH_UNREACHABLE (an availability error) and hidden, not scored as a generic failure.
    """


def is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def host_key_body(openssh: str | None) -> str:
    """`<type> <base64>` of an OpenSSH public key line, without its comment."""
    return " ".join((openssh or "").split()[:2])


def registered_host_keys(executor) -> set[str]:
    """Host keys the portal recorded for a hostname node (one per line); empty for an IP or an unrecorded name."""
    if is_ip_literal(executor.address):
        return set()
    return {host_key_body(line) for line in (executor.expected_ssh_host_key or "").splitlines()} - {""}


def reports_registered_host_key(executor) -> bool:
    """A hostname can be repointed at another machine: every key it reports must be one the portal recorded
    (known_hosts is built from all reported lines, so one unregistered line is enough to trust another machine)."""
    registered = registered_host_keys(executor)
    reported = {host_key_body(line) for line in (executor.ssh_host_key or "").splitlines()} - {""}
    return not registered or (bool(reported) and reported <= registered)


class _CheckedAddresses(list):
    """``resolve_public_host``'s results for a name; keeps the name so the dial can log both."""

    host: str = ""


class NonPublicAddressError(NodeHostError):
    """The address, or one the name resolves to, is not public. Unlike a failed lookup, retrying does not change it."""


def _refused(
    host: str, port: int, reason: str, addresses: list[str] | None = None, error: type[NodeHostError] = NodeHostError
) -> NodeHostError:
    logger.warning(
        _m(
            f"Refused hostname node {host}:{port}: {reason}",
            extra=get_extra_info({"host": host, "port": port, "addresses": addresses or [], "reason": reason}),
        )
    )
    return error(f"{host} {reason}")


def _log_dialed(infos: list, sockaddr: tuple) -> None:
    host = getattr(infos, "host", "")
    if not host:
        return
    address, port = sockaddr[0], sockaddr[1]
    logger.info(
        _m(
            f"Dialed hostname node {host}:{port} at {address}",
            extra=get_extra_info({"host": host, "port": port, "address": address}),
        )
    )


# A hostname node's DNS is the miner's: a zone that never answers holds each lookup until the system
# resolver gives up, and the thread cannot be cancelled. These lookups run in their own pool, never the
# loop's default executor, where the validator's Redis/WebSocket DNS and other blocking calls run, and
# each waits at most NODE_DNS_TIMEOUT_SECONDS.
# Inside the pool, one MINER holds at most NODE_DNS_PER_MINER threads, counted until each thread really
# finishes, so a miner whose DNS stalls delays only its own nodes. The key is the authenticated miner
# hotkey the validator is working for (node_owner() / for_payload_miner, set where per-miner work starts), never a part of
# the hostname: a miner chooses its names, so a name-derived key can be split across domains to fill
# the pool, or shared with other miners' names (co.uk, duckdns.org). Work with no miner set (none in the
# validator today) is keyed by the full name.
NODE_DNS_MAX_WORKERS = 32
NODE_DNS_PER_MINER = 4
NODE_DNS_TIMEOUT_SECONDS = 15.0
NODE_DNS_EXECUTOR = ThreadPoolExecutor(max_workers=NODE_DNS_MAX_WORKERS, thread_name_prefix="node-dns")
_NODE_OWNER: contextvars.ContextVar[str | None] = contextvars.ContextVar("node_owner", default=None)
_dns_slot_lock = threading.Lock()
_dns_busy: dict[str, int] = {}
_dns_waiters: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Future]]] = {}
# one lookup per (loop, quota key, name) at a time: a port check dials up to 300 ports of one host at once
_dns_inflight: dict[tuple, asyncio.Task] = {}


@contextlib.contextmanager
def node_owner(miner_hotkey: str | None):
    """Attribute the node lookups made inside this block (and in tasks created inside it) to a miner."""
    token = _NODE_OWNER.set(miner_hotkey or None)
    try:
        yield
    finally:
        _NODE_OWNER.reset(token)


def current_node_owner() -> str | None:
    """The miner set by node_owner() here, for work handed to another process to restore with node_owner()."""
    return _NODE_OWNER.get()


def for_payload_miner(handler):
    """Decorates an async ``handler(self, payload, ...)`` of per-miner work: the node lookups it makes,
    and those of every task it creates, are attributed to ``payload.miner_hotkey``."""

    @functools.wraps(handler)
    async def wrapper(self, payload, *args, **kwargs):
        with node_owner(getattr(payload, "miner_hotkey", None)):
            return await handler(self, payload, *args, **kwargs)

    return wrapper


def dns_quota_key(host: str) -> str:
    """Whose share of the pool a lookup of ``host`` uses: the miner set by node_owner(), else the name."""
    owner = _NODE_OWNER.get()
    return f"miner:{owner}" if owner else f"name:{host.rstrip('.').lower()}"


async def _take_dns_slot(key: str) -> None:
    """Wait for one of the key's NODE_DNS_PER_MINER slots. A waiter sleeps until a slot is given back (by a pool
    thread, hence call_soon_threadsafe), never polls."""
    loop = asyncio.get_running_loop()
    while True:
        with _dns_slot_lock:
            if _dns_busy.get(key, 0) < NODE_DNS_PER_MINER:
                _dns_busy[key] = _dns_busy.get(key, 0) + 1
                return
            woken = loop.create_future()
            _dns_waiters.setdefault(key, []).append((loop, woken))
        try:
            await woken
        finally:
            with _dns_slot_lock:
                waiters = _dns_waiters.get(key, [])
                if (loop, woken) in waiters:
                    waiters.remove((loop, woken))
                if not waiters:
                    _dns_waiters.pop(key, None)


def _wake(woken: asyncio.Future) -> None:
    if not woken.done():
        woken.set_result(None)


def _give_dns_slot(key: str) -> None:
    with _dns_slot_lock:
        left = _dns_busy.get(key, 0) - 1
        if left > 0:
            _dns_busy[key] = left
        else:
            _dns_busy.pop(key, None)
        waiters = _dns_waiters.pop(key, [])
    for loop, woken in waiters:  # every waiter retries; those that lose wait again
        with contextlib.suppress(RuntimeError):  # its loop is closed
            loop.call_soon_threadsafe(_wake, woken)


class _QuotaSlotExecutor:
    """Runs one lookup in NODE_DNS_EXECUTOR and frees its quota slot when the thread finishes (not when
    the caller stops waiting: an abandoned lookup still occupies its thread)."""

    def __init__(self, key: str):
        self.key = key
        self.submitted = False

    def submit(self, fn, *args, **kwargs):
        future = NODE_DNS_EXECUTOR.submit(fn, *args, **kwargs)
        self.submitted = True
        future.add_done_callback(lambda _: _give_dns_slot(self.key))
        return future


ALLOWED_PRIVATE_NETWORKS = tuple(  # comma-separated CIDRs
    ipaddress.ip_network(n.strip()) for n in os.environ.get("NODE_ADDRESS_ALLOWED_NETWORKS", "").split(",") if n.strip()
)


def is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """datura's public-address rule, plus the private network a dev stack names (DAH-7120; unset in production)."""
    ip = carried_ipv4(ip) or ip  # a mapped or NAT64 form of an allowed IPv4 is allowed too, as on main
    if any(ip in network for network in ALLOWED_PRIVATE_NETWORKS) and ip.is_private and not (
        ip.is_loopback or ip.is_link_local or ip.is_unspecified
    ):
        return True
    return _is_public_ip(ip)


def _check_literal(host: str, port: int) -> None:
    """A node registered by IP address is dialled as given, so the address itself must be public: the miner reports it,
    and 127.0.0.1 or the metadata address would have the validator connect to its own host."""
    address = host.strip("[]").split("%", 1)[0]
    if not is_public_ip(ipaddress.ip_address(address)):
        raise _refused(host, port, "is not a public address", [address], NonPublicAddressError)


async def resolve_public_host(host: str, port: int = 22, executor=None) -> list:
    """The getaddrinfo results to dial for ``host``: [] for an IP literal (dial it as is), else every
    address the name resolves to, all of them global; NodeHostError otherwise.

    ``executor``: the thread pool the blocking lookup runs in. None is the loop's default executor
    (``loop.getaddrinfo``); a caller whose lookups a miner's DNS can stall passes its own pool, so
    they cannot fill the one every other connection of the validator resolves in."""
    if is_ip_literal(host):
        _check_literal(host, port)
        return []
    loop = asyncio.get_running_loop()
    try:
        if executor is None:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        else:
            infos = await loop.run_in_executor(
                executor, functools.partial(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
            )
    except socket.gaierror as exc:
        raise _refused(host, port, f"does not resolve: {exc}") from exc
    addresses = {ipaddress.ip_address(info[4][0]) for info in infos}
    if not addresses:
        raise _refused(host, port, "resolves to no address")
    blocked = sorted(str(a) for a in addresses if not is_public_ip(a))
    if blocked:
        reason = f"resolves to a non-public address: {', '.join(blocked)}"
        raise _refused(host, port, reason, blocked, NonPublicAddressError)
    checked = _CheckedAddresses(infos)
    checked.host = host
    return checked


async def resolve_node_host(host: str, port: int) -> list:
    """``resolve_public_host`` in NODE_DNS_EXECUTOR, refused (NodeHostError) when the miner's DNS has
    not answered within NODE_DNS_TIMEOUT_SECONDS. A caller's own, shorter deadline still applies.
    Concurrent lookups of one name by one miner share a single lookup, whatever port each dials."""
    if is_ip_literal(host):
        _check_literal(host, port)
        return []
    loop = asyncio.get_running_loop()
    key = dns_quota_key(host)
    inflight_key = (loop, key, host.rstrip(".").lower())
    lookup = _dns_inflight.get(inflight_key)
    if lookup is None:
        lookup = loop.create_task(_resolve_in_quota(host, port, key))
        _dns_inflight[inflight_key] = lookup
        lookup.add_done_callback(functools.partial(_lookup_done, inflight_key))
    # shield: a caller that gives up must not cancel the lookup the others wait for (it ends at the deadline)
    infos = await asyncio.shield(lookup)
    return _at_port(infos, port)


def _lookup_done(inflight_key: tuple, lookup: asyncio.Task) -> None:
    if _dns_inflight.get(inflight_key) is lookup:
        del _dns_inflight[inflight_key]
    if not lookup.cancelled():
        lookup.exception()  # retrieved: every caller may have given up already


def _at_port(infos: list, port: int) -> list:
    """The shared lookup's results with this caller's port in each address."""
    checked = _CheckedAddresses(
        (family, sock_type, proto, canon, (sockaddr[0], port, *sockaddr[2:]))
        for family, sock_type, proto, canon, sockaddr in infos
    )
    checked.host = getattr(infos, "host", "")
    return checked


async def _resolve_in_quota(host: str, port: int, key: str) -> list:
    try:
        async with asyncio.timeout(NODE_DNS_TIMEOUT_SECONDS):
            await _take_dns_slot(key)  # returns once this miner has a lookup thread free
            slot = _QuotaSlotExecutor(key)
            try:
                return await resolve_public_host(host, port, executor=slot)
            finally:
                if not slot.submitted:
                    _give_dns_slot(key)
    except TimeoutError as exc:
        raise _refused(host, port, f"did not resolve within {NODE_DNS_TIMEOUT_SECONDS:g} s") from exc


async def public_host_sock(host: str, port: int = 22, connect_timeout: float | None = None) -> dict:
    """Return the extra ``asyncssh.connect`` kwargs that make it dial only a validated address.

    A public IP literal needs nothing ({}); a non-public one is refused (NodeHostError). A name is resolved once and refused
    (NodeHostError) unless every address is global; a TCP socket is then opened to one of those
    addresses and returned as ``{"sock": ...}``. asyncssh runs over that socket instead of
    resolving the name again (which a rebinding DNS server could answer with a private address),
    while still matching known_hosts against ``host``, the name.
    """
    # one budget for the lookup and the dial: a stalled DNS answer must not outlast connect_timeout
    async with asyncio.timeout(connect_timeout):
        infos = await resolve_node_host(host, port)
        if not infos:
            return {}
        return {"sock": await _dial_first(asyncio.get_running_loop(), infos)}


async def open_public_connection(
    host: str, port: int, connect_timeout: float | None = None, **kwargs
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """``asyncio.open_connection`` that dials a hostname only at an address it was validated against.
    ``connect_timeout`` bounds the dial; the name lookup keeps its own deadline (NODE_DNS_TIMEOUT_SECONDS)."""
    infos = await resolve_node_host(host, port)
    async with asyncio.timeout(connect_timeout):
        if infos:
            return await asyncio.open_connection(sock=await _dial_first(asyncio.get_running_loop(), infos), **kwargs)
        return await asyncio.open_connection(host, port, **kwargs)


async def dial_public(host: str, port: int) -> socket.socket:
    """A connected TCP socket to ``host:port`` at a validated address (a name resolved once, a literal checked);
    NodeHostError for a non-public address, the connect's OSError otherwise."""
    loop = asyncio.get_running_loop()
    infos = await resolve_node_host(host, port) or await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return await _dial_first(loop, infos)


def dial_validated(infos: list, timeout: float | None) -> socket.socket:
    """Blocking TCP connect to the first reachable address of ``resolve_public_host``'s results (no lookup)."""
    last_error: OSError | None = None
    for family, sock_type, proto, _, sockaddr in infos:
        sock = socket.socket(family, sock_type, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(sockaddr)
        except OSError as exc:
            sock.close()
            last_error = exc
            continue
        except BaseException:
            sock.close()
            raise
        _log_dialed(infos, sockaddr)
        return sock
    raise last_error


async def _dial_first(loop: asyncio.AbstractEventLoop, infos: list) -> socket.socket:
    last_error: OSError | None = None
    for family, sock_type, proto, _, sockaddr in infos:
        sock = socket.socket(family, sock_type, proto)
        try:
            sock.setblocking(False)
            await loop.sock_connect(sock, sockaddr)
        except OSError as exc:
            sock.close()
            last_error = exc
            continue
        except BaseException:
            sock.close()
            raise
        _log_dialed(infos, sockaddr)
        return sock
    raise last_error


class PublicHostResolver(AbstractResolver):
    """aiohttp resolver for requests to a node: a name resolves through ``resolve_public_host``.

    aiohttp connects to exactly the addresses returned here (no second lookup), so a name that is
    refused or that rebinds to a private address after the check is never dialled; the request's
    Host header and TLS SNI keep the name. IP literals never reach a resolver.
    """

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[ResolveResult]:
        infos = await resolve_node_host(host, port)
        if not infos:  # an IP literal
            infos = [(family or socket.AF_INET, socket.SOCK_STREAM, 0, "", (host.strip("[]"), port))]
        else:
            addresses = sorted({info[4][0] for info in infos if not family or info[0] == family})
            logger.info(
                _m(
                    f"Resolved hostname node {host}:{port} to {', '.join(addresses)}",
                    extra=get_extra_info({"host": host, "port": port, "addresses": addresses}),
                )
            )
        return [
            ResolveResult(
                hostname=host,
                host=sockaddr[0],
                port=sockaddr[1],
                family=info_family,
                proto=proto,
                flags=socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
            )
            for info_family, _, proto, _, sockaddr in infos
            if not family or info_family == family
        ]

    async def close(self) -> None:
        pass


class PublicHostConnector(aiohttp.TCPConnector):
    """aiohttp dials an IP literal as given, without asking the resolver, so the public-address rule for a literal is
    applied here: for the first request and for any address a response redirects to."""

    async def _resolve_host(self, host: str, port: int, traces=None) -> list[ResolveResult]:
        if is_ip_literal(host):
            _check_literal(host, port)
        return await super()._resolve_host(host, port, traces)


def public_host_connector(**kwargs) -> aiohttp.TCPConnector:
    """A TCPConnector for HTTP requests to a node's address (a hostname is pinned, a literal checked, see above)."""
    return PublicHostConnector(resolver=PublicHostResolver(), **kwargs)


def trusted_session(connector_kwargs: dict | None = None, **kwargs) -> aiohttp.ClientSession:
    """An aiohttp session for an address from the validator's own settings. Never for an address a miner or node
    supplies: use ``node_session``."""
    if connector_kwargs is not None:
        kwargs["connector"] = aiohttp.TCPConnector(**connector_kwargs)
    return aiohttp.ClientSession(**kwargs)


async def _refuse_redirect(_session, _context, params: aiohttp.TraceRequestRedirectParams) -> None:
    raise aiohttp.ClientConnectionError(f"{params.url} answered with a redirect, which is not followed")


def node_session(connector_kwargs: dict | None = None, **kwargs) -> aiohttp.ClientSession:
    """An aiohttp session for requests to an address a miner or node supplies: a name is pinned and a literal checked
    (``public_host_connector``), and a redirect ends the request instead of being followed."""
    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(_refuse_redirect)
    return aiohttp.ClientSession(
        connector=public_host_connector(**(connector_kwargs or {})),
        trace_configs=[*kwargs.pop("trace_configs", []), trace],
        **kwargs,
    )


MAX_COMMAND_OUTPUT = 32 * 1024 * 1024  # UTF-8 bytes of one command, stdout and stderr together; ours print far less
COMMAND_OUTPUT_LIMIT = "Command output over the limit"


class CommandOutputLimitError(asyncssh.Error):
    """The command ended before all of its output could be read."""


class _BoundedProcess(asyncssh.SSHClientProcess):
    """A command with a shared stdout and stderr budget."""

    received = 0
    output_limit_exceeded = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.output_limit = MAX_COMMAND_OUTPUT

    def data_received(self, data, datatype) -> None:
        self.received += len(data if isinstance(data, bytes) else data.encode("utf-8", "replace"))
        if self.received <= self.output_limit:
            super().data_received(data, datatype)
        elif not self.output_limit_exceeded:
            self.output_limit_exceeded = True
            logger.warning(_m("Command output over the limit, ended", extra=get_extra_info({"limit": self.output_limit})))
            self.channel.abort()

    async def wait(self, check: bool = False, timeout: float | None = None) -> asyncssh.SSHCompletedProcess:
        result = await super().wait(check, timeout)
        if self.output_limit_exceeded:
            raise CommandOutputLimitError(0, COMMAND_OUTPUT_LIMIT)
        return result


def _bounded(connection):
    if isinstance(connection, asyncssh.SSHClientConnection):  # not a test's stand-in
        create_session = connection.create_session

        # run() and create_process() both open their session here
        def bounded_session(session_factory, *args, **kwargs):
            if session_factory is asyncssh.SSHClientProcess:
                session_factory = _BoundedProcess
            return create_session(session_factory, *args, **kwargs)

        connection.create_session = bounded_session
    return connection


class node_ssh_connect:
    """``asyncssh.connect`` to a node's address, dialled only at an address checked to be public (``public_host_sock``;
    known_hosts is still matched against ``host``). Used like ``asyncssh.connect``: awaited for a connection, or as
    ``async with node_ssh_connect(...) as conn``."""

    def __init__(self, host: str, port: int = 22, **kwargs) -> None:
        self._host, self._port, self._kwargs = host, port, kwargs
        self._connect = None

    async def _open(self):
        pinned = await public_host_sock(self._host, self._port, self._kwargs.get("connect_timeout"))
        # with asyncssh's default ("strict") one byte that is not UTF-8 closes the whole connection
        kwargs = {"errors": "replace", **self._kwargs}
        return asyncssh.connect(host=self._host, port=self._port, **pinned, **kwargs)

    def __await__(self):
        async def connected() -> asyncssh.SSHClientConnection:
            return _bounded(await (await self._open()))

        return connected().__await__()

    async def __aenter__(self) -> asyncssh.SSHClientConnection:
        self._connect = await self._open()
        return _bounded(await self._connect.__aenter__())

    async def __aexit__(self, *exc_info):
        return await self._connect.__aexit__(*exc_info)
