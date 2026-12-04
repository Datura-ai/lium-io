"""A CONNECT proxy that lets restic reach the backup bucket without trusting the host's DNS (DAH-7621).

Some hosts get forged DNS answers for the bucket's name (an on-path filter answering with unrelated
addresses), so restic dialed a wrong address and every backup timed out. restic and awscli honour
HTTPS_PROXY, so the helper points them at this proxy. It allows only the bucket's own host on 443,
resolves that name over DNS-over-HTTPS to pinned resolver addresses (the TLS certificate covers the
IP, so an on-path filter cannot forge the answer) and then splices bytes. restic keeps its own TLS
session to the real name, so certificate checks and SNI are unchanged: a wrong address still fails
TLS, never silently succeeds.
"""

from __future__ import annotations

import ipaddress
import json
import select
import socket
import ssl
import threading
import urllib.request
from collections.abc import Callable

# Resolver IP literals with the IP in their certificate: no name lookup is needed to reach them.
DOH_RESOLVERS = ("https://1.1.1.1/dns-query", "https://8.8.8.8/resolve")
CONNECT_TIMEOUT_SECONDS = 10.0
MAX_REQUEST_HEAD_BYTES = 8192


def doh_addresses(host: str, ca_file: str | None, timeout: float = 5.0) -> list[str]:
    """A and AAAA addresses of `host` from the first pinned DoH resolver that answers; [] if none does."""
    context = ssl.create_default_context(cafile=ca_file)
    for resolver in DOH_RESOLVERS:
        addresses: list[str] = []
        try:
            for record_type in ("A", "AAAA"):
                request = urllib.request.Request(
                    f"{resolver}?name={host}&type={record_type}",
                    headers={"Accept": "application/dns-json"},
                )
                # an empty ProxyHandler: this lookup must not itself go through an HTTPS_PROXY
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
                )
                with opener.open(request, timeout=timeout) as response:
                    answer = json.load(response).get("Answer") or []
                for record in answer:
                    data = str(record.get("data", ""))
                    try:
                        addresses.append(str(ipaddress.ip_address(data)))
                    except ValueError:
                        continue  # a CNAME step; the final A/AAAA records follow it in the same answer
        except (OSError, ValueError):
            continue
        if addresses:
            return addresses
    return []


def system_addresses(host: str) -> list[str]:
    try:
        return [info[4][0] for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    except OSError:
        return []


class BucketProxy:
    """Serves CONNECT for `allowed_hosts`:443 only. `listen_in_network` runs a callable inside another
    network namespace (the rental's), so restic there can reach the listener on its own loopback."""

    def __init__(
        self,
        allowed_hosts: set[str],
        ca_file: str | None,
        resolve: Callable[[str], list[str]] | None = None,
        upstream_port: int = 443,
    ) -> None:
        self._upstream_port = upstream_port
        self._allowed = {host.lower() for host in allowed_hosts}
        self._resolve = resolve or (
            lambda host: doh_addresses(host, ca_file) or system_addresses(host)
        )
        self._addresses: dict[str, list[str]] = {}
        self._listeners: list[socket.socket] = []
        self._closed = threading.Event()
        self.port = 0

    def listen(self, enter_network: Callable[[], None] | None = None) -> int:
        """Open a loopback listener, in the namespace `enter_network` joins (run on a throwaway thread, as
        setns changes only the calling thread). The first call picks the port; later calls reuse it."""
        made: list[socket.socket | BaseException] = []

        def open_listener() -> None:
            try:
                if enter_network:
                    enter_network()
                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", self.port))
                listener.listen(32)
                made.append(listener)
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller's thread
                made.append(error)

        opener = threading.Thread(target=open_listener, name="bucket-proxy-listen", daemon=True)
        opener.start()
        opener.join()
        result = made[0]
        if isinstance(result, BaseException):
            raise result
        self.port = result.getsockname()[1]
        self._listeners.append(result)
        threading.Thread(
            target=self._accept, args=(result,), name="bucket-proxy-accept", daemon=True
        ).start()
        return self.port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._closed.set()
        for listener in self._listeners:
            try:
                listener.close()
            except OSError:
                pass

    def _accept(self, listener: socket.socket) -> None:
        while not self._closed.is_set():
            try:
                client, _ = listener.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(client,), name="bucket-proxy-conn", daemon=True
            ).start()

    def _serve(self, client: socket.socket) -> None:
        upstream = None
        try:
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = client.recv(1024)
                if not chunk or len(head) + len(chunk) > MAX_REQUEST_HEAD_BYTES:
                    return
                head += chunk
            method, _, target = head.split(b"\r\n", 1)[0].decode("latin-1").partition(" ")
            host, _, port = target.split(" ", 1)[0].rpartition(":")
            if method != "CONNECT" or port != "443" or host.lower() not in self._allowed:
                client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                return
            upstream = self._connect(host)
            if upstream is None:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                return
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            _splice(client, upstream, head.split(b"\r\n\r\n", 1)[1])
        except OSError:
            return
        finally:
            client.close()
            if upstream is not None:
                upstream.close()

    def _connect(self, host: str) -> socket.socket | None:
        # resolved once per proxy: where the DoH resolvers are dropped, each lookup waits out their timeout
        addresses = self._addresses.get(host) or self._resolve(host)
        if addresses:
            self._addresses[host] = addresses
        for address in addresses:
            try:
                return socket.create_connection(
                    (address, self._upstream_port), timeout=CONNECT_TIMEOUT_SECONDS
                )
            except OSError:
                continue
        return None


def _splice(client: socket.socket, upstream: socket.socket, early: bytes) -> None:
    if early:
        upstream.sendall(early)
    client.settimeout(None)
    upstream.settimeout(None)
    peers = {client: upstream, upstream: client}
    while True:
        readable, _, _ = select.select(list(peers), [], [])
        for source in readable:
            data = source.recv(65536)
            if not data:
                return
            peers[source].sendall(data)


def bucket_hosts(endpoint: str, bucket: str, region: str) -> set[str]:
    """Hosts restic may dial for this repository, path and virtual-hosted forms. For the default
    `s3.amazonaws.com` endpoint the AWS SDK dials the regional and dualstack names instead."""
    host = endpoint.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    endpoints = {host}
    if host == "s3.amazonaws.com":
        endpoints |= {f"s3.{region}.amazonaws.com", f"s3.dualstack.{region}.amazonaws.com"}
    return endpoints | {f"{bucket}.{name}" for name in endpoints}


def proxy_environment(url: str) -> dict[str, str]:
    # both cases: Go reads HTTPS_PROXY/https_proxy, botocore reads either; NO_PROXY cleared so nothing bypasses it
    return {"HTTPS_PROXY": url, "https_proxy": url, "NO_PROXY": "", "no_proxy": ""}
