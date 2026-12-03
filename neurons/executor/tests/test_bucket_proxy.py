import socket
import threading

from storage.bucket_proxy import BucketProxy, bucket_hosts, proxy_environment
from storage.models import RepositorySpec

BUCKET = "celium-backup-volume-sys-prod.s3.dualstack.us-east-1.amazonaws.com"


def _echo_server() -> int:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)

    def serve() -> None:
        while True:
            connection, _ = server.accept()
            with connection:
                connection.sendall(connection.recv(1024).upper())

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1]


def _connect_through(proxy: BucketProxy, target: str) -> tuple[bytes, socket.socket]:
    client = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
    client.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    return client.recv(1024), client


def test_tunnels_the_bucket_host_to_the_resolved_address_not_the_host_dns():
    asked: list[str] = []
    proxy = BucketProxy(
        {BUCKET},
        None,
        resolve=lambda host: asked.append(host) or ["127.0.0.1"],
        upstream_port=_echo_server(),
    )
    proxy.listen()
    try:
        for _ in range(2):
            reply, client = _connect_through(proxy, f"{BUCKET}:443")
            assert reply.startswith(b"HTTP/1.1 200")
            client.sendall(b"hello")
            assert client.recv(1024) == b"HELLO"
            client.close()
        assert asked == [BUCKET]  # resolved once, reused for the second connection
    finally:
        proxy.close()


def test_refuses_any_other_host_or_port():
    proxy = BucketProxy({BUCKET}, None, resolve=lambda host: ["127.0.0.1"])
    proxy.listen()
    try:
        for target in ("example.com:443", f"{BUCKET}:80", "192.0.2.1:443", f"evil.{BUCKET}:443"):
            reply, client = _connect_through(proxy, target)
            client.close()
            assert reply.startswith(b"HTTP/1.1 403"), target
        # plain HTTP through the proxy (a general egress proxy) is refused too
        client = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        client.sendall(f"GET http://{BUCKET}/ HTTP/1.1\r\nHost: {BUCKET}\r\n\r\n".encode())
        assert client.recv(1024).startswith(b"HTTP/1.1 403")
        client.close()
    finally:
        proxy.close()


def test_listens_on_loopback_only():
    proxy = BucketProxy({BUCKET}, None, resolve=lambda host: [])
    proxy.listen()
    try:
        assert [listener.getsockname()[0] for listener in proxy._listeners] == ["127.0.0.1"]
    finally:
        proxy.close()


def test_unreachable_real_address_answers_bad_gateway():
    proxy = BucketProxy({BUCKET}, None, resolve=lambda host: [])
    proxy.listen()
    try:
        reply, client = _connect_through(proxy, f"{BUCKET}:443")
        client.close()
        assert reply.startswith(b"HTTP/1.1 502")
    finally:
        proxy.close()


def test_bucket_hosts_allow_the_host_restic_dials_for_the_validator_payload():
    # the validator sends no endpoint: restic then dials the regional dualstack, virtual-hosted name
    repository = RepositorySpec.from_mapping(
        {"bucket": "celium-backup-volume-sys-prod", "access_key_id": "k", "secret_access_key": "s"}
    )
    endpoints = [
        "s3.amazonaws.com",
        "s3.us-east-1.amazonaws.com",
        "s3.dualstack.us-east-1.amazonaws.com",
    ]
    assert bucket_hosts(repository.endpoint, repository.bucket, repository.region) == {
        *endpoints,
        *(f"celium-backup-volume-sys-prod.{name}" for name in endpoints),
    }
    assert bucket_hosts("https://minio.internal:9000/", "b", "us-east-1") == {
        "minio.internal",
        "b.minio.internal",
    }
    assert proxy_environment("http://127.0.0.1:1")["HTTPS_PROXY"] == "http://127.0.0.1:1"
