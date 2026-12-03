import socket
import threading

from storage.bucket_proxy import BucketProxy, bucket_hosts, proxy_environment

BUCKET = "celium-backup-volume-sys-prod.s3.dualstack.us-east-1.amazonaws.com"


def _echo_server() -> int:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)

    def serve() -> None:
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
        reply, client = _connect_through(proxy, f"{BUCKET}:443")
        assert reply.startswith(b"HTTP/1.1 200")
        client.sendall(b"hello")
        assert client.recv(1024) == b"HELLO"
        assert asked == [BUCKET]
    finally:
        proxy.close()


def test_refuses_any_other_host_or_port():
    proxy = BucketProxy({BUCKET}, None, resolve=lambda host: ["127.0.0.1"])
    proxy.listen()
    try:
        for target in ("example.com:443", f"{BUCKET}:80"):
            reply, client = _connect_through(proxy, target)
            client.close()
            assert reply.startswith(b"HTTP/1.1 403"), target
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


def test_bucket_hosts_cover_path_and_virtual_hosted_forms():
    assert bucket_hosts("https://s3.dualstack.us-east-1.amazonaws.com/", "b") == {
        "s3.dualstack.us-east-1.amazonaws.com",
        "b.s3.dualstack.us-east-1.amazonaws.com",
    }
    assert proxy_environment("http://127.0.0.1:1")["HTTPS_PROXY"] == "http://127.0.0.1:1"
