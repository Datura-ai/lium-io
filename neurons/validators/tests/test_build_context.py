"""The build context of a custom-dockerfile pod: fetched, checked and unpacked before the build."""

import gzip
import hashlib
import io
import tarfile

import pytest
from services import build_context
from services.build_context import BuildContextError

HOSTS = {"contexts.example.com"}
URL = "https://contexts.example.com/ctx.tar.gz?sig=x"


def _archive(
    entries: dict[str, bytes] | None = None,
    *,
    links: dict[str, str] | None = None,
    hardlinks: dict[str, str] | None = None,
) -> bytes:
    buf = io.BytesIO()
    # mtime=0 keeps the archive bytes, and so pytest's generated ids, identical in every worker
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data in (entries or {"app.py": b"print('hi')\n"}).items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            for name, target in (links or {}).items():
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = target
                tar.addfile(info)
            for name, target in (hardlinks or {}).items():
                info = tarfile.TarInfo(name)
                info.type = tarfile.LNKTYPE
                info.linkname = target
                tar.addfile(info)
    return buf.getvalue()


class _FakeContent:
    def __init__(self, data: bytes):
        self._data = data

    async def iter_chunked(self, size: int):
        for i in range(0, len(self._data), size):
            yield self._data[i : i + size]


class _FakeResponse:
    def __init__(self, data: bytes, status: int = 200, content_length: int | None = None):
        self.status = status
        self.content_length = content_length
        self.content = _FakeContent(data)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, response: _FakeResponse, calls: list):
        self._response = response
        self._calls = calls

    def get(self, url, **kwargs):
        self._calls.append((url, kwargs))
        return self._response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _serve(monkeypatch, data: bytes, **response_kwargs) -> list:
    calls: list = []
    monkeypatch.setattr(
        build_context.aiohttp,
        "ClientSession",
        lambda **kwargs: _FakeSession(_FakeResponse(data, **response_kwargs), calls),
    )
    return calls


async def _fetch(url: str = URL, sha256: str | None = None, data: bytes = b"", **limits) -> bytes:
    return await build_context.fetch(
        url,
        sha256 if sha256 is not None else hashlib.sha256(data).hexdigest(),
        hosts=HOSTS,
        max_bytes=limits.get("max_bytes", 1 << 20),
        max_unpacked_bytes=limits.get("max_unpacked_bytes", 1 << 20),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://contexts.example.com/ctx.tar.gz",
        "https://other.example.com/ctx.tar.gz",
        "https://contexts.example.com.evil.test/ctx.tar.gz",
        "https://user@contexts.example.com/ctx.tar.gz",
        "https://contexts.example.com:8443/ctx.tar.gz",
        "https://contexts.example.com:bad/ctx.tar.gz",
        "file:///etc/passwd",
    ],
)
async def test_fetch_refuses_a_url_off_the_allowed_hosts_without_a_request(monkeypatch, url):
    # Arrange
    calls = _serve(monkeypatch, _archive())

    # Act / Assert
    with pytest.raises(BuildContextError, match="allowed host"):
        await _fetch(url=url, data=_archive())
    assert calls == []
