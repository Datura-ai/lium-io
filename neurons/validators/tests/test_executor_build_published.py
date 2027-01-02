import pytest
from services import default_docker_image_digest_service as service

DIGEST = f"sha256:{'b' * 64}"


class _Response:
    def __init__(self, status: int) -> None:
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def json(self) -> dict:
        return {"token": "t"}


def fake_registry(monkeypatch: pytest.MonkeyPatch, head_status: int | Exception) -> list[str]:
    heads: list[str] = []

    class _Session:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> None:
            return None

        def get(self, *_args, **_kwargs) -> _Response:
            return _Response(200)

        def head(self, url: str, **_kwargs) -> _Response:
            heads.append(url)
            if isinstance(head_status, Exception):
                raise head_status
            return _Response(head_status)

    monkeypatch.setattr(service.aiohttp, "ClientSession", _Session)
    monkeypatch.setattr(service, "_executor_build_cache", {})
    return heads


@pytest.mark.asyncio
@pytest.mark.parametrize(("head_status", "expected"), [(200, True), (404, False), (503, None)])
async def test_registry_answer_decides_whether_the_build_is_ours(monkeypatch, head_status, expected):
    heads = fake_registry(monkeypatch, head_status)

    assert await service.executor_build_published(DIGEST) is expected
    assert heads == [f"https://registry-1.docker.io/v2/daturaai/compute-subnet-executor/manifests/{DIGEST}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ref", "repository"),
    [("daturaai/compute-subnet-executor:latest", "daturaai/compute-subnet-executor"), ("nginx:latest", "library/nginx")],
)
async def test_the_build_is_looked_up_in_the_setting_s_registry_repository(monkeypatch, ref, repository):
    heads = fake_registry(monkeypatch, 200)
    monkeypatch.setattr(service.settings, "EXECUTOR_IMAGE_REF", ref)

    assert await service.executor_build_published(DIGEST) is True
    assert heads == [f"https://registry-1.docker.io/v2/{repository}/manifests/{DIGEST}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("head_status", [401, 429])
async def test_a_refused_registry_answer_is_logged_and_left_open(monkeypatch, caplog, head_status):
    fake_registry(monkeypatch, head_status)

    assert await service.executor_build_published(DIGEST) is None
    assert f"HTTP {head_status}" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [429, OSError("registry down")])
@pytest.mark.parametrize(("before", "expected"), [(404, False), (None, None)])
async def test_a_silent_registry_leaves_the_last_known_answer(monkeypatch, silent, before, expected):
    monkeypatch.setattr(service, "_NOT_PUBLISHED_TTL_SECONDS", 0)  # ask again each time
    known = {}
    if before is not None:
        fake_registry(monkeypatch, before)
        await service.executor_build_published(DIGEST)
        known = service._executor_build_cache
    heads = fake_registry(monkeypatch, silent)
    monkeypatch.setattr(service, "_executor_build_cache", known)

    assert await service.executor_build_published(DIGEST) is expected
    assert len(heads) == 1


@pytest.mark.asyncio
async def test_no_digest_is_not_ours_without_asking(monkeypatch):
    heads = fake_registry(monkeypatch, 200)

    assert await service.executor_build_published(None) is False
    assert heads == []


@pytest.mark.asyncio
async def test_a_published_build_is_asked_once(monkeypatch):
    heads = fake_registry(monkeypatch, 200)

    await service.executor_build_published(DIGEST)
    await service.executor_build_published(DIGEST)

    assert len(heads) == 1
