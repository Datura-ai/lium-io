import asyncio

import pytest

from services import default_docker_image_digest_service as module

OCI_INDEX = "application/vnd.oci.image.index.v1+json"


class _Response:
    def __init__(self, payload=None, headers=None):
        self._payload = payload or {}
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    async def json(self):
        return self._payload


class _Session:
    def __init__(self):
        self.accepts: list[str] = []
        self.urls: list[str] = []
        self.token_asks: list[tuple[str, str, str | None]] = []
        self.refuse_logins = False

    def get(self, url, params=None, auth=None):
        self.token_asks.append((url, params["service"], auth and auth.login))
        return _Response(payload={} if auth and self.refuse_logins else {"token": "t"})

    def head(self, url, headers=None):
        self.urls.append(url)
        self.accepts.append(headers["Accept"])
        return _Response(headers={"Docker-Content-Digest": "sha256:" + "a" * 64})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_template_digests_keep_the_docker_types_only():
    # DAH-5053 review: the executor's cache side resolves templates with the Docker types, so the
    # validator's template digest must not switch to an OCI index the other side never sees.
    session = _Session()
    assert await module.fetch_registry_digest(session, "daturaai/pytorch:latest")
    assert OCI_INDEX not in session.accepts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ref", "repository"),
    [("daturaai/compute-subnet-executor:latest", "daturaai/compute-subnet-executor"), ("nginx:latest", "library/nginx")],
)
async def test_the_executor_image_digest_accepts_an_oci_index(monkeypatch, ref, repository):
    session = _Session()
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    monkeypatch.setattr(module.settings, "EXECUTOR_IMAGE_REF", ref)
    assert await module.fetch_executor_image_digest() == "sha256:" + "a" * 64
    assert session.urls == [f"https://registry-1.docker.io/v2/{repository}/manifests/latest"]
    assert session.accepts[0].startswith(OCI_INDEX)
    assert "application/vnd.docker.distribution.manifest.v2+json" in session.accepts[0]


_DIGEST = "sha256:" + "b" * 64


@pytest.fixture
def session(monkeypatch):
    session = _Session()
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("image", "service", "manifest_url"),
    [
        ("nginx:1.27", "registry.docker.io", "https://registry-1.docker.io/v2/library/nginx/manifests/1.27"),
        ("docker.io/a/b:v1", "registry.docker.io", "https://registry-1.docker.io/v2/a/b/manifests/v1"),
        (f"a/b@{_DIGEST}", "registry.docker.io", f"https://registry-1.docker.io/v2/a/b/manifests/{_DIGEST}"),
        ("public.ecr.aws/a/b:v1", "public.ecr.aws", "https://public.ecr.aws/v2/a/b/manifests/v1"),
        (f"ghcr.io/a/b/c:v1@{_DIGEST}", "ghcr.io", f"https://ghcr.io/v2/a/b/c/manifests/{_DIGEST}"),
    ],
)
async def test_a_rented_image_is_looked_up_at_its_own_registry(session, image, service, manifest_url):
    assert await module.fetch_image_digest(image, module.OCI_OR_DOCKER_MANIFEST_ACCEPT) == "sha256:" + "a" * 64
    assert session.urls == [manifest_url]
    assert [(asked, login) for _, asked, login in session.token_asks] == [(service, None)]
    assert OCI_INDEX in session.accepts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image",
    [
        "quay.io/a/b:v1", "localhost/a:v1", "localhost:5000/a:v1", "ghcr.io.evil.test/a/b:v1",
        "ghcr.io/../a:v1", "ghcr.io/a/b:v1?x=1", "ghcr.io/a/b#c:v1", "ghcr.io/a/b@sha256:short", "a/b", "",
    ],
)
async def test_any_other_image_name_never_reaches_a_url(session, image):
    assert await module.fetch_image_digest(image) is None
    assert session.token_asks == [] and session.urls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("refused", "logins"), [(False, ["renter"]), (True, ["renter", None])])
async def test_the_rents_login_is_asked_first_then_anonymously(session, refused, logins):
    session.refuse_logins = refused
    assert await module.fetch_image_digest("ghcr.io/a/b:v1", credentials=("renter", "pw"))
    assert [login for *_, login in session.token_asks] == logins


@pytest.mark.asyncio
async def test_a_login_the_registry_never_answers_leaves_the_anonymous_ask_its_own_time(session, monkeypatch):
    asked = []

    async def registry(_session, _reference, _accept, _host, login):
        asked.append(login)
        if login:
            await asyncio.sleep(60)
        return "sha256:public"

    monkeypatch.setattr(module, "fetch_registry_digest", registry)
    monkeypatch.setattr(module, "_RENT_PATH_DIGEST_TIMEOUT_SECONDS", 0.05)
    assert await module.fetch_image_digest("ghcr.io/a/b:v1", credentials=("renter", "pw")) == "sha256:public"
    assert asked == [("renter", "pw"), None]
