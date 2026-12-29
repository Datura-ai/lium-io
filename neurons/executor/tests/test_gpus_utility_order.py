"""The validator-launched template loop keeps the previous default until the new one is pulled, and never removes or
pulls a pre-pull image, which the executor's own loop looks after."""

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import gpus_utility as gu

TEMPLATE = {
    "docker_image": "daturaai/pytorch",
    "docker_image_tag": "lium1",
    "docker_image_size": 10 * 1024**3,
    "docker_image_digest": "sha256:aaa",
}


PRE_PULL = {**TEMPLATE, "docker_image_tag": "lium6", "docker_image_digest": "sha256:bbb", "pre_pull": True}


class _Stop(BaseException):
    """Ends the loop at its first sleep (the loop catches Exception)."""


class _Response:
    status = 200

    def __init__(self, url=""):
        self.url = url

    async def json(self):
        return [TEMPLATE, PRE_PULL] if "include_pre_pull=true" in self.url else [TEMPLATE]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session(_Response):
    def get(self, url):
        return _Response(url)


def _sweep(monkeypatch, frees, docker_root=None, pods=""):
    """One sweep with :lium5 and the pre-pulled :lium6 cached and :lium1 the default; returns the docker steps in order.
    ``frees``: what each free-space read answers, in order ("/" first, then ``docker_root`` when given)."""
    steps = []
    free = iter(frees)

    def run(argv, **kwargs):
        if argv[1] == "info":
            return SimpleNamespace(returncode=0 if docker_root else 1, stdout=f"{docker_root}\n", stderr="")
        if argv[1] == "images":
            cached = [t for t in ("lium5", "lium6") if f"rmi daturaai/pytorch:{t}" not in steps]
            return SimpleNamespace(returncode=0, stdout="".join(f"daturaai/pytorch:{t}\n" for t in cached), stderr="")
        if argv[1] == "ps":
            return SimpleNamespace(returncode=0, stdout=pods, stderr="")
        if argv[1] == "image":  # inspect: the new tag is not here yet
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        steps.append(f"{argv[1]} {argv[2]}")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    async def stop(seconds):
        raise _Stop

    @contextmanager
    def lock():
        yield True

    monkeypatch.setattr(gu.subprocess, "run", run)
    monkeypatch.setattr("psutil.disk_usage", lambda p: SimpleNamespace(free=next(free)))
    monkeypatch.setattr("psutil.process_iter", lambda attrs: [])
    monkeypatch.setattr(gu.pynvml, "nvmlInit", lambda: (_ for _ in ()).throw(RuntimeError("no gpu")))
    monkeypatch.setattr(gu, "trusted_session", lambda: _Session())
    monkeypatch.setattr(gu, "cache_pull_lock", lock)
    monkeypatch.setattr(gu.asyncio, "sleep", stop)
    try:
        asyncio.run(gu.manage_docker_images("http://backend"))
    except _Stop:
        pass
    return steps


def test_the_previous_default_goes_after_the_pull_when_both_fit(monkeypatch):
    assert _sweep(monkeypatch, [500 * 1024**3]) == [
        "pull daturaai/pytorch@sha256:aaa",
        "tag daturaai/pytorch@sha256:aaa",
        "rmi daturaai/pytorch:lium5",
    ]


def test_the_previous_default_goes_first_only_when_the_new_one_cannot_fit_beside_it(monkeypatch):
    assert _sweep(monkeypatch, [5 * 1024**3, 500 * 1024**3]) == [
        "rmi daturaai/pytorch:lium5",
        "pull daturaai/pytorch@sha256:aaa",
        "tag daturaai/pytorch@sha256:aaa",
    ]


def test_a_full_docker_disk_beside_a_roomy_root_sends_the_previous_default_first(monkeypatch, tmp_path):
    # "/" has room both times; Docker's own disk has none until the previous default goes
    assert _sweep(monkeypatch, [500 * 1024**3, 5 * 1024**3, 500 * 1024**3, 500 * 1024**3], str(tmp_path)) == [
        "rmi daturaai/pytorch:lium5",
        "pull daturaai/pytorch@sha256:aaa",
        "tag daturaai/pytorch@sha256:aaa",
    ]


def test_a_short_docker_disk_alone_never_skips_the_pull(monkeypatch, tmp_path):
    # "/" has room, as the gate has always read; a busy node keeps the previous default until the pull is done
    steps = _sweep(monkeypatch, [500 * 1024**3, 5 * 1024**3, 500 * 1024**3, 5 * 1024**3], str(tmp_path), pods="pod_x\n")
    assert steps == ["pull daturaai/pytorch@sha256:aaa", "tag daturaai/pytorch@sha256:aaa", "rmi daturaai/pytorch:lium5"]


def test_a_busy_node_keeps_the_previous_default_and_skips_a_pull_that_cannot_fit(monkeypatch):
    # a rental being created may have just found :lium5 locally
    assert _sweep(monkeypatch, [5 * 1024**3, 5 * 1024**3], pods="pod_x\n") == []


def test_a_cached_default_the_backend_names_no_digest_for_is_not_pulled_again(monkeypatch):
    cached = SimpleNamespace(returncode=0, stdout='["daturaai/pytorch@sha256:old"]', stderr="")
    monkeypatch.setattr(gu.subprocess, "run", lambda argv, **kwargs: cached)
    assert gu._local_tag_is_current("daturaai/pytorch:lium1", None)
    assert not gu._local_tag_is_current("daturaai/pytorch:lium1", "sha256:aaa")

    cached.returncode = 1  # not on the node yet
    assert not gu._local_tag_is_current("daturaai/pytorch:lium1", None)


def test_a_stalled_pull_gives_the_lock_back_and_waits_the_long_interval(monkeypatch):
    held, slept = [], []

    def run(argv, **kwargs):
        if argv[1] == "pull":
            raise gu.subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    @contextmanager
    def lock():
        held.append(True)
        try:
            yield True
        finally:
            held.pop()

    async def stop(seconds):
        slept.append((seconds, bool(held)))
        raise _Stop

    monkeypatch.setattr(gu.subprocess, "run", run)
    monkeypatch.setattr("psutil.disk_usage", lambda p: SimpleNamespace(free=500 * 1024**3))
    monkeypatch.setattr(gu.pynvml, "nvmlInit", lambda: (_ for _ in ()).throw(RuntimeError("no gpu")))
    monkeypatch.setattr(gu, "trusted_session", lambda: _Session())
    monkeypatch.setattr(gu, "cache_pull_lock", lock)
    monkeypatch.setattr(gu.asyncio, "sleep", stop)
    try:
        asyncio.run(gu.manage_docker_images("http://backend", success_interval=7200))
    except _Stop:
        pass
    assert slept == [(7200, False)]
