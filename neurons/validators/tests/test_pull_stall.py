"""A pull that stops making progress fails within one stall window, not at the 1 h deadline; a slow pull that keeps
moving, downloading or extracting, is left to finish."""

import threading
import time

import pytest
from services.rental_docker_sdk import RentalDockerOperationError, RentalDockerSdkClient

MB = 1024 * 1024


class SteppedPullApiClient:
    """Streams `steps` of pull events `gap` seconds apart, then hangs (if `hang`) until the client is closed."""

    def __init__(self, steps, *, gap=0.0, hang=False):
        self.steps = steps
        self.gap = gap
        self.hang = hang
        self.closed = threading.Event()

    def _url(self, path):
        return f"http://docker.test{path}"

    def _post(self, *args, **kwargs):
        return object()

    def _raise_for_status(self, response):
        pass

    def _stream_helper(self, response, *, decode=False):
        for events in self.steps:
            yield from events
            if self.closed.wait(self.gap):
                raise ConnectionError("stream closed")
        if self.hang:
            self.closed.wait(30)
            raise ConnectionError("stream closed")

    def close(self):
        self.closed.set()


def _downloading(layer, current):
    return {"status": "Downloading", "id": layer, "progressDetail": {"current": current, "total": 10_000 * MB}}


def _client(api_client):
    return RentalDockerSdkClient(api_client, pull_timeout_seconds=20, pull_stall_window_seconds=0.2)


@pytest.mark.asyncio
async def test_a_pull_that_stops_moving_fails_as_stalled_within_a_window():
    api_client = SteppedPullApiClient(
        [[{"status": "Pulling fs layer", "id": "l1"}, _downloading("l1", 300 * MB)]], hang=True
    )
    started = time.monotonic()

    with pytest.raises(RentalDockerOperationError, match="pull stalled") as exc:
        await _client(api_client).pull(image="registry.example/big:1")

    assert time.monotonic() - started < 5
    assert "0 of 1 layers done, 0.3 GB downloaded" in str(exc.value)
    assert api_client.closed.is_set()  # the pull's stream is ended, not left running on the node


@pytest.mark.asyncio
async def test_a_pull_that_trickles_under_the_floor_fails_as_stalled():
    trickle = [[_downloading("l1", 300 * MB + step * MB)] for step in range(40)]  # 1 MB per 0.05 s
    api_client = SteppedPullApiClient([[{"status": "Pulling fs layer", "id": "l1"}], *trickle], gap=0.05)

    with pytest.raises(RentalDockerOperationError, match="pull stalled"):
        await _client(api_client).pull(image="registry.example/big:1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps",
    [
        # slow but steady download: 100 MB every 0.1 s
        [[_downloading("l1", n * 100 * MB)] for n in range(1, 10)],
        # a big layer downloaded, then a long extraction that reports its own progress
        [[_downloading("l1", 9_000 * MB), {"status": "Download complete", "id": "l1"}]]
        + [[{"status": "Extracting", "id": "l1", "progressDetail": {"current": n * 500 * MB}}] for n in range(1, 10)],
        # layers that register without moving bytes (cached blobs)
        [[{"status": "Already exists", "id": f"l{n}"}] for n in range(1, 10)],
    ],
)
async def test_a_pull_that_keeps_moving_is_left_to_finish(steps):
    # events come 5x faster than the window, so a loaded test box cannot stretch one gap past a window
    api_client = SteppedPullApiClient([*steps, [{"status": "Pull complete", "id": "l1"}]], gap=0.04)

    await _client(api_client).pull(image="registry.example/big:1")

    assert not api_client.closed.is_set()


class SlowStartPullApiClient(SteppedPullApiClient):
    """The registry answers only after several stall windows (or the docker thread starts late)."""

    def _post(self, *args, **kwargs):
        time.sleep(1.0)
        return object()


@pytest.mark.asyncio
async def test_windows_before_the_pull_starts_are_not_judged_as_a_stall():
    steps = [[{"status": "Pulling fs layer", "id": "l1"}, _downloading("l1", 300 * MB)], [_downloading("l1", 400 * MB)]]
    api_client = SlowStartPullApiClient([*steps, [{"status": "Pull complete", "id": "l1"}]], gap=0.05)

    await _client(api_client).pull(image="registry.example/big:1")

    assert not api_client.closed.is_set()


def _extracting_seconds(layer, seconds):
    # containerd image store: unpack progress is elapsed seconds, not bytes
    return {"status": "Extracting", "id": layer, "progressDetail": {"current": seconds, "units": "s"}}


_DOWNLOADED = [
    {"status": "Pulling fs layer", "id": "l1"},
    _downloading("l1", 500 * MB),
    {"status": "Download complete", "id": "l1"},
]


@pytest.mark.asyncio
async def test_an_unpack_reporting_seconds_is_progress_not_a_stall():
    steps = [_DOWNLOADED] + [[_extracting_seconds("l1", n)] for n in range(1, 30)]  # unpack spans several windows
    api_client = SteppedPullApiClient([*steps, [{"status": "Pull complete", "id": "l1"}]], gap=0.04)

    await _client(api_client).pull(image="registry.example/big:1")

    assert not api_client.closed.is_set()


@pytest.mark.asyncio
async def test_an_unpack_whose_seconds_stop_still_fails_as_stalled():
    api_client = SteppedPullApiClient([_DOWNLOADED + [_extracting_seconds("l1", 1)]], hang=True)

    with pytest.raises(RentalDockerOperationError, match="pull stalled"):
        await _client(api_client).pull(image="registry.example/big:1")

    assert api_client.closed.is_set()
