import asyncio
import time

from clients.backend_client import BackendClient
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse


class BackendDataUnavailable(Exception):
    pass


class RefreshedBackendDataSource:
    """The scheduler's `BackendDataSource`: the backend's rented list, read again at most once per refresh period."""

    def __init__(self, *, backend_client: BackendClient, refresh_seconds: float) -> None:
        self.backend_client = backend_client
        self.refresh_seconds = refresh_seconds
        self.read_task: asyncio.Task[RentedExecutorsResponse] | None = None
        self.read_started_at = 0.0

    async def get_backend_data(self) -> RentedExecutorsResponse:
        # concurrent callers await the same read; a failed read is not kept, the next call reads again
        if self.read_task is None or self.is_read_stale_or_failed(self.read_task):
            self.read_started_at = time.monotonic()
            self.read_task = asyncio.create_task(self.read_backend_data())
        return await self.read_task

    def is_read_stale_or_failed(self, read_task: asyncio.Task[RentedExecutorsResponse]) -> bool:
        if not read_task.done():
            return False
        if read_task.cancelled() or read_task.exception() is not None:
            return True
        return time.monotonic() - self.read_started_at >= self.refresh_seconds

    async def read_backend_data(self) -> RentedExecutorsResponse:
        # no cycle_snapshot_block: that read counts as the wave's snapshot read on the backend
        backend_data = await self.backend_client.get_rented_executors_now()
        if backend_data is None:
            raise BackendDataUnavailable("the backend did not return the rented executors")
        return backend_data
