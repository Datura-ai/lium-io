import asyncio
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from payload_models.payloads import (
    CachedModel,
    CacheVolume,
    ContainerCreateRequest,
    CustomOptions,
    ExternalVolumeInfo,
    WorkloadKind,
)
from services import docker_service as docker_service_module
from services.const import DPHN_CACHE_FREE_MARGIN_GB, DPHN_CACHE_LISTING_FLOOR_GB
from services.container_cleanup import (
    FILLER_IMAGE_REPOSITORIES,
    FILLER_WORKLOADS,
    idle_filler_images_removal_command,
)
from services.docker_service import (
    DockerService,
    RentalDiskFit,
    _clamp_rental_volume_to_free_disk,
    _filler_run_volume_gb,
    _wipe_volume_cmd,
)
from services.rental_docker_sdk import GpuDockerConfig, _build_host_config_kwargs


@pytest.fixture
def docker_service() -> DockerService:
    # _build_rental_container_run_spec is pure (no I/O), so mocked dependencies suffice.
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(),
        attestation_service=Mock(),
        rental_docker_client_factory=Mock(),
    )


def _make_payload(
    *,
    workload_kind: WorkloadKind,
    cache_volumes: list[CacheVolume] | None,
    active_container_names: list[str] | None = None,
) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="hk",
        executor_id="ex",
        pod_id="pod",
        docker_image="img:tag",
        gpu_uuids=["g0"],
        workload_kind=workload_kind,
        cache_volumes=cache_volumes,
        active_container_names=active_container_names or [],
    )


class FakeSshClient:
    """Records commands and replays a canned `docker volume ls` listing."""

    def __init__(self, listed_volumes: list[str]):
        self._listing = "\n".join(listed_volumes)
        self.commands: list[str] = []

    async def run(self, command: str, *args, **kwargs):
        self.commands.append(command)
        stdout = self._listing if "volume ls" in command else ""
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")


class HostSshClient(FakeSshClient):
    """Answers the three questions the affordability decision asks: which cache volumes exist, where
    the docker root is, and how much space is free on it."""

    def __init__(self, listed_volumes: list[str], free_gb: float):
        super().__init__(listed_volumes)
        self._free_bytes = int(free_gb * 1024**3)

    async def run(self, command: str, *args, **kwargs):
        self.commands.append(command)
        if "docker info" in command:
            return SimpleNamespace(exit_status=0, stdout="/var/lib/docker\n", stderr="")
        if "df -P -B1" in command:
            body = f"Filesystem 1B-blocks Used Available Capacity\n/dev/sda1 1 1 {self._free_bytes} 1% /hostfs"
            return SimpleNamespace(exit_status=0, stdout=body, stderr="")
        stdout = self._listing if "volume ls" in command else ""
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")


def _removed_volumes(ssh_client: FakeSshClient) -> list[str]:
    return sorted(
        name
        for command in ssh_client.commands
        if "volume rm" in command
        for name in command.split("volume rm ", 1)[1].split(" 2>/dev/null")[0].split()
    )


# ---------------------------------------------------------------- reclaim (levels 2 and 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(1900, False), (2000, True)])
async def test_a_cache_download_under_2000gb_free_beside_it_is_at_most_30pct_of_free_disk(docker_service, free_gb, granted):
    # the size comes from the name, not DPHN's 40 GB. 600 GB is 32% of 1900 GB and 30% of 2000 GB;
    # neither node keeps 2000 GB free beside it, so the share alone decides.
    ssh_client = HostSshClient(["volume_pod"], free_gb=free_gb)
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER,
        cache_volumes=[CacheVolume(name="engy_cache_hf_600gb_glm-1a2b3c4d", target="/root/models")],
    )
    payload.volume_limit_gb = 1000

    affordable = await docker_service.select_affordable_cache_volumes(ssh_client, payload, {})

    assert bool(affordable) is granted


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(220, False), (230, True)])
async def test_an_engy_checkpoint_and_the_pod_volume_must_leave_the_listing_floor_and_margin(
    docker_service, free_gb, granted
):
    # DAH-5014: real free disk minus the 31 GB checkpoint and the 40 GB pod volume created after this
    # check must stay over the 100 GB floor + 50 GB margin: 220 leaves 149, 230 leaves 159.
    ssh_client = HostSshClient(["volume_pod"], free_gb=free_gb)
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER,
        cache_volumes=[
            CacheVolume(name="engy_cache_hf_31gb_qwen3-8-27b-1a2b3c4d", target="/root/.cache/huggingface")
        ],
    )
    payload.volume_limit_gb = 40

    affordable = await docker_service.select_affordable_cache_volumes(ssh_client, payload, {})

    assert bool(affordable) is granted


@pytest.mark.parametrize(
    ("volume_limit_gb", "cache_names", "expected_gb"),
    [
        (1900, ["engy_cache_hf_1561gb_kimi-k3-1a2b3c4d"], 100),  # checkpoint in the cache: no second copy
        (1900, [], 1900),  # cache refused: the run volume still has to hold the checkpoint
        (40, ["engy_cache_hf_31gb_qwen3-8-27b-1a2b3c4d"], 40),  # never grows a smaller request
        (80, ["dphn_cache_hf_x"], 80),  # Dolphin keeps its size
        (None, ["engy_cache_hf_1561gb_kimi-k3-1a2b3c4d"], None),  # no storage limit: nothing to size
    ],
)
def test_the_filler_run_volume_drops_the_checkpoint_once_the_engy_cache_holds_it(
    volume_limit_gb, cache_names, expected_gb
):
    caches = [CacheVolume(name=name, target="/root/models") for name in cache_names]

    assert _filler_run_volume_gb(volume_limit_gb, caches) == expected_gb


@pytest.mark.asyncio
async def test_an_engy_checkpoint_of_unknown_size_is_never_downloaded_into_a_cache(docker_service):
    ssh_client = HostSshClient(["volume_pod"], free_gb=100_000)
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER,
        cache_volumes=[
            CacheVolume(name="engy_cache_hf_kimi-k3-1a2b3c4d", target="/root/.cache/huggingface")
        ],
    )

    assert await docker_service.select_affordable_cache_volumes(ssh_client, payload, {}) == []


@pytest.mark.asyncio
async def test_an_engy_create_sweeps_the_old_dolphin_cache_but_a_dolphin_create_keeps_the_engy_one(docker_service):
    # DAH-5192: a node moved to Engy no longer runs Dolphin; the reverse would drop a TB checkpoint
    engy = [CacheVolume(name="engy_cache_hf_new", target="/c")]
    ssh_client = FakeSshClient(["engy_cache_hf_new", "dphn_cache_hf_old", "volume_pod"])
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=engy)

    assert await docker_service.sweep_stale_cache_volumes(ssh_client, payload, {}) == ["dphn_cache_hf_old"]

    dolphin = [CacheVolume(name="dphn_cache_hf_new", target="/c")]
    ssh_client = FakeSshClient(["dphn_cache_hf_new", "engy_cache_hf_old"])
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=dolphin)

    assert await docker_service.sweep_stale_cache_volumes(ssh_client, payload, {}) == []


# ---------------------------------------------------------------- DAH-5192: partial caches, thresholds, rentals

_KIMI = "engy_cache_hf_1561gb_kimi-k3-1a2b3c4d"


class DuHostSshClient(HostSshClient):
    """A host whose existing cache volume holds `held_kb` (the helper's `du -sk` answer)."""

    def __init__(self, listed_volumes: list[str], free_gb: float, du_stdout: str):
        super().__init__(listed_volumes, free_gb)
        self._du_stdout = du_stdout

    async def run(self, command: str, *args, **kwargs):
        if "du -sk" in command:
            self.commands.append(command)
            return SimpleNamespace(exit_status=0, stdout=self._du_stdout, stderr="")
        return await super().run(command, *args, **kwargs)


def _kimi_filler(volume_limit_gb: int | None = 1900) -> ContainerCreateRequest:
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=_KIMI, target="/root/models")]
    )
    payload.volume_limit_gb = volume_limit_gb
    return payload


def _kb(gb: float) -> str:
    return f"{int(gb * 10**9 / 1024)}\t/cache\n"


@pytest.mark.asyncio
async def test_a_complete_cache_is_mounted_without_measuring_free_disk(docker_service):
    ssh_client = DuHostSshClient([_KIMI], free_gb=10, du_stdout=_kb(1560))

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _kimi_filler(), {}) == _kimi_filler().cache_volumes
    assert not any("df -P" in command for command in ssh_client.commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(3800, True), (1200, False)])
async def test_an_interrupted_download_is_resumed_when_the_node_can_afford_what_it_still_lacks(
    docker_service, free_gb, granted
):
    # A rental removed the filler at 400 of 1561 GB. 3800 free: the 1161 GB left fits, the volume is remounted and the
    # next run resumes it. 1200 free: 1200 - 1161 - 100 is under the floor, so the partial is not mounted.
    ssh_client = DuHostSshClient([_KIMI], free_gb=free_gb, du_stdout=_kb(400))

    affordable = await docker_service.select_affordable_cache_volumes(ssh_client, _kimi_filler(), {})

    assert bool(affordable) is granted
    assert any("df -P" in command for command in ssh_client.commands)


@pytest.mark.asyncio
@pytest.mark.parametrize("du_stdout", ["", "du: /cache: I/O error\n", "garbage"])
async def test_an_unmeasurable_cache_is_mounted_as_before(docker_service, du_stdout):
    ssh_client = DuHostSshClient([_KIMI], free_gb=10, du_stdout=du_stdout)

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _kimi_filler(), {}) != []


@pytest.mark.asyncio
@pytest.mark.parametrize("volume_limit_gb", [1900, None])
@pytest.mark.parametrize(("free_gb", "granted"), [(2600, False), (3500, False), (3600, True), (5100, True)])
async def test_a_big_checkpoint_is_cached_only_when_the_node_still_fits_kimi_k3_beside_it(
    docker_service, free_gb, granted, volume_limit_gb
):
    # The cache stays used, and the backend gives kimi-k3 only to a node with 2000 GB free. 3500 - 1561 = 1939 GB:
    # cached, the node would never fit kimi-k3 again, so the run downloads into its own volume. 3600 leaves 2039 GB.
    # 3700-5100 GB B300s were refused by the 30% share in prod (26 Oct) and re-downloaded on every run.
    ssh_client = HostSshClient(["volume_pod"], free_gb=free_gb)

    affordable = await docker_service.select_affordable_cache_volumes(ssh_client, _kimi_filler(volume_limit_gb), {})

    assert bool(affordable) is granted


def _rental(volume_limit_gb: int | None, storage_limit_gb: int | None = None) -> ContainerCreateRequest:
    payload = _make_payload(workload_kind=WorkloadKind.CUSTOMER_RENTAL, cache_volumes=None)
    payload.volume_limit_gb = volume_limit_gb
    payload.storage_limit_gb = storage_limit_gb
    return payload


@pytest.mark.asyncio
@pytest.mark.parametrize(("volume_limit_gb", "storage_limit_gb"), [(2000, None), (1300, 650)])
async def test_a_rental_that_fits_beside_the_cache_keeps_it(docker_service, volume_limit_gb, storage_limit_gb):
    # 2200 GB really free covers the volume and the container storage: the cache stays
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=2200)

    rental = _rental(volume_limit_gb, storage_limit_gb)
    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is False
    assert _removed_volumes(ssh_client) == []


@pytest.mark.asyncio
async def test_a_whole_node_rental_sized_on_the_listed_cache_evicts_it(docker_service):
    # DAH-5260: the 8x B300 lists 3950 GB free, the 1561 GB kimi-k3 cache included. The backend sizes a whole-node
    # rental on that (2620 GB volume + 1310 GB storage); 2389 GB really free cannot hold it, so the cache goes.
    ssh_client = HostSshClient([_KIMI, "dphn_cache_hf_x", "volume_pod"], free_gb=2389)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(2620, 1310), {}) is True
    assert _removed_volumes(ssh_client) == ["dphn_cache_hf_x", _KIMI]


@pytest.mark.asyncio
async def test_the_container_storage_is_a_quota_and_never_evicts_the_cache(docker_service):
    # DAH-6187: the 2300 GB volume and the 100 GB listing floor fit 2489 GB beside the cache; its 1150 GB
    # storage limit is a quota
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=2489)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(2300, 1150), {}) is False
    assert _removed_volumes(ssh_client) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(2420, []), (2389, [_KIMI])])
async def test_a_whole_node_rental_keeps_the_engy_cache_when_its_volume_fits_beside_it(
    docker_service, monkeypatch, free_gb, removed
):
    # DAH-6187, prod: the backend orders the whole free disk, the Engy cache counted as free (2300 GB volume +
    # 1150 GB storage). The volume needs 2300 GB + the sizing's 20 GB overhead, and the pod's writes the 100 GB
    # listing floor beside it (the reclaim looks only every ~15 min): 2420 GB keeps the cache, 2389 does not
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb)
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    rental = _rental(2300, 1150)
    rental.disk_share = 1.0

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed


@pytest.mark.asyncio
async def test_a_whole_node_rental_kept_beside_the_cache_is_sized_as_ordered(docker_service, monkeypatch):
    # DAH-6187: the volume the cache stays for is the one the renter ordered, not 2/3 of the free disk
    gb = 1024**3
    monkeypatch.setattr(docker_service, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(docker_service, "_get_fs_available_bytes", AsyncMock(return_value=2389 * gb))
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    rental = _rental(2300, 1150)
    rental.disk_share = 1.0

    sizing = await docker_service.resolve_volume_sizing(None, rental, "tag", {})

    assert (sizing.volume_limit_gb, sizing.storage_limit_gb) == (2300, 1150)


@pytest.mark.asyncio
@pytest.mark.parametrize("free_gb", [100_000, 100, 10])
@pytest.mark.parametrize("volumes", [[_KIMI, "dphn_cache_hf_x"], [_KIMI], ["dphn_cache_hf_x"]])
async def test_an_unsized_rental_keeps_every_cache_however_short_the_disk(docker_service, volumes, free_gb):
    # Rustam 2 Nov: no --storage-opt means the renter did not ask for the disk, so the cache survives the rental.
    # Evicting up front would re-download up to 1.5 TB after every such rental (the churn DAH-5014 stopped).
    ssh_client = DuHostSshClient([*volumes, "volume_pod"], free_gb=free_gb, du_stdout=_kb(1560))

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(None), {}) is False
    assert _removed_volumes(ssh_client) == []
    # decided on the request alone: no df or du read on the create path
    assert not any("df -P" in command or "du -sk" in command for command in ssh_client.commands)


@pytest.mark.asyncio
async def test_a_cache_removal_that_never_answers_is_given_up_and_the_rent_goes_on(docker_service, monkeypatch):
    # a wedged dockerd must not hold the create (and the node's create lock) forever
    class HangingRemoval(HostSshClient):
        async def run(self, command: str, *args, **kwargs):
            if "volume rm" in command:
                await asyncio.sleep(3600)
            return await super().run(command, *args, **kwargs)

    monkeypatch.setattr("services.docker_service.CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS", 0.01)
    ssh_client = HangingRemoval([_KIMI, "volume_pod"], free_gb=10)

    assert await asyncio.wait_for(docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(500), {}), 5) is True


@pytest.mark.asyncio
async def test_rental_evicts_the_oldest_cache_first_and_keeps_the_rest_once_it_fits(docker_service, monkeypatch):
    # A stale listing (the download kept writing until the filler was removed) must not fail a paid create: the
    # older cache goes first and the free-disk re-check stops the eviction there.
    class InspectingSshClient(FakeSshClient):
        async def run(self, command: str, *args, **kwargs):
            if "volume inspect" in command:
                self.commands.append(command)
                body = "engy_cache_hf_new 2026-10-22T10:00:00Z\nengy_cache_hf_old 2026-10-01T10:00:00Z"
                return SimpleNamespace(exit_status=0, stdout=body, stderr="")
            return await super().run(command, *args, **kwargs)

    ssh_client = InspectingSshClient(["engy_cache_hf_new", "engy_cache_hf_old", "volume_pod"])
    monkeypatch.setattr(docker_service, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(
        docker_service, "_get_fs_available_bytes", AsyncMock(side_effect=[50 * 1024**3, 60 * 1024**3, 900 * 1024**3])
    )  # before, after the idle filler images went, after the older cache went

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(500), {}) is True
    assert _removed_volumes(ssh_client) == ["engy_cache_hf_old"]


@pytest.mark.asyncio
async def test_a_rental_that_still_does_not_fit_after_the_eviction_is_clamped_to_the_freed_disk(docker_service):
    # a `volume rm` that failed (it hides errors behind `|| true`) frees nothing: 2389 GB stays free, so the legacy
    # 2620 GB volume would be preallocated on disk that was never freed and the create would fail
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=2389)
    rental = _rental(2620, 1310)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True
    assert rental.volume_limit_gb == 2389


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("removal_works", "listing_fails", "volume_gb"),
    [(True, False, 2620), (False, False, 2389), (True, True, 2389)],
)
async def test_a_rental_still_short_is_clamped_only_when_a_removal_failed(
    docker_service, removal_works, listing_fails, volume_gb
):
    # DAH-5260 review: every removal worked and the disk is still short, so the cache was not what was missing and the
    # size stays as ordered; a removal that left its volume behind clamps, and so does a re-listing that failed
    class RemovingSshClient(HostSshClient):
        removed = False

        async def run(self, command: str, *args, **kwargs):
            if "volume rm" in command and removal_works:
                self._listing = "volume_pod"
                self.removed = True
            if "volume ls" in command and listing_fails and self.removed:
                return SimpleNamespace(exit_status=1, stdout="", stderr="")
            return await super().run(command, *args, **kwargs)

    rental = _rental(2620, 1310)

    assert await docker_service.reclaim_dphn_cache_for_rental(
        RemovingSshClient([_KIMI, "volume_pod"], free_gb=2389), rental, {}
    ) is True
    assert rental.volume_limit_gb == volume_gb


class KilledFillerHostSshClient(HostSshClient):
    """prod 4 Nov, 8x B300: the filler the create killed is still exiting and mounts kimi-k3, so `volume rm` fails.
    The wipe unlinks the files (disk freed) only when every user is in its allowed list; the volume stays listed."""

    def __init__(self, users: list[str], freed_gb: float = 1561, held: bool = False, **kwargs):
        super().__init__([_KIMI, "volume_pod"], **kwargs)
        self.users = users
        self.freed_gb = freed_gb
        self.held = held  # the exiting filler still runs and holds the unlinked files open: no block is freed yet

    async def run(self, command: str, *args, **kwargs):
        if "volume rm" in command and "/proc/1/root" in command:
            allowed = command.split("ok=' ", 1)[1].split(" '", 1)[0].split()
            if all(user in allowed for user in self.users):
                self.commands.append(command)
                if self.held:
                    return SimpleNamespace(exit_status=0, stdout="wiped /x\n", stderr="")
                self._free_bytes += int(self.freed_gb * 1024**3)
                return SimpleNamespace(exit_status=0, stdout=f"wiped /x\ncache emptied: {_KIMI}\n", stderr="")
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_cache_the_killed_filler_still_mounts_is_wiped_and_the_order_keeps_its_size(docker_service):
    ssh_client = KilledFillerHostSshClient(["filler_79ba7fa2"], free_gb=2389)
    rental = _rental(2620, 1310)

    assert await docker_service.reclaim_dphn_cache_for_rental(
        ssh_client, rental, {}, killed_fillers=["filler_79ba7fa2"]
    ) is True
    assert rental.volume_limit_gb == 2620
    assert _removed_volumes(ssh_client) == [_KIMI]


@pytest.mark.asyncio
@pytest.mark.parametrize("killed_fillers", [[], ["filler_79ba7fa2"]])
async def test_a_cache_a_live_filler_mounts_is_not_wiped_and_the_order_clamps(docker_service, killed_fillers):
    ssh_client = KilledFillerHostSshClient(["filler_79ba7fa2", "filler_live"], free_gb=2389)
    rental = _rental(2620, 1310)

    assert await docker_service.reclaim_dphn_cache_for_rental(
        ssh_client, rental, {}, killed_fillers=killed_fillers
    ) is True
    assert rental.volume_limit_gb == 2389


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("users", "held", "volume_gb"),
    [
        (["filler_79ba7fa2"], False, 1250),
        (["filler_79ba7fa2", "filler_live"], False, 290),
        # lio#2219 review: unlinked but still held open by the exiting filler, so df did not move: a failed removal
        (["filler_79ba7fa2"], True, 290),
    ],
)
async def test_a_cache_the_wipe_emptied_is_no_failed_removal_when_kept_volumes_leave_the_rent_short(
    docker_service, monkeypatch, users, held, volume_gb
):
    # lio#2219 review: the wipe frees the cache's bytes but its empty volume stays listed. The kept volumes leave the
    # whole-node rent short either way, so the order stays as placed; only a wipe refused (live filler) clamps it.
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=1264 * 10**9))
    rental = _rental(1250, 625)
    rental.disk_share = 1.0
    ssh_client = KilledFillerHostSshClient(users, freed_gb=355, free_gb=300, held=held)

    assert await docker_service.reclaim_dphn_cache_for_rental(
        ssh_client, rental, {}, killed_fillers=["filler_79ba7fa2"]
    ) is True
    assert rental.volume_limit_gb == volume_gb


@pytest.mark.asyncio
async def test_the_emptied_mark_waits_for_every_running_holder_to_exit(docker_service):
    ssh_client = KilledFillerHostSshClient(["filler_79ba7fa2"], free_gb=2389)

    await docker_service.reclaim_dphn_cache_for_rental(
        ssh_client, _rental(2620, 1310), {}, killed_fillers=["filler_79ba7fa2"]
    )

    wipe = next(command for command in ssh_client.commands if "/proc/1/root" in command)
    assert wipe.index(f"docker ps -q --filter volume={_KIMI}") < wipe.index("echo 'cache emptied: ")
    # lio#2219 review: a failed `docker ps` also prints nothing, so the mark needs its exit status
    assert f'holders=$(/usr/bin/docker ps -q --filter volume={_KIMI}) && [ -z "$holders" ] && ' in wipe


@pytest.mark.asyncio
async def test_the_clamp_uses_the_reading_that_found_the_rent_short(docker_service, monkeypatch):
    # lio#2219 review: disk moving between the short check and the clamp must not resize the order on a second read
    class ShrinkingHost(KilledFillerHostSshClient):
        async def run(self, command: str, *args, **kwargs):
            # the still-listed check runs after the wipe, between the short check and the clamp
            if "volume ls" in command and any("/proc/1/root" in c for c in self.commands):
                self._free_bytes -= 100 * 1024**3
            return await super().run(command, *args, **kwargs)

    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=1264 * 10**9))
    rental = _rental(1250, 625)
    rental.disk_share = 1.0
    ssh_client = ShrinkingHost(["filler_79ba7fa2"], freed_gb=355, free_gb=300, held=True)

    await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}, killed_fillers=["filler_79ba7fa2"])

    assert rental.volume_limit_gb == 290


@pytest.mark.parametrize(
    ("free_now_gb", "volume_gb"),
    # the fit's own reading: plain df, or df plus pending trash once deferred deletion counts it (lio#2227)
    [(1000, 990), (1300, 1250)],
)
def test_the_clamp_sizes_on_the_same_free_disk_the_fit_read(free_now_gb, volume_gb):
    rental = _rental(1250, 625)
    fit = RentalDiskFit(own_gb=1250, existing_gb=0, disk_share=1.0, fresh_sizing=True, needs_free_gb=1300)

    _clamp_rental_volume_to_free_disk(rental, fit, free_now_gb)

    assert rental.volume_limit_gb == volume_gb


def test_the_wipe_refuses_a_volume_another_container_mounts():
    command = _wipe_volume_cmd(_KIMI, "filler_a", "filler_b")
    assert "ok=' filler_a filler_b '" in command and "exit 6" in command
    assert 'find "/proc/1/root$p" -mindepth 1 -maxdepth 1 -exec rm -rf {} +' in command


@pytest.mark.asyncio
async def test_an_emptied_cache_left_behind_is_swept_and_never_mounted_as_ready(docker_service):
    # the wipe leaves an empty kimi-k3 volume: another model's filler sweeps it, the same model's is charged it all
    other = _make_payload(
        workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name="engy_cache_hf_80gb_other", target="/c")]
    )
    assert await docker_service.sweep_stale_cache_volumes(FakeSshClient([_KIMI, "volume_pod"]), other, {}) == [_KIMI]

    ssh_client = DuHostSshClient([_KIMI], free_gb=1200, du_stdout=_kb(0))
    assert await docker_service.select_affordable_cache_volumes(ssh_client, _kimi_filler(), {}) == []


_DPHN = ["dphn_cache_dp_runtime-1a2b3c4d", "dphn_cache_hf_auto-5e6f7a8b"]


class KilledFillerDolphinHost(HostSshClient):
    """prod 4 Nov, 8x B300: the killed filler is still exiting (rm timed out, D state) and mounts both Dolphin
    volumes, so `volume rm` fails; each wipe frees `wiped_gb` when every user is in its allowed list."""

    def __init__(self, users: list[str], wiped_gb: float, **kwargs):
        super().__init__([*_DPHN, "volume_pod"], **kwargs)
        self.users = users
        self.wiped_gb = wiped_gb

    async def run(self, command: str, *args, **kwargs):
        if "volume rm" in command and "/proc/1/root" in command:
            allowed = command.split("ok=' ", 1)[1].split(" '", 1)[0].split()
            if all(user in allowed for user in self.users):
                self._free_bytes += int(self.wiped_gb * 1024**3)
        return await super().run(command, *args, **kwargs)


def _one_eighth_rental(monkeypatch, docker_service, volume_gb: int, storage_gb: int, existing_bytes: int):
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=existing_bytes))
    rental = _rental(volume_gb, storage_gb)
    rental.disk_share = 0.125
    return rental


# the 4 Nov creates' orders; the Dolphin set's on-disk size there was not logged, so each wipe frees half the
# gap plus a little (illustrative). Their logged free disk held the volume alone (DAH-6187), so the free disk
# here is set below what the volume needs.
_DOLPHIN_CASES = [
    pytest.param("filler_killed_a", 271, 135, 587 * 10**9, 1500.0, id="14:51Z"),
    pytest.param("filler_killed_b", 358, 179, int(1596.3 * 1024**3), 1200.0, id="18:37Z"),
    # 1/8 slice, a 79 GB volume beside 540 GB of pod volumes: needs 149.1 GiB free, 100 free
    pytest.param("filler_killed_c", 79, 39, 540 * 10**9, 100.0, id="20:04Z"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("filler", "volume_gb", "storage_gb", "existing_bytes", "free_gb"), _DOLPHIN_CASES)
async def test_dolphin_caches_the_killed_filler_still_mounts_are_wiped_and_the_order_keeps_its_size(
    docker_service, monkeypatch, filler, volume_gb, storage_gb, existing_bytes, free_gb
):
    rental = _one_eighth_rental(monkeypatch, docker_service, volume_gb, storage_gb, existing_bytes)
    # DAH-6481: the Dolphin cache goes only until the volume and its margin fit, so each wipe frees half that gap
    needs_gb = (await docker_service._rental_disk_fit(None, rental)).needs_free_gb
    gap_gb = needs_gb - DPHN_CACHE_LISTING_FLOOR_GB + DPHN_CACHE_FREE_MARGIN_GB - free_gb
    ssh_client = KilledFillerDolphinHost([filler], wiped_gb=gap_gb / 2 + 1, free_gb=free_gb)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}, killed_fillers=[filler]) is True
    assert _removed_volumes(ssh_client) == _DPHN
    assert any("/proc/1/root" in command and _DPHN[0] in command for command in ssh_client.commands)
    assert rental.volume_limit_gb == volume_gb


@pytest.mark.asyncio
@pytest.mark.parametrize(("filler", "volume_gb", "storage_gb", "existing_bytes", "free_gb"), _DOLPHIN_CASES)
async def test_dolphin_caches_a_live_filler_mounts_are_not_wiped_and_the_order_clamps(
    docker_service, monkeypatch, filler, volume_gb, storage_gb, existing_bytes, free_gb
):
    rental = _one_eighth_rental(monkeypatch, docker_service, volume_gb, storage_gb, existing_bytes)
    ssh_client = KilledFillerDolphinHost([filler, "filler_live"], wiped_gb=500, free_gb=free_gb)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}, killed_fillers=[filler]) is True
    assert rental.volume_limit_gb < volume_gb


@pytest.mark.asyncio
@pytest.mark.parametrize(("held_gb", "free_gb", "granted"), [(0, 1500, False), (0, 1600, True), (12, 100, True)])
async def test_an_emptied_dolphin_cache_is_charged_its_download_and_a_filled_one_mounts_as_before(
    docker_service, held_gb, free_gb, granted
):
    # the wipe leaves the volume empty: mounting it is the 476 GB weights download again, 32% of 1500 GB
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=_DPHN[1], target="/c")])
    payload.volume_limit_gb = 40
    ssh_client = DuHostSshClient([_DPHN[1]], free_gb=free_gb, du_stdout=_kb(held_gb))

    assert bool(await docker_service.select_affordable_cache_volumes(ssh_client, payload, {})) is granted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("volumes", "free_gb", "granted"),
    [
        (_DPHN, 1586, False),  # the weights are 476 GB: over 30% of 1586 GB
        (_DPHN, 1587, True),
        ([_DPHN[0]], 250, True),  # the runtime volume alone is 14 GB
        ([_DPHN[0]], 200, False),  # 200 - 14 - 40 is under the listing floor and margin
    ],
)
async def test_a_new_dolphin_cache_is_charged_its_real_size(docker_service, volumes, free_gb, granted):
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=name, target="/c") for name in volumes]
    )
    payload.volume_limit_gb = 40
    ssh_client = HostSshClient(["volume_pod"], free_gb=free_gb)

    assert bool(await docker_service.select_affordable_cache_volumes(ssh_client, payload, {})) is granted


@pytest.mark.asyncio
async def test_an_unmeasured_dolphin_cache_is_mounted_as_before(docker_service):
    # a failed du on a warm node must not cost it the 476 GB of weights it already holds
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=_DPHN[1], target="/c")])
    payload.volume_limit_gb = 40
    ssh_client = DuHostSshClient([_DPHN[1]], free_gb=100, du_stdout="")

    assert await docker_service.select_affordable_cache_volumes(ssh_client, payload, {}) != []


@pytest.mark.asyncio
async def test_a_timed_out_removal_still_clamps_the_rental_to_the_free_disk(docker_service, monkeypatch):
    class HangingRemoval(HostSshClient):
        async def run(self, command: str, *args, **kwargs):
            if "volume rm" in command:
                await asyncio.sleep(3600)
            return await super().run(command, *args, **kwargs)

    monkeypatch.setattr("services.docker_service.CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS", 0.01)
    rental = _rental(500)

    await asyncio.wait_for(
        docker_service.reclaim_dphn_cache_for_rental(HangingRemoval([_KIMI, "volume_pod"], free_gb=300), rental, {}), 5
    )
    assert rental.volume_limit_gb == 300


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "clamped_gb"), [(1300, 1250), (655, 645)])
async def test_a_failed_removal_clamps_a_whole_node_order_to_df_free_and_never_above_it(
    docker_service, monkeypatch, free_gb, clamped_gb
):
    # prod 12 Nov, 8x 5090: two stopped pods keep 1264 GB of volumes, the cache removal frees nothing. Counting those
    # volumes raised the 1250 GB order to 1812; dropping that alone left it unclamped, so the fresh sizing's 645 GB
    # went through short (lio#2219 review). The clamp follows df free less headroom, never above the order.
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=1264 * 10**9))
    rental = _rental(1250, 625)
    rental.disk_share = 1.0

    assert await docker_service.reclaim_dphn_cache_for_rental(
        HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb), rental, {}
    ) is True
    assert rental.volume_limit_gb == clamped_gb


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(2389, []), (1000, [])])
async def test_a_recreate_on_its_existing_volume_needs_no_free_disk_and_is_never_clamped(
    docker_service, free_gb, removed
):
    # the pod's 2620 GB volume is already preallocated, outside df free, and its 1310 GB storage is a quota
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb)
    rental = _rental(2620, 1310)
    rental.local_volume = "volume_pod"

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed
    assert rental.volume_limit_gb == 2620


class RemovingHostSshClient(HostSshClient):
    """`volume rm` takes the volume off the listing unless the host refuses it (still mounted)."""

    def __init__(self, listed_volumes: list[str], free_gb: float, refuses: set[str] = frozenset()):
        super().__init__(listed_volumes, free_gb)
        self._volumes = list(listed_volumes)
        self._refuses = set(refuses)

    async def run(self, command: str, *args, **kwargs):
        if "volume rm" in command:
            for name in command.split("volume rm ", 1)[1].split(" 2>/dev/null")[0].split():
                if name in self._volumes and name not in self._refuses:
                    self._volumes.remove(name)
            self._listing = "\n".join(self._volumes)
        return await super().run(command, *args, **kwargs)


def _whole_node_rental(monkeypatch, docker_service) -> ContainerCreateRequest:
    # a 2300 GB fresh-sized volume needs 2320 GB free (+20 GB sizing overhead), 2420 GB with the listing floor;
    # the Dolphin cache stays beside it from 2370 GB (+50 GB free margin, so the container never starts on a full disk)
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    rental = _rental(2300, 1150)
    rental.disk_share = 1.0
    return rental


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(2420, []), (2389, []), (2370, []), (2369, _DPHN), (2320, _DPHN)])
async def test_a_dolphin_cache_stays_while_the_rental_volume_fits_beside_it(docker_service, monkeypatch, free_gb, removed):
    # DAH-6481: the listing never counts the Dolphin cache as free, so the renter's volume never needs it gone;
    # the listing floor is write room the tight-disk sweep gives back later. It goes only when the volume is short.
    ssh_client = HostSshClient([*_DPHN, "volume_pod"], free_gb=free_gb)
    rental = _whole_node_rental(monkeypatch, docker_service)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == sorted(removed)
    if not removed:
        assert rental.volume_limit_gb == 2300  # kept: never clamped


@pytest.mark.asyncio
async def test_the_engy_cache_still_gives_way_to_the_floor_but_the_dolphin_cache_beside_it_stays(
    docker_service, monkeypatch
):
    # the Engy cache was listed as free disk, so it still goes until the floor fits; the Dolphin cache stays
    # once the volume fits (2389 GB: volume and margin yes, floor no)
    ssh_client = RemovingHostSshClient([_KIMI, *_DPHN, "volume_pod"], free_gb=2389)
    rental = _whole_node_rental(monkeypatch, docker_service)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True
    assert _removed_volumes(ssh_client) == [_KIMI]
    assert rental.volume_limit_gb == 2300


@pytest.mark.asyncio
async def test_an_engy_cache_the_host_refused_to_remove_does_not_keep_the_dolphin_cache(docker_service, monkeypatch):
    # `volume rm ... || true` exits 0 either way: the Engy cache still listed counts as not freed (lio#2272 review)
    ssh_client = RemovingHostSshClient([_KIMI, *_DPHN, "volume_pod"], free_gb=2389, refuses={_KIMI})
    rental = _whole_node_rental(monkeypatch, docker_service)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True
    assert _removed_volumes(ssh_client) == sorted([_KIMI, *_DPHN])


@pytest.mark.asyncio
async def test_a_rental_takes_the_engy_cache_before_an_older_dolphin_cache(docker_service, monkeypatch):
    # the listing offered the Engy cache as free disk, never the Dolphin one, so the Engy family goes first
    class InspectingSshClient(FakeSshClient):
        async def run(self, command: str, *args, **kwargs):
            if "volume inspect" in command:
                self.commands.append(command)
                body = f"{_KIMI} 2026-10-22T10:00:00Z\ndphn_cache_hf_x 2026-10-01T10:00:00Z"
                return SimpleNamespace(exit_status=0, stdout=body, stderr="")
            return await super().run(command, *args, **kwargs)

    ssh_client = InspectingSshClient([_KIMI, "dphn_cache_hf_x", "volume_pod"])
    monkeypatch.setattr(docker_service, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(
        docker_service,
        "_get_fs_available_bytes",
        AsyncMock(side_effect=[50 * 1024**3, 60 * 1024**3] + [900 * 1024**3] * 3),
    )

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(500), {}) is True
    assert _removed_volumes(ssh_client) == [_KIMI]


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_after_gb", "volume_gb"), [(3950, 1310), (2389, 1184)])
async def test_a_half_node_rental_evicts_the_cache_its_share_was_sized_on(
    docker_service, monkeypatch, free_after_gb, volume_gb
):
    # a 1310 GB volume at half the node needs 2620 GB free plus the sizing's 20 GB overhead; 2389 GB
    # beside the cache is not enough, so the cache goes. A removal that freed nothing clamps the volume to what the
    # sizing will give.
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=2389)
    gb = 1024**3
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    monkeypatch.setattr(
        docker_service, "_get_fs_available_bytes", AsyncMock(side_effect=[2389 * gb] * 2 + [free_after_gb * gb] * 3)
    )
    rental = _rental(1310, 655)
    rental.disk_share = 0.5

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True
    assert _removed_volumes(ssh_client) == [_KIMI]
    assert rental.volume_limit_gb == volume_gb


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(195, [_KIMI]), (210, [])])
async def test_a_fresh_sized_rental_counts_the_sizing_overhead_in_its_fit(docker_service, monkeypatch, free_gb, removed):
    # DAH-5260 live test: resolve_volume_sizing keeps 20 GB back, so an 82 GB volume needs 102 GB free (DAH-6187:
    # the 41 GB storage is a quota) plus the 100 GB listing floor. The fit check leaves out the same 20 GB.
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb)
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    rental = _rental(82, 41)
    rental.disk_share = 1.0

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(205, [_KIMI]), (215, [])])
async def test_a_fresh_sized_rental_fits_only_under_the_df_guard_too(docker_service, monkeypatch, free_gb, removed):
    # DAH-5260 review: 500 GB of pod volumes already on the node make the pool fit, but resolve_volume_sizing's
    # df_guard caps the volume at df free less 10 GB, so 100 GB needs 110 GB free, plus the 100 GB listing floor,
    # or the cache goes
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb)
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=500 * 1024**3))
    rental = _rental(100, 50)
    rental.disk_share = 1.0

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(225, [_KIMI]), (235, [])])
async def test_a_rental_with_a_volume_needs_its_s3fs_cache_reserve_free_too(docker_service, monkeypatch, free_gb, removed):
    # DAH-7320: as the df_guard case, plus the 20 GB the Volume's s3fs cache may take
    ssh_client = HostSshClient([_KIMI, "volume_pod"], free_gb=free_gb)
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=500 * 1024**3))
    rental = _rental(100, 50)
    rental.disk_share = 1.0
    rental.external_volume_info = ExternalVolumeInfo(
        name="celium-volume", plugin="s3fs", iam_user_access_key="k", iam_user_secret_key="s"
    )

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed


class ImageHostSshClient(HostSshClient):
    """Also keeps the host's image store: the idle-filler-image removal (image ls | xargs image rm) deletes
    every listed image whose repository a `--filter reference=` names."""

    def __init__(self, listed_volumes: list[str], free_gb: float, images: list[str]):
        super().__init__(listed_volumes, free_gb)
        self.images = set(images)

    async def run(self, command: str, *args, **kwargs):
        if "image ls" in command and "image rm" in command:
            self.commands.append(command)
            repositories = {part.split("=", 1)[1] for part in command.split() if part.startswith("reference=")}
            self.images = {image for image in self.images if image.rsplit(":", 1)[0] not in repositories}
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        return await super().run(command, *args, **kwargs)


_ENGY_IMAGE = "ghcr.io/hanlinai/engy-golden-serve:0.8.9"


@pytest.mark.asyncio
@pytest.mark.parametrize("renter_image", [_ENGY_IMAGE, "img:tag"])
async def test_the_reclaim_never_removes_the_image_the_rental_is_about_to_run(docker_service, renter_image):
    # prod 4 Nov: a renter rented the Engy image; it was pulled, the reclaim's idle-filler-image removal deleted
    # it (no container used it yet), and docker run failed "No such image". Order: pull -> reclaim -> run.
    ssh_client = ImageHostSshClient([_KIMI, "volume_pod"], free_gb=2389, images=[_ENGY_IMAGE, "daturaai/dolphin:1"])
    rental = _rental(2620, 1310)
    rental.docker_image = renter_image
    ssh_client.images.add(renter_image)  # the pull

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True

    assert renter_image in ssh_client.images  # docker run finds it
    assert "daturaai/dolphin:1" not in ssh_client.images  # other idle filler images still go
    assert (_ENGY_IMAGE in ssh_client.images) is (renter_image == _ENGY_IMAGE)
    assert _removed_volumes(ssh_client) == [_KIMI]


@pytest.mark.parametrize("keep_image", ["daturaai/dolphin:1", "docker.io/daturaai/dolphin:1", "index.docker.io/daturaai/dolphin:1"])
def test_the_idle_filler_removal_keeps_the_rented_image_under_any_docker_hub_prefix(keep_image):
    command = idle_filler_images_removal_command(keep_image)

    assert "reference=daturaai/dolphin " not in command
    assert "reference=daturaai/dlph " in command


# The image whose every GPU process is foreign: no Lium workload runs on dlph any more.
_FILLER_IMAGES_WITHOUT_PROCESS_NAMES = {"daturaai/dlph"}


def test_every_filler_image_is_judged_by_its_gpu_process_names():
    assert {repository for repository, workload in FILLER_WORKLOADS.items() if not workload.process_names} == (
        _FILLER_IMAGES_WITHOUT_PROCESS_NAMES
    )


def test_the_idle_filler_image_removal_takes_every_filler_image_but_pearl_miner():
    assert FILLER_IMAGE_REPOSITORIES == ("ghcr.io/hanlinai/engy-golden-serve", "daturaai/dolphin", "daturaai/dlph")


class CacheDuHostSshClient(RemovingHostSshClient):
    """The helper's `du -sk /cache/0 /cache/1 ...` answers with these GB per cache, in mount order; the idle filler
    images' `docker image inspect` with `image_gb`."""

    def __init__(
        self, listed_volumes: list[str], free_gb: float, cache_gb: list[float] | None, image_gb: list[float] = ()
    ):
        super().__init__(listed_volumes, free_gb)
        self._cache_gb = cache_gb
        self._image_gb = list(image_gb)

    async def run(self, command: str, *args, **kwargs):
        if "du -sk" in command:
            self.commands.append(command)
            if self._cache_gb is None:
                return SimpleNamespace(exit_status=125, stdout="", stderr="no such image")
            stdout = "".join(f"{int(gb * 1024**2)}\t/cache/{i}\n" for i, gb in enumerate(self._cache_gb))
            return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")
        if "image inspect" in command:
            self.commands.append(command)
            return SimpleNamespace(exit_status=0, stdout="".join(f"{int(gb * 1024**3)}\n" for gb in self._image_gb))
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("free_gb", "cache_gb", "image_gb", "removed"),
    [
        (1300, [20, 13], [], []),  # ~1 TB short, the caches free 33 GB: never a cold start for nothing
        (2290, [20, 13], [], _DPHN),  # 2323 GB once they go: the 2320 GB volume fits (no margin: nothing is kept)
        (2280, [20, 13], [], []),  # 2313 GB: still short
        (2280, [20, 13], [10], _DPHN),  # the idle filler images go first and make up the rest
        (1300, None, [], _DPHN),  # sizes unreadable: removed as before
    ],
)
async def test_the_caches_stay_when_removing_them_cannot_make_the_rental_fit(
    docker_service, monkeypatch, free_gb, cache_gb, image_gb, removed
):
    # Rustam (lio#2272): skip the delete when the rental is short by more than the caches on disk can free
    ssh_client = CacheDuHostSshClient([*_DPHN, "volume_pod"], free_gb=free_gb, cache_gb=cache_gb, image_gb=image_gb)
    rental = _whole_node_rental(monkeypatch, docker_service)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is bool(removed)
    assert _removed_volumes(ssh_client) == sorted(removed)
    if not removed:
        assert rental.volume_limit_gb == 2300
        assert not any("image rm" in command for command in ssh_client.commands)  # nor the idle filler images


class HangingDuHostSshClient(RemovingHostSshClient):
    async def run(self, command: str, *args, **kwargs):
        if "du -sk" in command:
            await asyncio.sleep(3600)  # a hung `docker rm -f` before the helper
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_hung_size_read_does_not_stall_the_create(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service.CACHE_SIZE_READ_TIMEOUT_SECONDS", 0.01)
    ssh_client = HangingDuHostSshClient([*_DPHN, "volume_pod"], free_gb=1300)
    rental = _whole_node_rental(monkeypatch, docker_service)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, rental, {}) is True  # unreadable: as before
    assert _removed_volumes(ssh_client) == sorted(_DPHN)


# ---------------------------------------------------------------- DAH-6406: a provider job's cache, the Engy rules

_JOB = "job_cache_500gb_0123456789ab"


def _job_filler(volume_limit_gb: int | None = 100) -> ContainerCreateRequest:
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=_JOB, target="/cache")])
    payload.volume_limit_gb = volume_limit_gb
    return payload


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(1600, False), (1700, True)])
async def test_a_new_job_cache_is_at_most_30pct_of_free_disk(docker_service, free_gb, granted):
    # the size comes from the name: 500 GB is 31% of 1600 GB, 29% of 1700 GB
    ssh_client = HostSshClient(["volume_pod"], free_gb=free_gb)

    affordable = await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {})

    assert bool(affordable) is granted


@pytest.mark.asyncio
@pytest.mark.parametrize("volume_limit_gb", [1000, None])
@pytest.mark.parametrize(("free_gb", "granted"), [(2850, False), (2950, True)])
async def test_a_job_cache_over_30pct_is_granted_when_2000gb_stays_free_beside_it(
    docker_service, volume_limit_gb, free_gb, granted
):
    # one rule for every cache family: 900 GB is over 30% of both; 2950 GB leaves 2050 GB beside it, 2850 GB leaves 1950
    big = "job_cache_900gb_0123456789ab"
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=big, target="/cache")])
    payload.volume_limit_gb = volume_limit_gb

    affordable = await docker_service.select_affordable_cache_volumes(HostSshClient([], free_gb=free_gb), payload, {})

    assert bool(affordable) is granted


@pytest.mark.asyncio
async def test_a_job_cache_must_leave_the_listing_floor_and_margin(docker_service):
    # 10 GB of 200 free is 5%, but 200 - 10 - 100 (run volume) = 90 is under the 150 GB floor + margin
    small = "job_cache_10gb_0123456789ab"
    payload = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name=small, target="/cache")])
    payload.volume_limit_gb = 100

    assert await docker_service.select_affordable_cache_volumes(HostSshClient([], free_gb=200), payload, {}) == []


@pytest.mark.asyncio
async def test_a_job_cache_without_a_size_is_never_granted(docker_service):
    payload = _make_payload(
        workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name="job_cache_0123456789ab", target="/cache")]
    )

    assert await docker_service.select_affordable_cache_volumes(HostSshClient([], free_gb=100_000), payload, {}) == []


@pytest.mark.asyncio
async def test_an_existing_full_job_cache_is_mounted_without_measuring_free_disk(docker_service):
    ssh_client = DuHostSshClient([_JOB], free_gb=10, du_stdout=_kb(499))

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {}) == _job_filler().cache_volumes
    assert not any("df -P" in command for command in ssh_client.commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(1400, True), (1300, False)])
async def test_an_existing_job_cache_is_charged_what_it_can_still_grow_by(docker_service, free_gb, granted):
    # 100 of 500 GB held: 400 GB is charged like an interrupted Engy download (29% of 1400, 31% of 1300)
    ssh_client = DuHostSshClient([_JOB], free_gb=free_gb, du_stdout=_kb(100))

    assert bool(await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {})) is granted


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "granted"), [(1700, True), (1600, False)])
async def test_a_job_cache_over_its_size_is_removed_and_charged_as_new(docker_service, free_gb, granted):
    # 600 GB held in a 500 GB cache: never mounted again as complete; it goes and its whole 500 GB is charged
    ssh_client = DuHostSshClient([_JOB], free_gb=free_gb, du_stdout=_kb(600))

    assert bool(await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {})) is granted
    assert _removed_volumes(ssh_client) == [_JOB]


class RefusingRemovalDuHostSshClient(DuHostSshClient):
    async def run(self, command: str, *args, **kwargs):
        if "volume rm" in command:
            self.commands.append(command)
            return SimpleNamespace(exit_status=1, stdout="", stderr="volume is in use")
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_job_cache_over_its_size_that_docker_keeps_is_never_mounted(docker_service):
    ssh_client = RefusingRemovalDuHostSshClient([_JOB], free_gb=100_000, du_stdout=_kb(600))

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {}) == []


class HangingRemovalDuHostSshClient(DuHostSshClient):
    async def run(self, command: str, *args, **kwargs):
        if "volume rm" in command:
            await asyncio.sleep(3600)  # a wedged dockerd
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_job_cache_over_its_size_whose_removal_hangs_is_never_mounted(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service.CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS", 0.01)
    ssh_client = HangingRemovalDuHostSshClient([_JOB], free_gb=100_000, du_stdout=_kb(600))

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {}) == []


class FailingListingDuHostSshClient(DuHostSshClient):
    async def run(self, command: str, *args, **kwargs):
        if "volume ls" in command:
            self.commands.append(command)
            return SimpleNamespace(exit_status=1, stdout="", stderr="Cannot connect to the Docker daemon")
        return await super().run(command, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_job_cache_is_not_mounted_when_the_volume_listing_fails(docker_service):
    # an unlisted job cache can still exist and be over its size, so it is not mounted this run
    ssh_client = FailingListingDuHostSshClient([_JOB], free_gb=100_000, du_stdout=_kb(600))

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {}) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("du_stdout", ["", "du: /cache: I/O error\n", "garbage"])
async def test_an_unmeasurable_job_cache_is_never_mounted(docker_service, du_stdout):
    # it can be over its size (a du that times out on it), so it is never mounted free
    ssh_client = DuHostSshClient([_JOB], free_gb=100_000, du_stdout=du_stdout)

    assert await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {}) == []


@pytest.mark.asyncio
async def test_a_launch_measures_only_its_own_job_cache(docker_service):
    other = "job_cache_100gb_ba9876543210"
    ssh_client = DuHostSshClient([_JOB, other], free_gb=100_000, du_stdout=_kb(600))

    await docker_service.select_affordable_cache_volumes(ssh_client, _job_filler(), {})

    assert [command for command in ssh_client.commands if other in command and "volume ls" not in command] == []


@pytest.mark.asyncio
async def test_a_providers_own_job_cache_lookalike_is_never_swept_or_reclaimed(docker_service):
    # only job_cache_<N>gb_<12 hex> is ours; a provider's job_cache_backup stays
    old = "job_cache_100gb_0123456789ab"
    ssh_client = FakeSshClient([_JOB, old, "job_cache_backup", "job_cache_100gb_mine"])

    assert await docker_service.sweep_stale_cache_volumes(ssh_client, _job_filler(), {}) == [old]

    ssh_client = HostSshClient(["job_cache_backup", "volume_pod"], free_gb=800)
    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(1000), {}) is False
    assert _removed_volumes(ssh_client) == []


@pytest.mark.asyncio
async def test_a_job_create_sweeps_another_job_cache_and_a_lium_create_keeps_it(docker_service):
    old = "job_cache_100gb_0123456789ab"
    ssh_client = FakeSshClient([_JOB, old, "dphn_cache_hf_x", "volume_pod"])

    assert await docker_service.sweep_stale_cache_volumes(ssh_client, _job_filler(), {}) == [old]

    dolphin = _make_payload(workload_kind=WorkloadKind.FILLER, cache_volumes=[CacheVolume(name="dphn_cache_hf_x", target="/c")])
    assert await docker_service.sweep_stale_cache_volumes(FakeSshClient([_JOB, "dphn_cache_hf_x"]), dolphin, {}) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(2500, []), (800, [_JOB])])
async def test_a_rental_evicts_a_job_cache_only_when_it_needs_the_disk(docker_service, free_gb, removed):
    # the same eviction as the Lium caches: the job cache is one more filler cache volume
    ssh_client = HostSshClient([_JOB, "volume_pod"], free_gb=free_gb)

    assert await docker_service.reclaim_dphn_cache_for_rental(ssh_client, _rental(1000), {}) is bool(removed)
    assert _removed_volumes(ssh_client) == removed


# ---------------------------------------------------------------- DAH-5846: a rental mounts the model it starts

_WEIGHTS = "dphn_cache_hf_org-model-0a1b2c3d"
_HUB = "worker/cache/hub"
_SNAPSHOT = f"{_HUB}/models--Org--Model-1/snapshots/{'c' * 40}/model-00001-of-00002.safetensors"
_BLOB = f"{_HUB}/models--Org--Model-1/blobs/{'a' * 64}"
_SHARED = f"{_HUB}/blobs/{'e' * 2}/{'e' * 64}"
_LINK = f"../../blobs/{'a' * 64}"


def _model_rental(volume=_WEIGHTS, repo="Org/Model-1", **fields) -> ContainerCreateRequest:
    rental = _rental(1000, 500)
    rental.disk_share = 1.0
    rental.whole_host = True
    rental.cached_model = CachedModel(volume=volume, repo=repo)
    return rental.model_copy(update=fields)


class ModelHost(FakeSshClient):
    """Its cache holds the snapshot files `found`; the pod's mounts show `seen`, by default what was mounted."""

    def __init__(self, found: list[str], seen: list[str] | None = None, status: int = 0):
        super().__init__([])
        self.found, self.seen, self.status = found, seen, status

    async def run(self, command: str, *args, **kwargs):
        self.commands.append(command)
        mounted = re.findall(r"dst=(\S+),volume-subpath", command)
        lines = (mounted if self.seen is None else self.seen) if mounted else self.found
        return SimpleNamespace(exit_status=self.status if mounted else 0, stdout="\n".join(lines))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("link", "file", "target"),
    [
        (_LINK, _BLOB, f"blobs/{'a' * 64}"),
        (_LINK, _SHARED, f"blobs/{'a' * 64}"),  # huggingface_hub 1.32 and newer
        ("", _SNAPSHOT, _SNAPSHOT.split("Model-1/")[1]),  # downloaded into the snapshot itself
    ],
)
async def test_a_rental_gets_each_weights_file_of_its_model_and_nothing_else(docker_service, link, file, target):
    host = ModelHost([f"{link}|/v/{_SNAPSHOT}|/v/{file}"])
    rental = _model_rental(is_sysbox=True, custom_options=CustomOptions())

    files = await docker_service.find_cached_model(host, rental, {})

    # the pod's own mount was tried first, in the pod's runtime
    assert f"src={_WEIGHTS},readonly,dst=/lium/model/{target},volume-subpath={file} " in host.commands[1]
    assert "--runtime sysbox-runc" in host.commands[1]
    spec = docker_service._build_rental_container_run_spec(
        payload=rental,
        container_name="pod_test",
        custom_options=rental.custom_options,
        port_maps=[(22, 30022, 40022)],
        local_volume="volume_pod",
        local_volume_path="/root",
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=None,
        cpu_count=None,
        cached_model=files,
    )
    assert [m for m in _build_host_config_kwargs(spec)["mounts"] if m.get("Source")] == [
        {
            "Target": f"/lium/model/{target}",
            "Source": _WEIGHTS,
            "Type": "volume",
            "ReadOnly": True,
            "VolumeOptions": {"NoCopy": True, "Subpath": file},
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("found", "seen", "status"),
    [
        ([], None, 0),  # another model, or no volume
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/token"], None, 0),  # a link to a file that is no blob
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_HUB}/models--Org--Private/blobs/{'a' * 64}"], None, 0),
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_BLOB},x"], None, 0),
        ([f"{_LINK}|/v/$(id)/{_SNAPSHOT}|/v/$(id)/{_BLOB}"], None, 0),
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_BLOB}"], [], 0),  # not readable for this pod
        # a dockerd that ignores the file shows the whole volume
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_BLOB}"], [f"/lium/model/blobs/{'a' * 64}/token"], 0),
        ([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_BLOB}"], None, 124),  # timed out after it had named every file
    ],
)
async def test_without_exactly_the_models_files_the_pod_starts_as_before(docker_service, found, seen, status):
    assert await docker_service.find_cached_model(ModelHost(found, seen, status), _model_rental(), {}) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"cached_model": None},
        {"whole_host": False},  # neighbours: their disk would have to fit beside the pinned volume too
        {"whole_host": None},  # a backend that does not say
        {"workload_kind": WorkloadKind.FILLER},
        {"cached_model": CachedModel(volume="volume_other_pod", repo="Org/Model-1")},
        {"cached_model": CachedModel(volume=_WEIGHTS, repo="Org/Model;id")},
    ],
)
async def test_a_rental_that_gets_no_model_files_never_reaches_the_host(docker_service, fields):
    host = ModelHost([f"{_LINK}|/v/{_SNAPSHOT}|/v/{_BLOB}"])
    assert await docker_service.find_cached_model(host, _model_rental(**fields), {}) == ()
    assert host.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("free_gb", "removed"), [(1070, []), (1069, ["dphn_cache_hf_old", _WEIGHTS])])
async def test_the_model_a_rental_starts_gives_way_to_its_volume_like_any_cache(
    docker_service, monkeypatch, free_gb, removed
):
    monkeypatch.setattr(docker_service, "_get_existing_vloopback_bytes", AsyncMock(return_value=0))
    host = HostSshClient([_WEIGHTS, "dphn_cache_hf_old", "volume_pod"], free_gb=free_gb)

    await docker_service.reclaim_dphn_cache_for_rental(host, _model_rental(), {})

    assert _removed_volumes(host) == sorted(removed)


class DiskHost(HostSshClient):
    """Holds a pod volume of 6000 GB with `held_gb` written, and the containers `containers` of `docker inspect`."""

    def __init__(self, free_gb: float, held_gb: int, containers: tuple[str, ...]):
        super().__init__([], free_gb=free_gb)
        self.held_gb, self.containers = held_gb, containers

    async def run(self, command: str, *args, **kwargs):
        if "size-allocated" in command:
            return SimpleNamespace(exit_status=0, stdout=f"{6000 * 1024**3} {self.held_gb * 1024**3}\n", stderr="")
        if "SizeRw" in command:
            return SimpleNamespace(exit_status=0, stdout="\n".join(self.containers), stderr="")
        return await super().run(command, *args, **kwargs)


_EXECUTOR = "/executor e1 true always  0 "


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("free_gb", "held_gb", "containers", "flatten_gb", "ordered_gb", "limit_gb"),
    [
        (9010, 0, (), None, 3000, 3000),  # the volume, the container and 10 GB fit beside the cache
        (8510, 0, (), None, 3000, 2500),  # listed with the 490 GB cache counted as free: the container gives way
        (7510, 0, (), None, 3000, 1500),
        (7509, 0, (), None, 3000, None),  # less than half of it is left
        (2510, 6000, (), None, 3000, 2500),  # a preallocated volume has its disk already
        (8510, 0, (), 200, 3000, 2300),  # the one-layer copy of a many-layer image
        # a container still there counts whole: what it wrote it can delete and write again
        (8510, 0, (f"/pod_other c2 true no 300g {100 * 1024**3} ",), None, 3000, 2200),
        (8510, 0, ("/pod_other c2 true no  0 ",), None, 3000, None),  # a neighbour without a limit
        (9010, 0, (), None, None, None),  # no quota on the node: the pod's own writes have no bound
    ],
)
async def test_a_pod_with_the_models_files_can_fill_its_disk_beside_the_cache(
    docker_service, free_gb, held_gb, containers, flatten_gb, ordered_gb, limit_gb
):
    limit = await docker_service._disk_limit_beside_cached_model(
        DiskHost(free_gb, held_gb, (_EXECUTOR, *containers)),
        container_name="pod_x",
        parked_id=None,
        reuses_layer=False,
        local_volume="volume_x",
        storage_limit_gb=ordered_gb,
        flatten_copy=flatten_gb and flatten_gb * 1024**3,
        default_extra={},
    )

    assert limit == limit_gb


@pytest.mark.asyncio
@pytest.mark.parametrize(("reuses_layer", "limit_gb"), [(True, 2900), (False, 2500)])
async def test_a_parked_layer_is_room_only_for_the_pod_that_takes_it_over(docker_service, reuses_layer, limit_gb):
    parked = f"/pod_x__kept_1 c1 false no 3000g {400 * 1024**3} "

    limit = await docker_service._disk_limit_beside_cached_model(
        DiskHost(8510, 0, (_EXECUTOR, parked)),
        container_name="pod_x",
        parked_id="c1",
        reuses_layer=reuses_layer,
        local_volume="volume_x",
        storage_limit_gb=3000,
        flatten_copy=None,
        default_extra={},
    )

    assert limit == limit_gb


def test_a_failed_container_listing_never_reads_as_a_node_without_containers():
    command = docker_service_module._WRITABLE_LAYERS_COMMAND.replace("/usr/bin/docker", "false")

    assert subprocess.run(["sh", "-c", command]).returncode != 0


@pytest.mark.asyncio
async def test_a_pod_whose_volume_cannot_be_measured_mounts_no_model_files(docker_service):
    host = HostSshClient([], free_gb=20_000)  # a folder volume has no size: `docker volume inspect` prints none

    assert await docker_service._disk_limit_beside_cached_model(
        host,
        container_name="pod_x",
        parked_id=None,
        reuses_layer=False,
        local_volume="volume_x",
        storage_limit_gb=3000,
        flatten_copy=None,
        default_extra={},
    ) is None
