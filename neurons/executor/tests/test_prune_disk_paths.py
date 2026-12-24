"""The low-disk image prune measures every filesystem the image store can sit on."""

from collections import namedtuple
from unittest.mock import MagicMock

from services import cache_template_service as cts

Usage = namedtuple("Usage", "free percent")
ROOMY = Usage(free=500 * 1024**3, percent=10)
FULL = Usage(free=1024**3, percent=99)
SNAPSHOTTER = [["driver-type", "io.containerd.snapshotter.v1"]]


def _client(driver_status):
    client = MagicMock()
    client.info.return_value = {"DockerRootDir": "/data/docker", "DriverStatus": driver_status}
    client.containers.list.return_value = []
    image = MagicMock(id="sha256:old", tags=["old:1"])
    client.images.list.return_value = [image]
    return client


def _run(monkeypatch, tmp_path, driver_status, config=None, full_dir="var/lib/containerd", files=None, remove_ok=True):
    for d in ("data/docker", "var/lib/containerd", "nvme/containerd", "etc/containerd"):
        (tmp_path / d).mkdir(parents=True)
    if config is not None:
        (tmp_path / "etc/containerd/config.toml").write_text(config)
    for name, text in (files or {}).items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    full = str(tmp_path / full_dir)
    monkeypatch.setattr(cts, "HOST_ROOT", str(tmp_path))
    monkeypatch.setattr(cts.psutil, "disk_usage", lambda p: FULL if p == full else ROOMY)
    monkeypatch.setattr(cts, "rental_activity", lambda c: None)
    monkeypatch.setattr(cts, "_remove_ref", lambda c, ref: remove_ok)
    return cts._prune_unused_images_when_disk_low(_client(driver_status), set())


def test_full_containerd_store_prunes_though_data_root_is_roomy(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER) == 1


def test_containerd_root_moved_in_config_is_measured(monkeypatch, tmp_path):
    config = 'version = 3\n# root = "/ignored"\nroot = "/nvme/containerd"\n[plugins]\nroot = "/not/top"\n'
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, config, full_dir="nvme/containerd") == 1


def test_containerd_root_not_measured_without_the_containerd_store(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, [["Backing Filesystem", "extfs"]]) == 0


def test_containerd_root_set_in_a_glob_import_is_measured(monkeypatch, tmp_path):
    config = 'version = 3\nimports = [\n  "/etc/containerd/conf.d/*.toml",\n]\n[plugins]\n'
    files = {"etc/containerd/conf.d/10-root.toml": 'root = "/nvme/containerd"\n'}
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, config, "nvme/containerd", files) == 1


def test_containerd_root_set_in_a_bracket_glob_import_is_measured(monkeypatch, tmp_path):
    config = 'imports = ["/etc/containerd/conf.d/[0-9]*.toml"]\n'
    files = {"etc/containerd/conf.d/10-storage.toml": 'root = "/nvme/containerd"\n'}
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, config, "nvme/containerd", files) == 1


def test_containerd_root_set_in_a_commented_multiline_import_is_measured(monkeypatch, tmp_path):
    config = "imports = [\n  # the provider's drop-ins ] go here\n  '/etc/containerd/conf.d/[0-9]*.toml', # \"x\"\n]\n"
    files = {"etc/containerd/conf.d/10-storage.toml": 'root = "/nvme/containerd"\n'}
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, config, "nvme/containerd", files) == 1


def test_containerd_root_set_in_a_relative_nested_import_is_measured(monkeypatch, tmp_path):
    config = 'imports = ["extra.toml"]\n'
    files = {
        "etc/containerd/extra.toml": "imports = ['/etc/containerd/more.toml']\n",
        "etc/containerd/more.toml": 'root = "/nvme/containerd"\n',
    }
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, config, "nvme/containerd", files) == 1


def test_full_disk_with_nothing_removable_is_reported(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(cts.logger, "warning", warnings.append)
    assert _run(monkeypatch, tmp_path, SNAPSHOTTER, remove_ok=False) == 0
    assert len(warnings) == 1 and "var/lib/containerd" in warnings[0] and "stays full" in warnings[0]


def _default_switch(monkeypatch, tmp_path, present_tags):
    """A low disk while the default moved back from :lium5 to :lium1; returns the refs removed."""
    (tmp_path / "data/docker").mkdir(parents=True)
    removed = []
    monkeypatch.setattr(cts, "HOST_ROOT", str(tmp_path))
    monkeypatch.setattr(cts.psutil, "disk_usage", lambda p: FULL)
    monkeypatch.setattr(cts, "rental_activity", lambda c: None)
    monkeypatch.setattr(cts, "_remove_ref", lambda c, ref: removed.append(ref) or True)
    client = _client([])
    client.images.list.return_value = [MagicMock(id=f"sha256:{t}", tags=[t]) for t in present_tags]
    cts._prune_unused_images_when_disk_low(client, {"daturaai/pytorch:lium1"}, {"daturaai/pytorch:lium1"})
    return removed


def test_low_disk_keeps_the_previous_default_until_the_new_one_is_pulled(monkeypatch, tmp_path):
    # a switch back often shares every layer: removing :lium5 first forces a full re-download
    assert _default_switch(monkeypatch, tmp_path, ["daturaai/pytorch:lium5", "other:1"]) == ["other:1"]


def test_low_disk_removes_the_previous_default_once_the_new_one_is_here(monkeypatch, tmp_path):
    tags = ["daturaai/pytorch:lium5", "daturaai/pytorch:lium1"]
    assert _default_switch(monkeypatch, tmp_path, tags) == ["daturaai/pytorch:lium5"]


def _ensure(monkeypatch, frees, docker_root=None, busy=None, pull_error=None, old_tags=("lium5",), old_size=100 * 1024**3, shared_size=0, df=None):
    """Run the default-image refresh for :lium1 with :lium5 cached; returns its removals and pulls in order.
    ``frees``: what each free-space read answers, in order ("/" first, then ``docker_root`` when given).
    ``busy``: what the idle check answers, or a callable that answers it.
    ``df``: what ``docker system df`` answers in place of the image list, or the error it raises."""
    import asyncio

    steps = []
    free = iter(frees)
    monkeypatch.setattr(cts.psutil, "disk_usage", lambda p: Usage(free=next(free), percent=50))
    monkeypatch.setattr(cts, "rental_activity", busy if callable(busy) else lambda c: busy)

    async def cleanup(client, repo, keep_tag, keep_tags=frozenset()):
        steps.append(f"cleanup keeping {keep_tag}")

    def pull(c, repo, tag):
        steps.append(f"pull {tag}")
        if pull_error:
            raise cts.PullStreamError(pull_error)
        return MagicMock()

    monkeypatch.setattr(cts, "_cleanup_old_tags", cleanup)
    monkeypatch.setattr(cts, "_pull", pull)
    client = MagicMock()
    client.info.return_value = {"DockerRootDir": docker_root}
    client.images.get.side_effect = cts.docker.errors.ImageNotFound("no")
    client.df.return_value = {"Images": [
        {"RepoTags": [f"daturaai/pytorch:{tag}"], "Size": old_size, "SharedSize": shared_size, "Containers": 0}
        for tag in old_tags
    ]}
    if df is not None:
        client.df.side_effect = df if isinstance(df, Exception) else None
        client.df.return_value = df
    client.images.list.return_value = [
        MagicMock(tags=[f"daturaai/pytorch:{tag}"], attrs={"Size": old_size}) for tag in old_tags
    ]
    client.images.remove.side_effect = lambda tag: steps.append(f"remove {tag}")
    data = {"docker_image": "daturaai/pytorch", "docker_image_tag": "lium1",
            "docker_image_size": 10 * 1024**3, "docker_image_digest": "sha256:aaa"}
    try:
        asyncio.run(cts._ensure_template(client, data))
    except cts.PullStreamError:
        steps.append("raised")
    return steps


ROOMY_FREE, SHORT_FREE = 500 * 1024**3, 5 * 1024**3
REMOVE_OLD = "remove daturaai/pytorch:lium5"


def test_the_previous_default_goes_after_the_pull_when_both_fit(monkeypatch):
    assert _ensure(monkeypatch, [ROOMY_FREE]) == ["pull sha256:aaa", "cleanup keeping lium1"]


def test_the_previous_default_goes_first_only_when_the_new_one_cannot_fit_beside_it(monkeypatch):
    steps = _ensure(monkeypatch, [SHORT_FREE, ROOMY_FREE])
    assert steps == [REMOVE_OLD, "pull sha256:aaa", "cleanup keeping lium1"]


def test_a_full_docker_data_root_beside_a_roomy_root_sends_the_previous_default_first(monkeypatch, tmp_path):
    # "/" has room both times; Docker's own disk has none until the previous default goes
    steps = _ensure(monkeypatch, [ROOMY_FREE, SHORT_FREE, ROOMY_FREE, ROOMY_FREE], str(tmp_path))
    assert steps == [REMOVE_OLD, "pull sha256:aaa", "cleanup keeping lium1"]


def test_a_short_docker_data_root_alone_never_skips_the_pull(monkeypatch, tmp_path):
    # "/" has room, as the gate has always read; the old default is too small to help, so it stays
    steps = _ensure(monkeypatch, [ROOMY_FREE, SHORT_FREE], str(tmp_path), old_size=1024**3)
    assert steps == ["pull sha256:aaa", "cleanup keeping lium1"]


def test_a_pull_out_of_space_removes_the_previous_default_for_the_next_try(monkeypatch):
    steps = _ensure(monkeypatch, [ROOMY_FREE], pull_error="write /var/lib/docker/x: no space left on device")
    assert steps == ["pull sha256:aaa", REMOVE_OLD, "raised"]


def test_a_busy_node_keeps_the_previous_default_and_skips_a_pull_that_cannot_fit(monkeypatch):
    # a rental being created may have just found :lium5 locally
    assert _ensure(monkeypatch, [SHORT_FREE], busy="rental container lium-x") == []


def test_the_previous_default_stays_when_its_removal_would_not_make_the_pull_fit(monkeypatch):
    # 5 GiB free + 1 GiB freed < 30 GiB needed: removing it would leave the node with neither image
    assert _ensure(monkeypatch, [SHORT_FREE], old_size=1024**3) == []


def test_two_previous_defaults_that_share_their_layers_go_when_the_pull_cannot_fit(monkeypatch):
    # df counts the layers the two share as freed by neither; removing both frees them
    steps = _ensure(monkeypatch, [SHORT_FREE, ROOMY_FREE], old_tags=("lium5", "lium4"),
                    old_size=20 * 1024**3, shared_size=19 * 1024**3)
    assert steps == [REMOVE_OLD, "remove daturaai/pytorch:lium4", "pull sha256:aaa", "cleanup keeping lium1"]


def test_one_previous_default_that_shares_its_layers_with_another_image_stays(monkeypatch):
    assert _ensure(monkeypatch, [SHORT_FREE], shared_size=99 * 1024**3) == []


def test_a_failed_docker_df_still_sends_the_previous_default_first(monkeypatch):
    steps = _ensure(monkeypatch, [SHORT_FREE, ROOMY_FREE], df=TimeoutError("read timed out"))
    assert steps == [REMOVE_OLD, "pull sha256:aaa", "cleanup keeping lium1"]


def test_a_docker_df_without_an_image_list_still_sends_the_previous_default_first(monkeypatch):
    steps = _ensure(monkeypatch, [SHORT_FREE, ROOMY_FREE], df={"ImageUsage": {}})
    assert steps == [REMOVE_OLD, "pull sha256:aaa", "cleanup keeping lium1"]


def test_a_pull_out_of_space_keeps_a_previous_default_smaller_than_the_new_one(monkeypatch):
    steps = _ensure(monkeypatch, [ROOMY_FREE], pull_error="no space left on device", old_size=1024**3)
    assert steps == ["pull sha256:aaa", "raised"]


def test_a_pull_that_fails_for_another_reason_keeps_the_previous_default(monkeypatch):
    steps = _ensure(monkeypatch, [ROOMY_FREE], pull_error="toomanyrequests: rate limit")
    assert steps == ["pull sha256:aaa", "raised"]


def test_a_rental_that_starts_between_two_removals_keeps_the_rest(monkeypatch):
    answers = iter([None, "rental container pod_x"])
    steps = _ensure(monkeypatch, [SHORT_FREE, SHORT_FREE], busy=lambda c: next(answers), old_tags=("lium5", "lium4"))
    assert steps == [REMOVE_OLD]


def test_a_failed_idle_check_does_not_hide_the_pull_error(monkeypatch):
    def broken(client):
        raise RuntimeError("docker down")

    steps = _ensure(monkeypatch, [ROOMY_FREE], busy=broken, pull_error="no space left on device")
    assert steps == ["pull sha256:aaa", "raised"]
