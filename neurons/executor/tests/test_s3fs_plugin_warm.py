"""DAH-6697: the node keeps one disabled copy of the pinned s3fs plugin, the files every Volume's instance is made from."""

import docker
import pytest

from services import s3fs_plugin_warm as warm

# conftest stands docker in with a MagicMock; the lookup needs a real exception class, as test_pre_pull_service does
if not isinstance(docker.errors.NotFound, type):
    docker.errors.NotFound = type("NotFound", (Exception,), {})


class FakePlugin:
    def __init__(self, plugins, diff_id=warm.PINNED_DIFF_ID, enabled=False):
        self.plugins = plugins
        self.enabled = enabled
        self.attrs = {"Config": {"rootfs": {"type": "layers", "diff_ids": [diff_id]}}}

    def remove(self, force=False):
        assert force
        self.plugins.removed.append(self)
        self.plugins.current = None


class FakePlugins:
    def __init__(self, installed_diff_id=warm.PINNED_DIFF_ID):
        self.current = None
        self.removed = []
        self.installs = []
        self.installed_diff_id = installed_diff_id

    def get(self, name):
        assert name == warm.TEMPLATE_ALIAS
        if self.current is None:
            raise docker.errors.NotFound("no such plugin")
        return self.current

    def install(self, remote_name, local_name):
        self.installs.append((remote_name, local_name))
        self.current = FakePlugin(self, self.installed_diff_id)
        return self.current


class FakeClient:
    def __init__(self, plugins):
        self.plugins = plugins


def test_an_unwarmed_node_installs_the_plugin_disabled_under_the_template_alias():
    plugins = FakePlugins()

    assert warm.warm_s3fs_plugin(FakeClient(plugins)) == "installed"
    assert plugins.installs == [(warm.PLUGIN_IMAGE, warm.TEMPLATE_ALIAS)]
    assert not plugins.current.enabled


def test_a_warm_node_makes_no_registry_call():
    plugins = FakePlugins()
    plugins.current = FakePlugin(plugins)

    assert warm.warm_s3fs_plugin(FakeClient(plugins)) == "already warm"
    assert plugins.installs == [] and plugins.removed == []


@pytest.mark.parametrize(
    "kwargs", [{"diff_id": "sha256:" + "0" * 64}, {"enabled": True}], ids=["other_build", "enabled_by_hand"]
)
def test_a_copy_that_is_not_the_pinned_disabled_build_is_replaced(kwargs):
    plugins = FakePlugins()
    stale = FakePlugin(plugins, **kwargs)
    plugins.current = stale

    assert warm.warm_s3fs_plugin(FakeClient(plugins)) == "installed"
    assert plugins.removed == [stale] and len(plugins.installs) == 1


def test_an_install_of_another_build_is_removed_and_reported():
    plugins = FakePlugins(installed_diff_id="sha256:" + "0" * 64)

    with pytest.raises(RuntimeError, match="not the pinned build"):
        warm.warm_s3fs_plugin(FakeClient(plugins))
    assert plugins.current is None


def test_the_names_match_the_validator_copy():
    # the validator reads the copy by these; a mismatch silently sends every rental back to the registry
    import pathlib
    import re

    source = (pathlib.Path(__file__).parents[2] / "validators/src/services/s3fs_plugin_copy.py").read_text()
    assert re.search(r'S3FS_PLUGIN_TEMPLATE_ALIAS = "([^"]+)"', source).group(1) == warm.TEMPLATE_ALIAS
    assert re.search(r'S3FS_PLUGIN_DIFF_ID = "([^"]+)"', source).group(1) == warm.PINNED_DIFF_ID
    rent_path = (pathlib.Path(__file__).parents[2] / "validators/src/services/docker_service.py").read_text()
    assert re.search(r'S3FS_PLUGIN_IMAGE = "([^"]+)"', rent_path).group(1) == warm.PLUGIN_IMAGE
