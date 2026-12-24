"""A stopped pod still on the default bridge is moved onto the rental network when it is started again."""

import json

import pytest
from docker.errors import NotFound
from services.rental_docker_sdk import (
    RENTAL_NETWORK_ICC_OPTION,
    RENTAL_NETWORK_NAME,
    RentalDockerSdkClient,
    RentalPodBridgeGone,
)


class FakeApi:
    def __init__(self, *, running=False, networks=("bridge",), mode="default", rental_network_exists=True):
        self.events = []
        self.connect_requests = []
        self.container = {
            "State": {"Running": running, "Restarting": False},
            "HostConfig": {"NetworkMode": mode},
            "NetworkSettings": {"Networks": {name: {} for name in networks}},
        }
        self.networks = {}
        if rental_network_exists:
            self.networks[RENTAL_NETWORK_NAME] = {"Driver": "bridge", "Options": {RENTAL_NETWORK_ICC_OPTION: "false"}}

    def inspect_container(self, name):
        self.events.append(("inspect_container", name))
        return self.container

    def inspect_network(self, name):
        self.events.append(("inspect_network", name))
        if name not in self.networks:
            raise NotFound(f"network {name} not found")
        return self.networks[name]

    def create_network(self, name, **kwargs):
        self.events.append(("create_network", name))
        self.networks[name] = {"Id": f"id-{name}", "Driver": kwargs["driver"], "Options": kwargs["options"]}

    def disconnect_container_from_network(self, container, network):
        self.events.append(("disconnect", container, network))

    def connect_container_to_network(self, container, network):
        self.events.append(("connect", container, network))

    # docker-py's low-level request path, as a pod's own bridge is connected by ID with EndpointConfig.NetworkID
    def _url(self, path, *args):
        return path.format(*args)

    def _post_json(self, url, data=None):
        self.connect_requests.append(json.loads(json.dumps(data)))  # what goes on the wire
        self.events.append(("connect", data["Container"], url.split("/")[2]))

    def _raise_for_status(self, response):
        return None

    def start(self, container):
        self.events.append(("start", container))


# DAH-6737: each rental has a bridge of its own; no two tenants share a link
OWN = "lium-rentals-pod_a"


class _Networks(dict):
    """FakeApi's name -> network map that also answers docker's `networks(filters=...)` list call."""

    def __init__(self, known, listing):
        super().__init__(known)
        self.listing = listing

    def __call__(self, filters=None):
        assert filters == {"label": "io.lium.network=pod"}
        return self.listing


class PerPodApi(FakeApi):
    def __init__(self, *, template_options=None, containers=(), pod_networks=(), **kwargs):
        super().__init__(**kwargs)
        if template_options is not None:
            self.networks[RENTAL_NETWORK_NAME]["Options"] = template_options
        self.listed = list(containers)
        self.networks = _Networks(self.networks, list(pod_networks))
        self.removed = []

    def create_network(self, name, **kwargs):
        super().create_network(name, **kwargs)
        self.networks[name]["Labels"] = kwargs["labels"]

    def containers(self, all=False):
        assert all is True  # a stopped pod still owns its bridge
        return self.listed

    def remove_network(self, net_id):
        self.removed.append(net_id)


@pytest.mark.parametrize("bridge", ["gone", "made_again"])
@pytest.mark.parametrize("mode", [RENTAL_NETWORK_NAME, "default"])
@pytest.mark.asyncio
async def test_start_never_makes_or_uses_a_pod_bridge_other_than_the_guarded_one(bridge, mode):
    # DAH-6737 review (F-28, finding 6): the bridge is removed after its egress drop, and maybe made again under the
    # same name with no drop on it; the start is refused, nothing is created, moved or started
    api = PerPodApi(networks=(RENTAL_NETWORK_NAME,), mode=mode)
    client = RentalDockerSdkClient(api)
    guarded = await client.ensure_network(OWN)
    del api.networks[OWN]
    if bridge == "made_again":
        api.networks[OWN] = {"Id": "id-other", "Driver": "bridge", "Options": {RENTAL_NETWORK_ICC_OPTION: "false"}}
    api.events.clear()

    with pytest.raises(RentalPodBridgeGone):
        await client.start(container_name="pod_a", network=OWN, network_id=guarded)

    assert not [e for e in api.events if e[0] in ("create_network", "disconnect", "connect", "start")]
