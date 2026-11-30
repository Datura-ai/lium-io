from types import SimpleNamespace

import pytest
from docker.errors import APIError, NotFound

from services.rental_docker_sdk import (
    RENTAL_NETWORK_ICC_OPTION,
    RENTAL_NETWORK_NAME,
    RentalDockerOperationError,
    RentalDockerSdkClient,
    parse_host_ipv4_networks,
)
from services.task.checks.rental_egress_guard import read_host_ipv4_networks

POD = "lium-rentals-pod_a"
EXHAUSTED = APIError('400 Client Error: Bad Request ("all predefined address pools have been fully subnetted")')


class ExhaustedApi:
    def __init__(self, *, taken_by_race=()):
        self.networks_by_name = {
            RENTAL_NETWORK_NAME: {
                "Id": "template",
                "Driver": "bridge",
                "Options": {RENTAL_NETWORK_ICC_OPTION: "false"},
                "IPAM": {"Config": [{"Subnet": "10.200.0.0/28"}]},
            }
        }
        self.taken_by_race = set(taken_by_race)
        self.creates = []

    def inspect_network(self, name):
        if name not in self.networks_by_name:
            raise NotFound(f"network {name} not found")
        return self.networks_by_name[name]

    def networks(self):
        return list(self.networks_by_name.values())

    def create_network(self, name, **kwargs):
        ipam = kwargs.get("ipam")
        subnet = ipam["Config"][0]["Subnet"] if ipam else None
        self.creates.append(subnet)
        if subnet is None:
            raise EXHAUSTED
        if subnet in self.taken_by_race:
            raise APIError("invalid pool request: Pool overlaps with other one on this address space")
        self.networks_by_name[name] = {
            "Id": f"id-{name}",
            "Driver": "bridge",
            "Options": kwargs["options"],
            "Labels": kwargs["labels"],
            "IPAM": {"Config": [{"Subnet": subnet}]},
        }
        return {"Id": f"id-{name}"}


@pytest.mark.asyncio
async def test_pod_bridge_gets_the_first_free_28_when_docker_pools_are_used_up():
    api = ExhaustedApi()

    network_id = await RentalDockerSdkClient(api).ensure_network(POD, ["10.200.0.16/28", "192.168.1.0/24"])

    assert network_id == f"id-{POD}"
    assert api.creates == [None, "10.200.0.32/28"]
    assert api.networks_by_name[POD]["Options"][RENTAL_NETWORK_ICC_OPTION] == "false"
    assert api.networks_by_name[POD]["Labels"]["io.lium.network"] == "pod"


@pytest.mark.asyncio
async def test_pod_bridge_skips_a_subnet_a_concurrent_create_took():
    api = ExhaustedApi(taken_by_race={"10.200.0.16/28"})

    await RentalDockerSdkClient(api).ensure_network(POD, [])

    assert api.creates == [None, "10.200.0.16/28", "10.200.0.32/28"]


@pytest.mark.asyncio
async def test_pod_bridge_is_refused_when_host_routes_are_unknown():
    api = ExhaustedApi()

    with pytest.raises(RentalDockerOperationError, match="fully subnetted"):
        await RentalDockerSdkClient(api).ensure_network(POD, None)

    assert api.creates == [None]


def test_host_routes_parse_every_table_and_skip_default():
    output = (
        "default via 10.0.0.1 dev eth0\n"
        "10.200.0.0/16 dev eth1 proto kernel scope link src 10.200.3.4\n"
        "local 10.0.0.5 dev eth0 table local proto kernel scope host src 10.0.0.5\n"
        "broadcast 10.0.0.255 dev eth0 table local proto kernel scope link src 10.0.0.5\n"
        "unreachable 10.201.0.0/16\n"
    )

    assert parse_host_ipv4_networks(output) == [
        "10.200.0.0/16",
        "10.0.0.5/32",
        "10.0.0.255/32",
        "10.201.0.0/16",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_status, expected", [(0, ["10.200.0.0/16"]), (1, None)])
async def test_host_routes_are_read_in_the_hosts_network_namespace(exit_status, expected):
    commands = []

    class Ssh:
        async def run(self, command, check):
            commands.append(command)
            return SimpleNamespace(exit_status=exit_status, stdout="10.200.0.0/16 dev eth1 scope link\n")

    assert await read_host_ipv4_networks(Ssh()) == expected
    assert "nsenter -t 1 -m -n -r --" in commands[0] and "$HOST_NS ip -4 route show table all" in commands[0]
