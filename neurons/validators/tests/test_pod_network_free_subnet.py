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
from services.task.checks.rental_egress_guard import InventoryUnknown, read_host_ipv4_networks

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
            self.taken_by_race.discard(subnet)
            self.networks_by_name[f"rival-{subnet}"] = {"IPAM": {"Config": [{"Subnet": subnet}]}}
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
        "nameserver 10.200.0.2\n"
        "nameserver 127.0.0.53\n"
        "nameserver fd00::1\n"
    )

    assert parse_host_ipv4_networks(output) == [
        "10.0.0.1/32",
        "10.200.0.0/16",
        "10.0.0.5/32",
        "10.0.0.255/32",
        "10.201.0.0/16",
        "10.200.0.2/32",
        "127.0.0.53/32",
        "fd00::1/128",
    ]


@pytest.mark.asyncio
async def test_host_routes_are_read_in_the_hosts_network_namespace():
    commands = []

    class Ssh:
        async def run(self, command, check):
            commands.append(command)
            return SimpleNamespace(exit_status=0, stdout="10.200.0.0/16 dev eth1 scope link\n", stderr="")

    assert await read_host_ipv4_networks(Ssh()) == ["10.200.0.0/16"]
    assert "nsenter -t 1 -m -n -r --" in commands[0] and "$HOST_NS ip -4 route show table all" in commands[0]
    assert "$HOST_NS cat /etc/resolv.conf" in commands[0]


@pytest.mark.asyncio
async def test_pod_bridge_lists_networks_again_after_losing_a_subnet():
    api = ExhaustedApi()
    original = api.create_network

    def create_while_another_takes_a_24(name, **kwargs):
        if kwargs.get("ipam") and "rival" not in api.networks_by_name:
            api.networks_by_name["rival"] = {"IPAM": {"Config": [{"Subnet": "10.200.0.0/24"}]}}
            raise APIError("invalid pool request: Pool overlaps with other one on this address space")
        return original(name, **kwargs)

    api.create_network = create_while_another_takes_a_24

    await RentalDockerSdkClient(api).ensure_network(POD, [])

    assert api.networks_by_name[POD]["IPAM"]["Config"] == [{"Subnet": "10.200.1.0/28"}]


@pytest.mark.asyncio
async def test_unread_host_routes_refuse_with_the_helpers_error():
    class Ssh:
        async def run(self, command, check):
            return SimpleNamespace(exit_status=127, stdout="", stderr="ip: not found")

    with pytest.raises(InventoryUnknown, match="host routes not read: .*ip: not found"):
        await read_host_ipv4_networks(Ssh())


@pytest.mark.asyncio
async def test_a_host_route_over_the_first_range_moves_the_bridge_to_the_next_rare_16():
    api = ExhaustedApi()

    await RentalDockerSdkClient(api).ensure_network(POD, ["10.200.0.0/16", "10.0.0.0/16"])

    assert api.networks_by_name[POD]["IPAM"]["Config"] == [{"Subnet": "10.201.0.0/28"}]


@pytest.mark.asyncio
async def test_no_free_28_in_the_fallback_space_names_the_widest_routes():
    api = ExhaustedApi()

    with pytest.raises(RentalDockerOperationError, match=r"no /28 of 10\.200\.0\.0/13 is free.*widest: 10\.0\.0\.0/8"):
        await RentalDockerSdkClient(api).ensure_network(POD, ["10.0.0.0/8"])


@pytest.mark.asyncio
async def test_an_onlink_gateway_is_never_inside_the_bridge():
    api = ExhaustedApi()
    routes = parse_host_ipv4_networks("default via 10.201.0.1 dev eth0 onlink\n10.200.0.0/16 dev eth1\n")

    await RentalDockerSdkClient(api).ensure_network(POD, routes)

    assert api.networks_by_name[POD]["IPAM"]["Config"] == [{"Subnet": "10.201.0.16/28"}]


@pytest.mark.asyncio
async def test_a_full_tunnel_vpns_split_default_route_leaves_the_fallback_range_free():
    api = ExhaustedApi()
    routes = parse_host_ipv4_networks(
        "0.0.0.0/1 via 10.8.0.1 dev tun0\n128.0.0.0/1 via 10.8.0.1 dev tun0\n10.8.0.0/24 dev tun0\n"
    )

    await RentalDockerSdkClient(api).ensure_network(POD, routes)

    assert "0.0.0.0/1" not in routes and "128.0.0.0/1" not in routes
    assert api.networks_by_name[POD]["IPAM"]["Config"] == [{"Subnet": "10.200.0.16/28"}]


def test_a_blackhole_half_of_the_space_is_still_avoided():
    assert parse_host_ipv4_networks("blackhole 0.0.0.0/1\n0.0.0.0/1 dev tun0\n") == ["0.0.0.0/1"]
