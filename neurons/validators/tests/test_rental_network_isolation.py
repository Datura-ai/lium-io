"""DAH-3199 / DAH-6737: every rental container runs on an ICC-off bridge of its own, not on docker0.

The daemon's default bridge lets every container on it reach every other one, and a pod holds
NET_ADMIN, so two rentals on a split host could otherwise open connections to each other's
unpublished ports. The validator builds the run spec, so the property is pinned here:
`_build_rental_container_run_spec` names the network for an ordinary rental, a sysbox rental and a
cluster node alike; the CVM quote broker, which talks over unix sockets only, stays where it was.
"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import services.docker_service as docker_service_module
from payload_models.payloads import ClusterMembership, ContainerCreateRequest, CustomOptions
from services.docker_service import DockerService
from services.rental_docker_sdk import GpuDockerConfig, rental_network_for


@pytest.fixture
def docker_service() -> DockerService:
    # _build_rental_container_run_spec is pure (no I/O), so mocked dependencies suffice.
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(),
        attestation_service=Mock(),
        rental_docker_client_factory=Mock(),
    )


def _payload(
    *, is_sysbox: bool = False, whole_host: bool | None = None, cluster_membership: ClusterMembership | None = None
) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="hk",
        executor_id="ex",
        pod_id="pod",
        docker_image="img:tag",
        gpu_uuids=["g0"],
        is_sysbox=is_sysbox,
        whole_host=whole_host,
        cluster_membership=cluster_membership,
    )


def _run_spec(docker_service: DockerService, payload: ContainerCreateRequest):
    return docker_service._build_rental_container_run_spec(
        payload=payload,
        container_name="pod_test",
        custom_options=CustomOptions(),
        # (docker_port, internal_port, external_port) as the backend sends them; the host publishes internal_port
        port_maps=[(22, 30022, 40022)],
        local_volume="volume_pod",
        local_volume_path="/root",
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=None,
        cpu_count=None,
    )


@pytest.mark.parametrize("is_sysbox", [False, True], ids=["runc", "sysbox"])
def test_a_rental_joins_the_isolated_network(docker_service, is_sysbox) -> None:
    run_spec = _run_spec(docker_service, _payload(is_sysbox=is_sysbox))

    assert run_spec.network == rental_network_for("pod_test") == "lium-rentals-pod_test"
    # what the pod needs from docker0 it keeps on the new bridge: its published ports and NET_ADMIN
    assert [(port.container_port, port.host_port) for port in run_spec.ports] == [(22, 30022)]
    assert "NET_ADMIN" in run_spec.cap_add


@pytest.mark.parametrize(
    ("is_sysbox", "whole_host", "is_ours"),
    [(True, True, True), (True, False, False), (True, None, False), (False, True, False)],
)
def test_only_a_sysbox_pod_that_takes_the_whole_node_gets_our_seccomp_profile(
    docker_service, is_sysbox, whole_host, is_ours
) -> None:
    run_spec = _run_spec(docker_service, _payload(is_sysbox=is_sysbox, whole_host=whole_host))

    assert (run_spec.seccomp_profile is not None) is is_ours


def test_a_sysbox_pod_gets_dockers_seccomp_profile_plus_the_two_numa_policy_calls(docker_service) -> None:
    profile = json.loads(_run_spec(docker_service, _payload(is_sysbox=True, whole_host=True)).seccomp_profile)

    docker_default = json.loads(
        (Path(docker_service_module.__file__).parent / "assets" / "docker_default_seccomp.json").read_text()
    )
    assert profile["syscalls"].pop() == {"names": ["get_mempolicy", "set_mempolicy"], "action": "SCMP_ACT_ALLOW"}
    assert profile == docker_default
    assert profile["defaultAction"] == "SCMP_ACT_ERRNO"


def test_a_sysbox_pod_keeps_docker_29_4_2_socketcall_restriction(docker_service) -> None:
    profile = json.loads(_run_spec(docker_service, _payload(is_sysbox=True, whole_host=True)).seccomp_profile)

    assert profile["defaultAction"] == "SCMP_ACT_ERRNO"
    for rule in profile["syscalls"]:
        if rule["action"] == "SCMP_ACT_ALLOW":
            assert "socketcall" not in rule["names"]
