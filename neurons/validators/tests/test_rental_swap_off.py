"""A rental container runs with swap off and a renter-first OOM score."""

import pytest
from pydantic import ValidationError

from core.config import Settings
from services.rental_docker_sdk import ContainerRunSpec, _build_host_config_kwargs
from tests.test_deploy_optimizations import svc  # noqa: F401  (pytest fixture)


def test_host_config_turns_swap_off_with_one_byte_and_sets_the_oom_score():
    kwargs = _build_host_config_kwargs(
        ContainerRunSpec(image="img", name="pod_x", memory_gb=30, memory_swap_gb=30, oom_score_adj=500)
    )

    assert kwargs["mem_limit"] == "30g"
    # 1 byte, not 0: runc keeps only a non-zero swap limit on the systemd unit, where a daemon-reload cannot lift it
    assert kwargs["memswap_limit"] == 30 * 1024**3 + 1
    assert kwargs["oom_score_adj"] == 500


def test_host_config_without_swap_off_is_the_flags_of_before():
    kwargs = _build_host_config_kwargs(ContainerRunSpec(image="img", name="pod_x", memory_gb=30))

    assert kwargs["mem_limit"] == "30g"
    assert "memswap_limit" not in kwargs
    assert "oom_score_adj" not in kwargs


def test_host_config_never_sends_memory_swap_without_memory():
    kwargs = _build_host_config_kwargs(ContainerRunSpec(image="img", name="pod_x", memory_swap_gb=8))

    assert "mem_limit" not in kwargs and "memswap_limit" not in kwargs


def _run_spec(docker_service, memory_gb, cpu_count=None, command_id="", host_ram_kib=None):
    from payload_models.payloads import ContainerCreateRequest, CustomOptions
    from services.rental_docker_sdk import GpuDockerConfig

    payload = ContainerCreateRequest(
        miner_hotkey="hk",
        executor_id="ex",
        pod_id="pod",
        docker_image="img:tag",
        gpu_uuids=["g0"],
        memory_gb=memory_gb,
        command_id=command_id,
    )
    return docker_service._build_rental_container_run_spec(
        payload=payload,
        container_name="pod_test",
        custom_options=CustomOptions(),
        port_maps=[(22, 30022, 40022)],
        local_volume="volume_pod",
        local_volume_path="/root",
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=None,
        cpu_count=cpu_count,
        host_ram_kib=host_ram_kib,
    )


@pytest.mark.parametrize(
    "memory_gb, expected",
    [(30, (30, 30, 1)), (0, (None, None, None))],
)
def test_run_spec_swap_off_follows_the_memory_limit(svc, memory_gb, expected):  # noqa: F811
    run_spec = _run_spec(svc, memory_gb)

    assert (run_spec.memory_gb or None, run_spec.memory_swap_gb, run_spec.oom_score_adj) == expected


@pytest.mark.parametrize("page_kib", [4, 64])
@pytest.mark.parametrize("host_gib, memory_gb", [(32, 24), (62.3, 54), (64, 56), (1024, 921), (64, 7)])
def test_a_renter_scores_below_a_storage_helper_and_above_the_host(svc, host_gib, memory_gb, page_kib):  # noqa: F811
    host_ram_kib = int(host_gib * 1024 * 1024)
    run_spec = _run_spec(svc, memory_gb, host_ram_kib=host_ram_kib)

    # the kernel's oom_badness: adj * (total pages // 1000) + the process's own pages
    point = host_ram_kib // page_kib // 1000
    adj_pages, limit_pages = run_spec.oom_score_adj * point, run_spec.memory_gb * 1024 * 1024 // page_kib
    host_process_of_4_gib = 4 * 1024 * 1024 // page_kib
    assert run_spec.memory_gb == memory_gb
    assert host_process_of_4_gib < adj_pages
    assert adj_pages + limit_pages <= 1000 * point


def test_two_pods_of_one_host_get_the_same_oom_score(svc):  # noqa: F811
    assert len({_run_spec(svc, memory_gb, host_ram_kib=64 << 20).oom_score_adj for memory_gb in (49, 7)}) == 1


def test_run_spec_labels_the_container_with_its_pod_id_and_create(svc):  # noqa: F811
    """DAH-5117: the stale cleanup reaps only containers carrying the pod label. DAH-6531: the node-left delete removes
    only the container its create command id made."""
    from services.const import LIUM_CREATE_COMMAND_LABEL, LIUM_POD_ID_LABEL

    assert _run_spec(svc, 30, command_id="cmd-1").labels == {LIUM_POD_ID_LABEL: "pod", LIUM_CREATE_COMMAND_LABEL: "cmd-1"}


@pytest.mark.parametrize("value", ["0", "-1", "1001"])
def test_an_oom_score_outside_1_to_1000_fails_startup(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("RENTAL_CONTAINER_OOM_SCORE_ADJ", value)

    with pytest.raises(ValidationError, match="RENTAL_CONTAINER_OOM_SCORE_ADJ"):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["1", "1000"])
def test_an_oom_score_at_the_bounds_is_accepted(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("RENTAL_CONTAINER_OOM_SCORE_ADJ", value)

    assert Settings(_env_file=None).RENTAL_CONTAINER_OOM_SCORE_ADJ == int(value)
