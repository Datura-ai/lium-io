from collections.abc import Callable

import pytest
from neurons.validators.src.services.task.checks.gpu_model_valid import (
    GpuModelValidCheck,
)
from neurons.validators.src.services.task.messages import GpuModelMessages as Msg
from neurons.validators.src.services.task.pipeline import CheckResult, Context
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)

from tests.helpers import (
    build_context_config,
    build_services,
    build_state,
    default_executor,
)


@pytest.mark.parametrize(
    "gpu_model_rates,state_kwargs,expected_pass,expected_reason",
    [
        (None, {"specs": {}, "gpu_count": 1, "gpu_details": [{"name": "NVIDIA RTX 3090"}]}, False, Msg.POLICY_MISSING.reason),
        (
            {"NVIDIA RTX 3090": 0.05},
            {"specs": {"gpu": {"count": 1, "details": [{"name": "Unsupported"}]}}, "gpu_count": 1, "gpu_details": [{"name": "Unsupported"}]},
            False,
            Msg.MODEL_UNSUPPORTED.reason,
        ),
        (
            {None: 1.0, "NVIDIA RTX 3090": 0.05},
            {"specs": {"gpu": {"count": 0, "details": []}}, "gpu_count": 0, "gpu_details": []},
            False,
            Msg.COUNT_ZERO.reason,
        ),
        (
            {"NVIDIA RTX 3090": 0.05},
            {"specs": {"gpu": {"count": 2, "details": [{"name": "NVIDIA RTX 3090"}]}}, "gpu_count": 2, "gpu_details": [{"name": "NVIDIA RTX 3090"}]},
            False,
            Msg.DETAILS_MISMATCH.reason,
        ),
        (
            {"NVIDIA RTX 3090": 0.05},
            {"specs": {"gpu": {"count": 1, "details": [{"name": "NVIDIA RTX 3090"}]}}, "gpu_count": 1, "gpu_details": [{"name": "NVIDIA RTX 3090"}]},
            True,
            Msg.MODEL_OK.reason,
        ),
        (
            {"NVIDIA GeForce RTX 3080": 0.0},
            {
                "specs": {"gpu": {"count": 1, "details": [{"name": "NVIDIA GeForce RTX 3080"}]}},
                "gpu_count": 1,
                "gpu_details": [{"name": "NVIDIA GeForce RTX 3080"}],
            },
            True,
            Msg.MODEL_OK.reason,
        ),
    ],
)
@pytest.mark.asyncio
async def test_gpu_model_valid_check(gpu_model_rates, state_kwargs, expected_pass, expected_reason, context_factory):
    services = build_services()
    config = build_context_config(gpu_model_rates=gpu_model_rates)
    state = build_state(**state_kwargs)

    ctx = context_factory(services=services, config=config, state=state)

    result = await GpuModelValidCheck().run(ctx)

    assert result.passed is expected_pass
    assert result.event.reason_code == expected_reason
    # only the short detail list clears the verified job (DAH-3519); the other refusals leave it alone
    assert result.updates.get("clear_verified_job_info", False) is (expected_reason == Msg.DETAILS_MISMATCH.reason)


async def _run_gpu_model_check_on_cards(
    context_factory: Callable[..., Context],
    card_names: list[str],
    gpu_model_rates: dict[str, float],
    *,
    has_live_rental: bool = False,
    gpu_count: int | None = None,
) -> CheckResult:
    executor = default_executor()
    details = [{"name": name, "uuid": f"GPU-{i}"} for i, name in enumerate(card_names)]
    rented = RentedExecutorsResponse(
        executors={
            executor.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=executor.address,
                executor_ip_port=str(executor.port),
                pods=[RentedPod(pod_id="p1", container_name="pod_p1")],
            )
        }
    )
    state = build_state(
        gpu_count=len(details) if gpu_count is None else gpu_count,
        gpu_details=details,
        rented_data=rented if has_live_rental else None,
    )
    ctx = context_factory(
        services=build_services(),
        config=build_context_config(gpu_model_rates=gpu_model_rates),
        state=state,
        executor=executor,
    )
    return await GpuModelValidCheck().run(ctx)


@pytest.mark.asyncio
async def test_a_node_with_two_supported_gpu_models_fails_as_mixed(context_factory):
    """DAH-4304: the owner ruled one executor may not carry more than one GPU model."""
    gpu_model_rates = {"NVIDIA GeForce RTX 4090": 0.1, "NVIDIA GeForce RTX 5060 Ti": 0.1}
    names = ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5060 Ti"]

    result = await _run_gpu_model_check_on_cards(context_factory, names, gpu_model_rates)

    assert result.passed is False
    assert result.event.reason_code == Msg.MODEL_MIXED.reason
    assert result.event.what_we_saw["gpu_models"] == {names[0]: 1, names[1]: 1}
    assert "same model" in result.event.remediation
    assert all(name in result.event.remediation for name in names)
    assert result.updates.get("clear_verified_job_info", False) is False
    assert result.fatal is True
