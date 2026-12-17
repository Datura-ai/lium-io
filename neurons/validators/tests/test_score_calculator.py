"""Tests for calculate_scores in score_calculator.py, focused on the EMA verifyx download
speed threshold. Other score_calculator paths (rental, price) are exercised
via integration in test_score_check.py and test_pipeline_default_scenarios.py.
"""
import pytest

from dataclasses import replace
from types import SimpleNamespace

from protocol.vc_protocol.compute_requests import NetworkEMA

from services.executor_image_policy import ImageVerdict
from neurons.validators.src.services.task.score_calculator import calculate_scores, zero_score_gate_failed
from neurons.validators.src.services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS
from helpers import build_context_config, build_services, build_state, default_executor, make_context


def _ctx_without_specs(specs, price_per_gpu=None):
    executor = default_executor()
    executor = executor.model_copy(update={"price_per_gpu": price_per_gpu})
    state = build_state(specs=specs)
    return make_context(
        executor=executor,
        state=state,
        services=build_services(),
        config=build_context_config(),
        collateral_deposited=True,
        is_rental_succeed=True,
    )


def _ctx(ema_verifyx_download_speed, price_per_gpu=None):
    return _ctx_without_specs(
        {"network": {"ema_verifyx_download_speed": ema_verifyx_download_speed}},
        price_per_gpu=price_per_gpu,
    )


@pytest.mark.parametrize(
    "ema_speed, scores_zeroed, warning_fragment",
    [
        # No EMA available for a non-rented executor — zero (verifyx disabled or first-run edge case)
        (None, True, "unavailable"),
        # At or above threshold — no penalty (threshold enforcement is in VerifyXCheck, not here)
        (MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS, False, None),
        (120.0, False, None),
        (500.0, False, None),
    ],
)
def test_ema_verifyx_download_speed_scoring_unrented(ema_speed, scores_zeroed, warning_fragment):
    ctx = _ctx(ema_speed)
    actual_score, job_score, warning = calculate_scores(ctx, rented=False)

    if scores_zeroed:
        assert actual_score == 0.0
        assert job_score == 0.0
        assert warning_fragment in warning
    else:
        assert actual_score == 1.0
        assert job_score == 1.0
        assert warning == ""


def test_ema_download_missing_rented_does_not_zero():
    """Rented executor with missing EMA must not be zeroed — avoids killing emission on active rentals."""
    ctx = _ctx(None)
    actual_score, job_score, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 1.0
    assert job_score == 1.0
    assert "unavailable" not in warning


def test_no_network_specs_unrented_zeros():
    """ctx.state.specs has no 'network' key at all — non-rented should zero."""
    ctx = _ctx_without_specs({})
    actual_score, job_score, warning = calculate_scores(ctx, rented=False)
    assert actual_score == 0.0
    assert job_score == 0.0
    assert "unavailable" in warning


def test_no_network_specs_rented_does_not_penalise():
    """ctx.state.specs has no 'network' key — rented should not zero."""
    ctx = _ctx_without_specs({})
    actual_score, job_score, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 1.0
    assert job_score == 1.0
    assert warning == ""


def test_none_specs_unrented_zeros():
    """ctx.state.specs is None — non-rented should zero."""
    ctx = _ctx_without_specs(None)
    actual_score, job_score, warning = calculate_scores(ctx, rented=False)
    assert actual_score == 0.0
    assert job_score == 0.0
    assert "unavailable" in warning


def test_none_specs_rented_does_not_penalise():
    """ctx.state.specs is None — rented should not zero."""
    ctx = _ctx_without_specs(None)
    actual_score, job_score, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 1.0
    assert job_score == 1.0
    assert warning == ""


@pytest.mark.parametrize("gpu_model", ["NVIDIA RTX 4090", "NVIDIA B200"])
def test_executor_without_deposit_scores_in_full(gpu_model):
    """Provider collateral is optional: an executor with nothing deposited keeps a full score, no warning."""
    ctx = make_context(
        executor=default_executor().model_copy(update={"price_per_gpu": None}),
        state=build_state(gpu_model=gpu_model, specs={"network": {"ema_verifyx_download_speed": 500.0}}),
        services=build_services(),
        config=build_context_config(),
        collateral_deposited=False,
        is_rental_succeed=True,
    )
    actual_score, job_score, warning = calculate_scores(ctx, rented=False)
    assert actual_score == 1.0
    assert job_score == 1.0
    assert warning == ""


def test_rented_pod_resources_flag_zeroes_a_rented_score():
    """RentedPodResourcesCheck is non-fatal: only this flag, set under enforcement, zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"rented_pod_resources_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "below its deployed CPUs" in warning


def test_rented_pod_host_ram_names_the_memory_not_the_cpus():
    # F-2120: the portal matches this prefix to RENTED_POD_HOST_RAM_TAKEN
    ctx = _ctx(500.0).model_copy(update={"rented_pod_resources_passed": False, "rented_pod_host_ram_taken": True})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "Host memory outside Lium containers exceeds what the rented pods' limits leave" in warning
    assert "deployed CPUs" not in warning


def test_spec_floor_flag_zeroes_a_rented_score():
    """SpecFloorCheck is non-fatal under a live rental: only this flag zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"spec_floor_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "below the hardware floor" in warning


def test_rented_throughput_flag_zeroes_a_rented_score():
    ctx = _ctx(500.0).model_copy(update={"rented_throughput_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "network or disk throughput" in warning


def test_rented_throughput_not_run_is_not_called_slow():
    ctx = _ctx(500.0).model_copy(
        update={"rented_throughput_passed": False, "rented_throughput_not_run": True}
    )
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "could not run" in warning and "far too little" not in warning


def test_gpu_identity_flag_zeroes_a_rented_score():
    """GpuAttestationIdentityCheck is non-fatal on a live rental: only this flag zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"gpu_attestation_identity_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "GPU identity changed" in warning


def test_cc_vbios_flag_zeroes_a_rented_score():
    """The CC VBIOS minimum is non-fatal on a live rental: only this flag zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"cc_vbios_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "below NVIDIA's minimum" in warning


@pytest.mark.parametrize("passed", [True, False])
def test_kernel_gpu_view_flag_zeroes_a_rented_score(passed):
    """BannedProviderCheck's overlay fail is non-fatal on a live rental: only this flag zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"kernel_gpu_view_passed": passed})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == (1.0 if passed else 0.0)
    assert ("Kernel GPU list was overlaid" in warning) is not passed


def test_gpu_kernel_count_flag_zeroes_a_rented_score_and_keeps_job_score():
    ctx = _ctx(500.0).model_copy(update={"gpu_kernel_count_passed": False})

    actual_score, job_score, warning = calculate_scores(ctx, rented=True)

    assert actual_score == 0.0
    assert job_score == 1.0
    assert "The kernel lists fewer GPUs than the node reports" in warning


def test_an_unattachable_gpu_says_so_and_not_that_the_kernel_lists_fewer():
    ctx = _ctx(500.0).model_copy(update={"gpu_kernel_count_passed": False, "gpu_kernel_unattachable": True})

    actual_score, _, warning = calculate_scores(ctx, rented=True)

    assert actual_score == 0.0
    assert "A reported GPU cannot be attached to a container" in warning
    assert "fewer GPUs" not in warning


def test_gpu_kernel_count_passed_keeps_a_rented_score():
    ctx = _ctx(500.0)

    actual_score, job_score, warning = calculate_scores(ctx, rented=True)

    assert actual_score == 1.0
    assert job_score == 1.0
    assert warning == ""


def test_hardware_identity_flag_zeroes_a_rented_score():
    """HardwareIdentityCheck is non-fatal on a live rental: only this flag zeroes it."""
    ctx = _ctx(500.0).model_copy(update={"hardware_identity_passed": False})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "Host hardware identity" in warning


def test_an_unreadable_kernel_gpu_list_is_named_in_a_rented_nodes_warning():
    """Stand 2687-01: the rented node's zero-score warning names the unreadable list, not an identity mismatch."""
    ctx = _ctx(500.0).model_copy(update={"hardware_identity_passed": False, "kernel_gpu_uuids_missing": True})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == 0.0
    assert "Kernel GPU list could not be read" in warning
    assert "Host hardware identity" not in warning


@pytest.mark.parametrize("passed", [True, False])
def test_gpu_model_flag_zeroes_a_rented_score(passed):
    """DAH-6241: a stored GPU model mismatch is non-fatal on a live rental; only this flag zeroes the score."""
    ctx = _ctx(500.0).model_copy(update={"gpu_model_passed": passed})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == (1.0 if passed else 0.0)
    assert ("A GPU is not the model the node reports" in warning) is not passed


@pytest.mark.parametrize("passed", [True, False])
def test_node_account_flag_zeroes_a_rented_score(passed):
    """DAH-6539: a node on another account's machine is non-fatal on a live rental; only this flag zeroes its score."""
    ctx = _ctx(500.0).model_copy(update={"node_account_passed": passed})
    actual_score, _, warning = calculate_scores(ctx, rented=True)
    assert actual_score == (1.0 if passed else 0.0)
    assert ("not on the machine its account registered" in warning) is not passed


_GATE_FLAGS = (
    "cpu_truth_passed", "spec_floor_passed", "provider_side_load_passed", "rented_pod_resources_passed",
    "rented_throughput_passed", "gpu_attestation_identity_passed", "cc_vbios_passed", "hardware_identity_passed",
    "kernel_gpu_view_passed", "gpu_kernel_count_passed", "gpu_model_passed", "node_account_passed",
)


def _unofficial(ctx):
    report = SimpleNamespace(status=ImageVerdict.UNOFFICIAL, observed_digest=None)
    return ctx.model_copy(update={"state": replace(ctx.state, executor_image_report=report)})


@pytest.mark.parametrize(
    "zeroed",
    [
        *[lambda ctx, f=flag: ctx.model_copy(update={f: False}) for flag in _GATE_FLAGS],
        # review at 4d7bf12: zero-score branches that are no boolean flag
        lambda ctx: ctx.model_copy(update={"executor": ctx.executor.model_copy(update={"price_per_gpu": 1e9})}),
        _unofficial,
    ],
)
@pytest.mark.parametrize("rented", [False, True])
def test_every_zero_score_branch_leaves_a_budget_stop_nothing_to_carry(zeroed, rented):
    # zero_score_gate_failed tells a budget stop it has no pass to stand in for: it must see every branch that zeroes
    passing = _ctx(500.0).model_copy(update={"rented": rented})
    ctx = zeroed(passing)
    assert not zero_score_gate_failed(passing)
    assert calculate_scores(ctx, rented=rented)[0] == 0.0
    assert zero_score_gate_failed(ctx)


@pytest.mark.parametrize("ema_on_record", [False, True])
def test_a_verifyx_speed_not_on_record_is_no_failure_for_a_budget_stop(ema_on_record):
    # review at ea74f37: a new node reaches the stop before VerifyX measured it, or the backend snapshot omits its
    # EMA; the score check still zeroes a full run without one, the budget stop does not count it as a failure
    ctx = _ctx_without_specs({})
    if ema_on_record:
        ctx = ctx.model_copy(
            update={"state": replace(ctx.state, rented_data=SimpleNamespace(network_ema={ctx.executor.uuid: NetworkEMA(
                ema_verifyx_download_speed=500.0, ema_verifyx_upload_speed=None)}))}
        )
    assert calculate_scores(ctx, rented=False)[0] == 0.0
    assert not zero_score_gate_failed(ctx)


def test_outbound_failure_is_not_reported_as_slow_throughput():
    ctx = _ctx(500.0).model_copy(update={"rented_throughput_passed": False, "rented_outbound_failed": True})
    actual, job, warning = calculate_scores(ctx, rented=True)
    assert actual == 0 and job == 1  # rented jobs retain the existing job score
    assert "A rented pod has no outbound internet" in warning
    assert "disk throughput" not in warning
