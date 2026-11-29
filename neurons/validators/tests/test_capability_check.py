import pytest

from neurons.validators.src.services.task.checks.capability import (
    CapabilityCheck,
)
from neurons.validators.src.services.task.messages import CapabilityMessages as Msg
from neurons.validators.src.services.matrix_validation_service import ValidationResult

from tests.helpers import build_context_config, build_services, build_state


# Mock validation service - mimics the real ValidationService interface
class DummyValidationService:
    def __init__(
        self,
        *,
        success: bool,
        should_raise: bool = False,
        error_message: str = "",
        metrics: dict | None = None,
        timed_out: bool = False,
        returned_uuid: str | None = None,
        stdout: str | None = None,
        stderr: str = "",
    ):
        """
        Args:
            success: Whether validate_gpu_model_and_process_job should return success/failure
            should_raise: Whether to raise an exception instead of returning
            error_message: The exception message if should_raise=True or error in ValidationResult
            metrics: Optional FP32 TFLOPS metrics dict to surface on the ValidationResult
            timed_out: Whether the returned ValidationResult reports an SSH-run timeout
        """
        self.success = success
        self.should_raise = should_raise
        self.error_message = error_message
        self.metrics = metrics
        self.timed_out = timed_out
        self.returned_uuid = returned_uuid
        self.stdout = stdout
        self.stderr = stderr
        # Track what parameters the check called us with
        self.called_with: dict | None = None

    async def validate_gpu_model_and_process_job(
        self,
        *,
        ssh_client,
        executor_info,
        default_extra,
        machine_spec,
        seconds_left=None,
    ):
        """Mock method that mimics the real validation service."""
        # Store the call parameters so we can verify them in tests
        self.called_with = {
            "ssh_client": ssh_client,
            "executor_info": executor_info,
            "default_extra": default_extra,
            "machine_spec": machine_spec,
            "seconds_left": seconds_left,
        }

        # Simulate an exception if requested
        if self.should_raise:
            raise RuntimeError(self.error_message)

        # Return ValidationResult instead of bool
        return ValidationResult(
            success=self.success,
            expected_uuid="test-uuid-123",
            returned_uuid=self.returned_uuid if self.returned_uuid is not None else ("test-uuid-123" if self.success else "wrong-uuid"),
            stdout=self.stdout if self.stdout is not None else ("UUID: test-uuid-123" if self.success else "UUID: wrong-uuid"),
            stderr=self.stderr,
            error_message="" if self.success else self.error_message or "Validation failed",
            metrics=self.metrics,
            timed_out=self.timed_out,
        )


@pytest.mark.parametrize(
    "specs,success,should_raise,error_msg,expected_pass,expected_reason",
    [
        # No specs - should fail immediately without calling service
        ({}, False, False, "", False, Msg.NO_SPECS.reason),
        # Validation succeeds
        ({"gpu": {"count": 2}}, True, False, "", True, Msg.VERIFY_OK.reason),
        # Validation fails (returns False)
        ({"gpu": {"count": 2}}, False, False, "", False, Msg.VERIFY_FAILED.reason),
        # Validation raises exception
        ({"gpu": {"count": 2}}, False, True, "GPU not accessible in container", False, Msg.VERIFY_FAILED.reason),
    ],
)
@pytest.mark.asyncio
async def test_capability_check(
    specs,
    success,
    should_raise,
    error_msg,
    expected_pass,
    expected_reason,
    context_factory,
):
    # Create our mock validation service with the test parameters
    validation_service = DummyValidationService(
        success=success,
        should_raise=should_raise,
        error_message=error_msg,
    )

    # Inject the mock service into the context services
    services = build_services(validation=validation_service)
    config = build_context_config()
    state = build_state(specs=specs)

    # Create context with our mocked services
    ctx = context_factory(services=services, config=config, state=state)

    # Run the check
    result = await CapabilityCheck().run(ctx)

    # Verify the result
    assert result.passed is expected_pass
    assert result.event.reason_code == expected_reason

    # If specs were empty, the service shouldn't have been called
    if not specs:
        assert validation_service.called_with is None
    else:
        # Otherwise, verify the service was called with correct parameters
        assert validation_service.called_with is not None
        assert validation_service.called_with["machine_spec"] == specs
        assert validation_service.called_with["executor_info"] == ctx.executor


@pytest.mark.asyncio
async def test_the_proof_keeps_back_the_time_the_later_checks_declare(context_factory, monkeypatch):
    # review QA: a hung card in the proof must leave the rental probe (and a pending VerifyX cold retry, and the
    # post-rental recheck's own proof) the time each declares, so a cut proof is no verdict and they still run
    import dataclasses
    from types import SimpleNamespace

    from neurons.validators.src.services.matrix_validation_service import (
        ALLCARDS_MIN_PROOF_SECONDS,
        MATRIX_VERIFY_TIMEOUT_SECONDS,
    )
    from neurons.validators.src.services.task.checks import capability
    from neurons.validators.src.services.task.checks.rental_probe import _MIN_TASK_SECONDS_LEFT
    from neurons.validators.src.services.task.checks.verifyx import COLD_RETRY_MARGIN_SECONDS, MIN_COLD_RETRY_SECONDS

    monkeypatch.setattr(capability, "task_seconds_left", lambda ctx: 2000.0)
    validation_service = DummyValidationService(success=True)
    ctx = context_factory(
        services=build_services(validation=validation_service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 8}}),
    )

    await CapabilityCheck().run(ctx)
    after = MATRIX_VERIFY_TIMEOUT_SECONDS + _MIN_TASK_SECONDS_LEFT + ALLCARDS_MIN_PROOF_SECONDS
    assert validation_service.called_with["seconds_left"] == 2000.0 - after

    ctx_cold = SimpleNamespace(state=dataclasses.replace(ctx.state, verifyx_cold_retry=object()))
    cold_retry = COLD_RETRY_MARGIN_SECONDS + MIN_COLD_RETRY_SECONDS
    assert capability.all_cards_proof_seconds_left(ctx_cold) == 2000.0 - after - cold_retry
    # review QA: the recheck clears a hold, so its own proof gets all that is left (a starved recheck would be
    # starved every cycle and the hold would never clear)
    assert capability.all_cards_proof_seconds_left(ctx_cold, for_recheck=True) == 2000.0


class _OutOfTaskTimeService(DummyValidationService):
    async def validate_gpu_model_and_process_job(self, **kwargs):
        return ValidationResult(success=False, error_message="all cards: not probed", all_cards_out_of_task_time=True)


@pytest.mark.asyncio
async def test_all_cards_cut_by_our_task_time_is_no_pass_and_keeps_the_stored_listing(context_factory):
    from neurons.validators.src.services.task.availability import REASONS_THAT_KEEP_STORED, run_availability_errors

    services = build_services(validation=_OutOfTaskTimeService(success=False))
    for _ in range(3):  # repeated cycles never pass
        ctx = context_factory(services=services, config=build_context_config(), state=build_state(specs={"gpu": {"count": 8}}))
        result = await CapabilityCheck().run(ctx)
        assert result.passed is False
        assert result.event.reason_code == Msg.ALLCARDS_NOT_RUN_ON_VALIDATOR.reason
        assert result.updates["score"] == 0.0 and result.updates["job_score"] == 0.0
        assert result.event.reason_code in REASONS_THAT_KEEP_STORED
        assert run_availability_errors(False, [result.event]) is None


