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
    ):
        """Mock method that mimics the real validation service."""
        # Store the call parameters so we can verify them in tests
        self.called_with = {
            "ssh_client": ssh_client,
            "executor_info": executor_info,
            "default_extra": default_extra,
            "machine_spec": machine_spec,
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
@pytest.mark.parametrize("local", [True, False])
async def test_only_proven_local_errors_keep_stored(context_factory, local):
    from unittest.mock import AsyncMock

    from services.task.availability import run_availability_errors

    validation = DummyValidationService(success=False)
    validation.validate_gpu_model_and_process_job = AsyncMock(
        return_value=ValidationResult(success=False, validator_error=True, validator_local_error=local)
    )
    ctx = context_factory(
        services=build_services(validation=validation),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 2}}),
    )
    from neurons.validators.src.services.task.pipeline import Pipeline

    ok, events, end = await Pipeline([CapabilityCheck()], sink=AsyncMock()).run(ctx)
    assert not ok and not end.success and end.score == end.job_score == 0
    assert events[-1].reason_code == (Msg.NOT_RUN_ON_VALIDATOR.reason if local else Msg.VERIFY_FAILED.reason)
    assert run_availability_errors(ok, events) == (None if local else [])
