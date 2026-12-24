from types import SimpleNamespace

import pytest
from services.executor_image_policy import (
    ExpectedImage,
    ExpectedImageSnapshot,
    ImageVerdict,
)
from services.task.checks.executor_image import ExecutorImageCheck

from tests.helpers import (
    build_context_config,
    build_state,
    make_context,
)

EXECUTOR_DIGEST = f"sha256:{'a' * 64}"
STALE_DIGEST = f"sha256:{'c' * 64}"


def policy() -> ExpectedImageSnapshot:
    return ExpectedImageSnapshot(
        executor=ExpectedImage("executor:latest", EXECUTOR_DIGEST),
        executor_ref="executor:latest",
    )


def specs(*, executor_digest: str = EXECUTOR_DIGEST) -> dict:
    return {
        "docker": {
            "container_id": "executor-id",
            "containers": [
                {
                    "container_id": "executor-id",
                    "digest": executor_digest,
                    "name": "executor-executor-1",
                },
            ],
        }
    }


@pytest.mark.asyncio
async def test_unrented_executor_on_a_build_we_never_published_fails(
    no_registry_lookup_for_executor_build
):
    no_registry_lookup_for_executor_build.return_value = False
    context = make_context(
        config=build_context_config(executor_image_snapshot=policy()),
        state=build_state(specs=specs(executor_digest=STALE_DIGEST), rented_data=SimpleNamespace(executors={})),
    )

    result = await ExecutorImageCheck().run(context)

    assert result.passed is False
    assert result.updates["state"].executor_image_report.status is ImageVerdict.UNOFFICIAL
    assert result.event.reason_code == "EXECUTOR_IMAGE_UNOFFICIAL"
    no_registry_lookup_for_executor_build.assert_awaited_once_with(STALE_DIGEST)
