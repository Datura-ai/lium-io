import pytest
from neurons.validators.src.services.task.checks.banned_provider import (
    BannedProviderCheck,
)
from neurons.validators.src.services.task.messages import BannedProviderMessages as Msg
from protocol.vc_protocol.compute_requests import (
    RentedExecutorsResponse,
)

from tests.helpers import (
    build_context_config,
    build_services,
    build_state,
)


def build_rented_data(
    *,
    banned_hotkeys: list[str] | None = None,
    banned_coldkeys: list[str] | None = None,
    banned_provider_guids: list[str] | None = None,
) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={},
        banned_hotkeys=banned_hotkeys or [],
        banned_coldkeys=banned_coldkeys or [],
        banned_provider_guids=banned_provider_guids or [],
    )


@pytest.mark.asyncio
async def test_hotkey_match_fails(context_factory):
    state = build_state(
        gpu_uuids="gpu-1",
        rented_data=build_rented_data(banned_hotkeys=["miner-hotkey"]),
    )
    ctx = context_factory(
        services=build_services(),
        config=build_context_config(),
        state=state,
        miner_hotkey="miner-hotkey",
    )

    result = await BannedProviderCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.PROVIDER_BANNED.reason
    assert result.updates["is_provider_banned"] is True
