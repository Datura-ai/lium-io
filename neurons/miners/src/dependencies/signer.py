import bittensor
from fastapi import Request

from core.config import settings


async def get_central_signer(request: Request) -> bittensor.Keypair | None:
    return request.app.state.central_signer if settings.CENTRAL_MODE else None
