import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from core.config import settings
from core.miner import Miner
from routes.validator_interface import validator_router
from services.validator_trust_service import run_validator_trust_refresh, validator_trust
from core.utils import cap_recursion_limit, configure_logs_of_other_modules, wait_for_services_sync

cap_recursion_limit()
configure_logs_of_other_modules()
wait_for_services_sync()


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    # before the first request: the sign-in check and the executor list read the trusted validator
    await asyncio.to_thread(validator_trust.load)
    miner = Miner()
    if settings.CENTRAL_MODE:
        # Rotate the signing key by restarting with the new wallet.
        app.state.central_signer = miner.wallet.get_hotkey()
    trust_task = asyncio.create_task(run_validator_trust_refresh())
    # Run the miner in the background
    task = asyncio.create_task(miner.start())

    try:
        yield
    finally:
        trust_task.cancel()
        await miner.stop()  # Ensure proper cleanup
        await task  # Wait for the background task to complete
        logging.info("Miner exited successfully.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=app_lifespan,
)

app.include_router(validator_router)

reload = True if settings.ENV == "dev" else False

if __name__ == "__main__":
    uvicorn.run("miner:app", host="0.0.0.0", port=settings.INTERNAL_PORT, reload=reload)
