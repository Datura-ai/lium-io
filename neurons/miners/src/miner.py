import asyncio
import gc
import logging
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from core.config import settings
from core.miner import Miner
from routes.validator_interface import validator_router
from services.validator_trust_service import run_validator_trust_refresh, validator_trust
from core.utils import _m, cap_recursion_limit, configure_logs_of_other_modules, wait_for_services_sync

cap_recursion_limit()
configure_logs_of_other_modules()
wait_for_services_sync()


async def log_event_loop_delays():
    # Compare scheduling delays with GC pauses during bursts of short-lived HTTP requests.
    pauses = [0.0, 0.0, 0.0]
    started = 0.0

    def measure_gc(phase, info):
        nonlocal started
        if phase == "start":
            started = time.monotonic()
        else:
            pauses[info["generation"]] += time.monotonic() - started

    gc.callbacks.append(measure_gc)
    try:
        while True:
            tick = time.monotonic()
            await asyncio.sleep(1)
            lag = time.monotonic() - tick - 1
            if lag > 0.05 or sum(pauses) > 0.01:
                logging.info(_m("Central miner event loop", {
                    "lag_ms": round(lag * 1000, 2),
                    "gc_ms_by_generation": [round(pause * 1000, 2) for pause in pauses],
                }))
            pauses[:] = [0.0, 0.0, 0.0]
    finally:
        gc.callbacks.remove(measure_gc)


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    # before the first request: the sign-in check and the executor list read the trusted validator
    await asyncio.to_thread(validator_trust.load)
    miner = Miner()
    original_thresholds = gc.get_threshold()
    monitor = None
    if settings.CENTRAL_MODE:
        # Rotate the signer by restarting the process with the new wallet.
        started = time.monotonic()
        app.state.central_signer = miner.wallet.get_hotkey()
        logging.info(_m("Central signer loaded", {"load_ms": round((time.monotonic() - started) * 1000, 2)}))
        # A burst otherwise triggers full collections while most HTTP objects are still alive.
        gc.set_threshold(70_000, *original_thresholds[1:])
        monitor = asyncio.create_task(log_event_loop_delays())
    trust_task = asyncio.create_task(run_validator_trust_refresh())
    # Run the miner in the background
    task = asyncio.create_task(miner.start())

    try:
        yield
    finally:
        if monitor:
            gc.set_threshold(*original_thresholds)
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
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
