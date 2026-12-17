import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uvicorn

from core.config import settings
from core.logger import get_logger
from middlewares.body_limit import BodySizeLimitMiddleware
from middlewares.miner import MinerMiddleware
from routes.apis import apis_router
from services.cache_template_service import run_cache_template_prefetch
from services.heartbeat_service import host_private_key_path, load_host_key, run_node_heartbeat
from services.pod_ssh_recovery_service import start_pod_ssh_recovery_watcher
from services.rental_egress_service import start_rental_egress_rules
from services.ssh_service import run_ssh_sources_refresh, run_uploaded_key_purge
from services.telemetry_sender import run_reports
from services.validator_trust_service import run_validator_trust_refresh, validator_trust

# Set up logging
logging.basicConfig(level=logging.INFO)

logger = get_logger(__name__)


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Custom handler for request validation errors.
    Logs at DEBUG level to reduce noise in production while maintaining dev observability.
    """
    logger.debug(
        f"Validation error on {request.method} {request.url.path}: {exc.errors()}"
    )
    # the errors echo the request's input, which can be raw bytes (a non-JSON body): encoded as text (undecodable
    # bytes replaced), so the answer is the 422 it should be and never a 500 from encoding it
    detail = jsonable_encoder(exc.errors(), custom_encoder={bytes: lambda raw: raw.decode("utf-8", "replace")})
    return JSONResponse(status_code=422, content={"detail": detail})


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start pulling this host's cache template image as soon as the executor
    # boots, and keep it fresh in the background, without blocking startup.
    prefetch_task = asyncio.create_task(run_cache_template_prefetch())
    # DAH-3394: ssh keys the validator uploaded and never removed expire (EXECUTOR_UPLOADED_KEY_TTL_S)
    key_purge_task = asyncio.create_task(run_uploaded_key_purge())
    heartbeat_task = asyncio.create_task(run_node_heartbeat())
    telemetry_task = asyncio.create_task(
        run_reports(settings.LIUMD_REPORT_ORIGIN, lambda: load_host_key(host_private_key_path()))
    )
    # DAH-4631: the signed list uploads are pinned to, fetched off the upload path
    ssh_sources_task = asyncio.create_task(run_ssh_sources_refresh())
    # DAH-6590: the validator named in the subnet owner's signed message, loaded before the first request
    validator_trust.load()
    validator_trust_task = asyncio.create_task(run_validator_trust_refresh())
    # DAH-6379: a restarted pod gets its sshd back
    start_pod_ssh_recovery_watcher()
    # DAH-6855: the rental egress rules, at start and whenever the rental network or a rental container comes up
    start_rental_egress_rules()
    try:
        yield
    finally:
        for name, task in (
            ("cache template pre-pull", prefetch_task),
            ("uploaded ssh key purge", key_purge_task),
            ("node heartbeat", heartbeat_task),
            ("liumd reports", telemetry_task),
            ("ssh sources refresh", ssh_sources_task),
            ("validator trust refresh", validator_trust_task),
        ):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning(f"{name} task ended with error: {e}")


app = FastAPI(
    title=settings.PROJECT_NAME,
    docs_url=None,  # Disable /docs
    redoc_url=None,  # Disable /redoc
    openapi_url=None,  # Disable /openapi.json
    lifespan=lifespan,
)

app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_middleware(MinerMiddleware)
# added last, so it runs first: no body past the ceiling reaches the auth check that reads it
app.add_middleware(BodySizeLimitMiddleware)
app.include_router(apis_router)

reload = True if settings.ENV == "dev" else False

if __name__ == "__main__":
    # No proxy sits between a client and this process, so no X-Forwarded-* header may rewrite the
    # peer address: routes/apis.py's `/verify` admits loopback peers only (the validator's SSH
    # tunnel) and reads `request.client` for that.
    uvicorn.run(
        "executor:app",
        host="0.0.0.0",
        port=settings.INTERNAL_PORT,
        reload=reload,
        proxy_headers=False,
    )
