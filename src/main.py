import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from config.settings import settings
from src.api.endpoints import public, router
from src.core.concurrency import BoundedRunner
from src.core.exceptions import (InferenceError, InvalidInputError, ModelNotReadyError,
                                 ProcessingTimeoutError, ServerBusyError)
from src.core.logger import get_logger
from src.services.stt import STTService
from src.services.tts import TTSService

logger = get_logger("main")


# Lifespan gracefully handles startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing ML Models...")
    tts, stt = TTSService(), STTService() 
    tts.load_model()
    stt.load_model()
    app.state.tts, app.state.stt = tts, stt
    app.state.runner = BoundedRunner( 
        settings.max_concurrent_jobs, settings.queue_wait_s, settings.request_timeout_s
    )
    logger.info("Application ready.")
    yield
    logger.info("Shutting down Application...")
    app.state.tts = app.state.stt = app.state.runner = None  # release model references


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.include_router(public, prefix="/api/v1")
app.include_router(router, prefix="/api/v1")


# ---------- error mapping ----------
def _err(status: int, detail: str, headers: dict = None) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


@app.exception_handler(InvalidInputError)
async def _invalid(_: Request, exc: InvalidInputError):
    return _err(422, str(exc))


@app.exception_handler(ModelNotReadyError)
async def _not_ready(_: Request, exc: ModelNotReadyError):
    return _err(503, "Service not ready", {"Retry-After": "10"})


@app.exception_handler(ServerBusyError)
async def _busy(_: Request, exc: ServerBusyError):
    return _err(503, "Server busy, retry shortly", {"Retry-After": "5"})


@app.exception_handler(ProcessingTimeoutError)
async def _timeout(_: Request, exc: ProcessingTimeoutError):
    return _err(504, "Processing timed out")


@app.exception_handler(InferenceError)
async def _inference(_: Request, exc: InferenceError):
    return _err(500, "Internal Server Error")  # details are already in the logs


# ---------- request logging ----------
@app.middleware("http")
async def request_logging(request: Request, call_next):
    rid = (request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12])[:64]
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    logger.info("rid=%s %s %s -> %d in %.0fms", rid, request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response
