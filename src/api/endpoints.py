import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from config.settings import settings
from src.api.schemas import STTResponse, TTSRequest
from src.core.concurrency import BoundedRunner
from src.core.exceptions import ModelNotReadyError
from src.core.logger import get_logger
from src.core.security import require_api_key

logger = get_logger("api-endpoints")
public = APIRouter()
router = APIRouter(dependencies=[Depends(require_api_key)])

ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm"}


# ---------- dependencies  ----------
def _state(request: Request, name: str):
    obj = getattr(request.app.state, name, None)
    if obj is None:
        raise ModelNotReadyError("Service not ready")
    return obj


def get_stt(request: Request):
    return _state(request, "stt")


def get_tts(request: Request):
    return _state(request, "tts")


def get_runner(request: Request) -> BoundedRunner:
    return _state(request, "runner")


async def read_limited(file: UploadFile, max_mb: int) -> bytes:
    limit = max_mb * 1024 * 1024
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(status_code=413, detail=f"File exceeds {max_mb} MB limit")
    return bytes(buf)


# ---------- routes ----------
@public.get("/health")
async def health_check():  
    return {"status": "healthy"}


@public.get("/ready")  #readiness (models loaded?)
async def readiness(request: Request):
    ready = all(getattr(getattr(request.app.state, n, None), "is_ready", False) for n in ("stt", "tts"))
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


@router.post("/tts", response_class=Response)
async def text_to_speech( 
    request: TTSRequest,
    tts=Depends(get_tts),
    runner: BoundedRunner = Depends(get_runner),
):
    audio_bytes = await runner.run(tts.generate_audio_sync, request.text)
    return Response(content=audio_bytes, media_type="audio/wav",headers={"Content-Disposition": 'attachment; filename="speech.wav"'})


@router.post("/stt", response_model=STTResponse)
async def speech_to_text( 
    file: UploadFile = File(...),
    stt=Depends(get_stt),
    runner: BoundedRunner = Depends(get_runner),
):
    ext = Path(file.filename or "").suffix.lower()  # None-safe, case-insensitive
    if ext not in ALLOWED_AUDIO_EXT:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    audio_bytes = await read_limited(file, settings.max_upload_mb) 
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    start = time.perf_counter()  # starts after upload
    result = await runner.run(stt.transcribe_audio_sync, audio_bytes)
    return STTResponse(
        text=result["text"],
        language=result["language"],
        processing_time_sec=round(time.perf_counter() - start, 3),
    )