from config.settings import settings
from src.core.exceptions import InferenceError, InvalidInputError, ModelNotReadyError
from src.core.logger import get_logger

logger = get_logger("stt-service")


class STTService:
    def __init__(self):
        self.model = None

    @property
    def is_ready(self) -> bool: 
        return self.model is not None

    def load_model(self):
        try:
            import ctranslate2  #lazy
            from faster_whisper import WhisperModel

            use_cuda = ctranslate2.get_cuda_device_count() > 0
            device = "cuda" if use_cuda else "cpu"
            compute_type = "float16" if use_cuda else "int8"
            logger.info(f"Loading STT Model ({settings.stt_model_name}) to {device}...")
            self.model = WhisperModel(
                settings.stt_model_name, device=device, compute_type=compute_type
            )
            logger.info("STT Model loaded successfully.")
        except Exception:
            logger.exception("Failed to load STT Model")
            raise
        self._warm_up()

    def _warm_up(self):  #first real request shouldn't pay init cost
        try:
            import numpy as np

            segments, _ = self.model.transcribe(np.zeros(16000, dtype=np.float32))
            list(segments)
            logger.info("STT warm-up done.")
        except Exception as e:
            logger.warning(f"STT warm-up skipped: {e}")

    def transcribe_audio_sync(self, audio_bytes: bytes) -> dict:
        if self.model is None:
            raise ModelNotReadyError("STT model is not loaded.")

        import io

        # faster-whisper decodes the audio inside transcribe(), so errors here
        # almost always mean the upload isn't valid audio -> client error.
        try:
            segments, info = self.model.transcribe(
                io.BytesIO(audio_bytes),
                beam_size=settings.stt_beam_size,
                vad_filter=True,
            )
        except Exception as e:
            logger.warning(f"Could not decode audio: {e}")
            raise InvalidInputError("Could not decode audio file") from e

        # reject over-long audio BEFORE the expensive decoding loop
        if info.duration > settings.max_audio_seconds:
            raise InvalidInputError(
                f"Audio is {info.duration:.0f}s; maximum is {settings.max_audio_seconds:.0f}s"
            )

        try:
            # `segments` is a lazy generator: the real inference happens here
            text = " ".join(s.text.strip() for s in segments).strip()  # CHANGED
        except Exception as e:
            logger.exception("Error transcribing audio")
            raise InferenceError("Failed to transcribe audio.") from e

        return {"text": text, "language": info.language}
