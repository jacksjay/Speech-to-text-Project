import io
import re
import wave
from typing import List

import numpy as np

from config.settings import settings
from src.core.exceptions import InferenceError, InvalidInputError, ModelNotReadyError
from src.core.logger import get_logger

logger = get_logger("tts-service")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ---------- pure helpers ( unit-tested without any model) ----------
def split_text(text: str, max_chars: int) -> List[str]:
    """Split on sentence ends, packing sentences into chunks <= max_chars."""
    chunks: List[str] = []
    cur = ""
    for sentence in _SENTENCE_END.split(text.strip()):
        sentence = sentence.strip()
        while len(sentence) > max_chars:  # single over-long sentence: split at a space
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if cur and len(cur) + 1 + len(sentence) > max_chars:
            chunks.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")


def encode_wav(pcm: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class TTSService:
    def __init__(self):
        self.device = "cpu"
        self.tokenizer = None
        self.model = None
        self._torch = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def load_model(self):
        try:
            import torch
            from transformers import AutoTokenizer, VitsModel

            self._torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading TTS Model ({settings.tts_model_name}) to {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(settings.tts_model_name)
            self.model = VitsModel.from_pretrained(settings.tts_model_name).to(self.device)
            logger.info("TTS Model loaded successfully.")
        except Exception:
            logger.exception("Failed to load TTS Model")
            raise
        try: 
            self.generate_audio_sync("Hello.")
            logger.info("TTS warm-up done.")
        except Exception as e:
            logger.warning(f"TTS warm-up skipped: {e}")

    def generate_audio_sync(self, text: str) -> bytes:
        if self.model is None or self.tokenizer is None or self._torch is None:
            raise ModelNotReadyError("TTS model is not loaded.")

        sample_rate = self.model.config.sampling_rate
        gap = np.zeros(int(sample_rate * 0.15), dtype=np.float32)  # short pause between chunks
        pieces: List[np.ndarray] = []
        try:
            with self._torch.inference_mode():  # CHANGED (was no_grad)
                for chunk in split_text(text, settings.tts_chunk_chars):
                    inputs = self.tokenizer(chunk, return_tensors="pt")
                    if inputs["input_ids"].numel() == 0:  # NEW: nothing speakable
                        continue
                    inputs = inputs.to(self.device)
                    output = self.model(**inputs)
                    wave_arr = np.asarray(output.waveform[0].cpu().numpy()).reshape(-1)
                    if pieces:
                        pieces.append(gap)
                    pieces.append(wave_arr.astype(np.float32))
        except Exception as e:
            logger.exception("Error generating audio")
            raise InferenceError("Failed to generate audio.") from e

        if not pieces:
            raise InvalidInputError("Text contains no speakable characters")
        return encode_wav(to_pcm16(np.concatenate(pieces)), sample_rate)
