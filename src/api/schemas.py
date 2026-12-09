from pydantic import BaseModel, Field, field_validator

from config.settings import settings


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_text_chars)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Text cannot be empty")
        return v


class STTResponse(BaseModel):
    text: str
    language: str
    processing_time_sec: float