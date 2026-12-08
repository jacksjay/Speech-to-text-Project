import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    app_name: str = "Speech AI Service"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    
    # ML Models
    stt_model_name: str = "base"
    tts_model_name: str = "facebook/mms-tts-eng"
    stt_beam_size: int = 5
    
    # Security
    api_secret_key: str

    #input limits
    max_upload_mb: int = 25
    max_audio_seconds: float = 300.0
    max_text_chars: int = 1000
    tts_chunk_chars: int = 250  # long text is split into chunks of this size

    #latency / backpressure
    request_timeout_s: float = 60.0
    max_concurrent_jobs: int = 2  # model calls running at once; lower to 1 on small GPUs
    queue_wait_s: float = 2.0  # how long a request waits for a free slot before 503

# Singleton instance to be used across the app
settings = Settings()