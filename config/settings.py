import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

class Settings(BaseSettings):
    app_name: str = "Speech AI Service"
    environment: str = "development"
    port: int = 8000
    
    # ML Models
    stt_model_name: str = "base"
    tts_model_name: str = "kakao-enterprise/vits-ljs"
    
    # Security
    api_secret_key: str = os.getenv("API_SECRET_KEY")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Singleton instance to be used across the app
settings = Settings()