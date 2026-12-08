import uvicorn
from config.settings import settings

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=settings.port,
        reload=True if settings.environment == "development" else False,
        workers=1 # ML models take VRAM. Adjust only if multiple GPUs/high VRAM are available.
    )