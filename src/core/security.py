
import secrets
from typing import Optional

from fastapi import Header, HTTPException

from config.settings import settings


async def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = settings.api_secret_key.encode()
    # constant-time comparison avoids timing attacks
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
