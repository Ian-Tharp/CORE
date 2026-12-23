"""
API Authentication Module

Provides simple API key authentication for CORE endpoints.
This is a lightweight auth layer - for production, consider OAuth2/JWT.

Usage in controllers:
    from app.auth import require_api_key

    @router.post("/engine/run")
    async def run_core(request: RunRequest, api_key: str = Depends(require_api_key)):
        ...
"""

import io
import os
import logging
import secrets
from pathlib import Path
from typing import Optional
from dotenv import dotenv_values
from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# API key header name
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Valid API keys (in production, store in database or secrets manager)
VALID_API_KEYS = set(
    filter(
        None,
        [
            os.getenv("CORE_API_KEY"),
            os.getenv("CORE_API_KEY_2"),
        ],
    )
)

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def ensure_api_key() -> None:
    """Give an install without a CORE_API_KEY its own key, kept in backend/.env.

    Called at startup, not on import, so tests and scripts never write the file.
    The key itself is never logged.
    """
    if os.getenv("CORE_API_KEY"):
        return
    try:
        key, created = _read_or_create_key(ENV_FILE)
    except OSError as exc:
        logger.error(
            "No CORE_API_KEY is set and %s can't be written (%s). Requests that "
            "need a key will be refused. Set CORE_API_KEY in the environment, or "
            "make the file writable, and restart.",
            ENV_FILE,
            exc.strerror or type(exc).__name__,
        )
        return
    os.environ["CORE_API_KEY"] = key
    VALID_API_KEYS.add(key)
    logger.warning(
        "%s in %s. To sign in to the UI, copy the value of CORE_API_KEY from that "
        "file (with Docker it is backend/.env).",
        "Created an API key" if created else "Using the API key",
        ENV_FILE,
    )


def _read_or_create_key(path: Path) -> tuple[str, bool]:
    """Return the key in the .env file, adding one if it has none.

    The file is only ever appended to, under a lock, so other settings are safe
    and workers that start together agree on one key.
    """
    is_new = not path.exists()
    with open(path, "a+", encoding="utf-8") as env_file:
        _lock(env_file)
        env_file.seek(0)
        text = env_file.read()
        key = dotenv_values(stream=io.StringIO(text)).get("CORE_API_KEY")
        if key:
            return key, False
        if is_new and os.name != "nt" and os.geteuid() == 0:
            # Root, as in Docker: the owner of the folder must be able to read it.
            folder = path.parent.stat()
            os.chown(path, folder.st_uid, folder.st_gid)
        if is_new:
            os.chmod(path, 0o600)
        key = secrets.token_urlsafe(32)
        newline = "\n" if text and not text.endswith("\n") else ""
        env_file.write(f"{newline}CORE_API_KEY={key}\n")
        return key, True


def _lock(env_file) -> None:
    """Wait for an exclusive lock, which ends when the file is closed."""
    if os.name == "nt":
        import msvcrt

        # Windows locks are mandatory, so lock a byte far past the content.
        env_file.seek(1 << 30)
        msvcrt.locking(env_file.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(env_file, fcntl.LOCK_EX)


# Endpoints that don't require authentication
PUBLIC_ENDPOINTS = {
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
}


async def verify_api_key(api_key: Optional[str]) -> bool:
    """Verify if the provided API key is valid."""
    if not api_key:
        return False
    return api_key in VALID_API_KEYS


async def require_api_key(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    request: Request = None,
) -> str:
    """
    Dependency that requires a valid API key.

    Raises HTTPException 401 if key is missing or invalid.
    Returns the API key if valid.

    ``CORE_AUTH_DISABLED=true`` opens the read (GET) routes that use this check,
    such as ``/engine/runs/{id}``, because POST ``/engine/run`` is open then too.
    Routes that change something still need the key.
    """
    reads = request is None or request.method in ("GET", "HEAD")
    if reads and os.getenv("CORE_AUTH_DISABLED", "").lower() == "true":
        return api_key or "development"

    if not api_key:
        logger.warning("API request without API key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Pass X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if api_key not in VALID_API_KEYS:
        logger.warning("API request with an invalid API key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return api_key


async def optional_api_key(
    api_key: Optional[str] = Security(API_KEY_HEADER),
) -> Optional[str]:
    """
    Dependency that accepts but doesn't require an API key.

    Useful for endpoints that work differently for authenticated vs anonymous users.
    Returns the API key if provided and valid, None otherwise.
    """
    if api_key and api_key in VALID_API_KEYS:
        return api_key
    return None


def add_api_key(key: str) -> None:
    """Add a new valid API key (runtime only, not persisted)."""
    VALID_API_KEYS.add(key)
    logger.info("Added an API key")


def remove_api_key(key: str) -> bool:
    """Remove an API key. Returns True if key existed."""
    if key in VALID_API_KEYS:
        VALID_API_KEYS.discard(key)
        logger.info("Removed an API key")
        return True
    return False


def list_api_key_count() -> int:
    """Return count of valid API keys (for monitoring)."""
    return len(VALID_API_KEYS)
