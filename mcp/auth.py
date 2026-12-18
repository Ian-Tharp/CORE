"""
MCP Registry Authentication

Callers prove they are a trusted service with the shared key MCP_SECRET_KEY and
then name the user they act for. The key stands for a service, not for a user:
never give it to a browser.
"""

import hmac

from fastapi import Depends, HTTPException, Query, Request
from starlette.requests import HTTPConnection

from config import settings

# The default of earlier versions. It is public, so it counts as no key at all.
PLACEHOLDER_KEY = "your-secret-key-here"


def is_configured() -> bool:
    return settings.secret_key.strip() not in ("", PLACEHOLDER_KEY)


def auth_headers() -> dict:
    """Headers for a request to the registry."""
    return {"Authorization": f"Bearer {settings.secret_key}"}


def is_trusted(connection: HTTPConnection) -> bool:
    """Whether an HTTP request or a WebSocket carries the shared key."""
    scheme, _, key = connection.headers.get("authorization", "").partition(" ")
    return (
        is_configured()
        and scheme.lower() == "bearer"
        and hmac.compare_digest(key.encode(), settings.secret_key.encode())
    )


def require_service(request: Request) -> None:
    """Dependency for every endpoint except the health check."""
    if not is_configured():
        raise HTTPException(
            status_code=503, detail="Set MCP_SECRET_KEY to use this service"
        )
    if not is_trusted(request):
        raise HTTPException(
            status_code=401,
            detail="Send the service key as 'Authorization: Bearer <MCP_SECRET_KEY>'",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_current_user(
    user_id: str = Query(..., min_length=1, description="User the service acts for"),
    _: None = Depends(require_service),
) -> str:
    return user_id
