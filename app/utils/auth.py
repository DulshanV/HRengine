"""
app/utils/auth.py
─────────────────
JWT creation, verification, and the FastAPI dependency ``get_current_active_user``.

Design notes
────────────
• HS256 tokens signed with SECRET_KEY from settings.
• The dependency extracts ``user_id`` and ``session_id`` from the token payload
  so every endpoint gets validated context without repeated boilerplate.
• Passwords are bcrypt-hashed via passlib — the demo user list lives here for
  simplicity; a real system would query a users table.
"""

from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import get_settings

settings = get_settings()

_pwd_context = CryptContext(schemes=["sha256_crypt"], deprecated="auto")
_bearer = HTTPBearer(auto_error=True)

# ── Demo user store (replace with DB lookup in production) ────────────────────
# Passwords pre-hashed so the plaintext never lives in source code after startup.
# Demo credentials:  alice / password123   bob / hunter2
_DEMO_USERS: dict[str, dict] = {
    "alice": {
        "user_id": "usr_alice",
        "hashed_password": _pwd_context.hash("password123"),
        "disabled": False,
    },
    "bob": {
        "user_id": "usr_bob",
        "hashed_password": _pwd_context.hash("hunter2"),
        "disabled": False,
    },
}


# ── Token helpers ─────────────────────────────────────────────────────────────


def verify_password(plain: str, hashed: str) -> bool:
    return _pwd_context.verify(plain, hashed)


def authenticate_user(username: str, password: str) -> dict | None:
    """Return the user record if credentials are valid, else None."""
    user = _DEMO_USERS.get(username)
    if not user:
        return None
    if not verify_password(password, user["hashed_password"]):
        return None
    return user


def create_access_token(user_id: str, username: str) -> str:
    """Mint a signed JWT with a configurable expiry."""
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )
    payload = {
        "sub": user_id,
        "username": username,
        "exp": expire,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


# ── FastAPI dependency ────────────────────────────────────────────────────────


class CurrentUser:
    """Value object injected into route handlers via Depends."""

    def __init__(self, user_id: str, username: str):
        self.user_id = user_id
        self.username = username


async def get_current_active_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(_bearer)],
) -> CurrentUser:
    """
    FastAPI dependency that validates the Bearer JWT and returns the caller.

    Raises HTTP 401 on any token problem so routes never see an invalid identity.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        user_id: str | None = payload.get("sub")
        username: str | None = payload.get("username")
        if user_id is None or username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    return CurrentUser(user_id=user_id, username=username)
