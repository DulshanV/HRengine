"""
app/api/v1/auth.py
──────────────────
Authentication endpoint.  Issues JWT tokens for demo users.

POST /auth/login  →  {"access_token": "...", "token_type": "bearer", "user_id": "..."}

Demo credentials (set in app/utils/auth.py):
    alice / password123
    bob   / hunter2
"""

from fastapi import APIRouter, HTTPException, status

from app.models.schemas import LoginRequest, TokenResponse
from app.utils.auth import authenticate_user, create_access_token

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse, summary="Obtain a JWT access token")
async def login(body: LoginRequest) -> TokenResponse:
    """
    Authenticate with username + password and receive a Bearer token.

    Use the returned ``access_token`` as ``Authorization: Bearer <token>``
    on all other endpoints.
    """
    user = authenticate_user(body.username, body.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user_id=user["user_id"], username=body.username)
    return TokenResponse(access_token=token, token_type="bearer", user_id=user["user_id"])
