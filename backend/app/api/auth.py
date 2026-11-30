from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.ratelimit import email_throttle, ip_throttle
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)
from app.db.models import RefreshToken, User
from app.db.session import get_db
from app.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    MeResponse,
    RefreshRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["auth"])

_settings = get_settings()


bearer_scheme = HTTPBearer(auto_error=False)


class AuthError(Exception):
    """An access token was rejected. `detail` is safe to show to the client."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


async def _session_active(db: AsyncSession, sid: str) -> bool:
    """A session is active while at least one of its refresh tokens is live."""
    result = await db.execute(
        select(RefreshToken.id)
        .where(
            RefreshToken.family_id == sid,
            RefreshToken.is_revoked.is_(False),
            RefreshToken.expires_at > datetime.now(UTC),
        )
        .limit(1)
    )
    return result.first() is not None


async def _revoke_family(db: AsyncSession, family_id: str) -> None:
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.is_revoked.is_(False))
        .values(is_revoked=True, revoked_at=datetime.now(UTC))
    )


async def resolve_access_token(token: str, db: AsyncSession) -> User:
    """Validate an access token (signature, expiry, type, live session) and return its user."""
    try:
        payload = decode_token(token)
    except jwt.exceptions.ExpiredSignatureError:
        raise AuthError("Token expired") from None
    except jwt.exceptions.InvalidTokenError:
        raise AuthError("Invalid token") from None

    if payload.get("type") != "access":
        raise AuthError("Not an access token")

    try:
        user_id = int(payload["sub"])
    except (KeyError, ValueError, TypeError):
        raise AuthError("Invalid token") from None

    sid = payload.get("sid")
    if not isinstance(sid, str) or not await _session_active(db, sid):
        raise AuthError("Session ended")

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise AuthError("User not found or inactive")
    return user


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    headers = {"WWW-Authenticate": "Bearer"}
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated", headers=headers
        )
    try:
        return await resolve_access_token(credentials.credentials, db)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=exc.detail, headers=headers
        ) from None


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, db: AsyncSession = Depends(get_db)) -> User:
    result = await db.execute(select(User).where(User.email == payload.email))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=payload.email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return UserResponse.model_validate(user)


def _issue_tokens(db: AsyncSession, user: User, family_id: str) -> TokenResponse:
    """Create a refresh token in `family_id` (added to `db`) and a matching access token."""
    refresh_raw, refresh_hash = create_refresh_token(user.id)
    db.add(
        RefreshToken(
            jti=hash_refresh_token(refresh_raw),
            user_id=user.id,
            token_hash=refresh_hash,
            family_id=family_id,
            expires_at=datetime.now(UTC) + timedelta(days=_settings.jwt_refresh_expire_days),
        )
    )
    return TokenResponse(
        access_token=create_access_token(user.id, user.email, sid=family_id),
        refresh_token=refresh_raw,
        expires_in=_settings.jwt_access_expire_minutes * 60,
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest, request: Request, db: AsyncSession = Depends(get_db)
) -> TokenResponse:
    email_key = payload.email.lower()
    ip_key = request.client.host if request.client else "unknown"

    wait = max(email_throttle.retry_after(email_key), ip_throttle.retry_after(ip_key))
    if wait:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(wait)},
        )

    result = await db.execute(select(User).where(User.email == payload.email))
    user = result.scalar_one_or_none()
    if not user or not verify_password(payload.password, user.password_hash):
        email_throttle.record_failure(email_key)
        ip_throttle.record_failure(ip_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account disabled")

    email_throttle.reset(email_key)
    tokens = _issue_tokens(db, user, family_id=str(uuid.uuid4()))
    await db.commit()
    return tokens


@router.post("/refresh", response_model=TokenResponse)
async def refresh(payload: RefreshRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    invalid = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token revoked or expired"
    )
    jti = hash_refresh_token(payload.refresh_token)
    result = await db.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    rt = result.scalar_one_or_none()
    if not rt:
        raise invalid

    if rt.is_revoked:
        # An already-used token came back: it may have been stolen. End the whole session.
        await _revoke_family(db, rt.family_id)
        await db.commit()
        raise invalid

    expires_at = rt.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at < datetime.now(UTC):
        raise invalid

    user_result = await db.execute(select(User).where(User.id == rt.user_id))
    user = user_result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive"
        )

    rt.is_revoked = True
    rt.revoked_at = datetime.now(UTC)
    tokens = _issue_tokens(db, user, family_id=rt.family_id)
    await db.commit()
    return tokens


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def logout(payload: LogoutRequest, db: AsyncSession = Depends(get_db)) -> None:
    jti = hash_refresh_token(payload.refresh_token)
    result = await db.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    rt = result.scalar_one_or_none()
    if rt:
        # Ends the whole session, so its access token stops working immediately too.
        await _revoke_family(db, rt.family_id)
        await db.commit()


@router.get("/me", response_model=MeResponse)
async def me(current_user: User = Depends(get_current_user)) -> MeResponse:
    return MeResponse(user=UserResponse.model_validate(current_user))
