"""Helper for tests that need an access token backed by a live session."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from app.core.security import create_access_token, create_refresh_token
from app.db.models import RefreshToken, User


async def make_session_token(session_factory, user: User | None = None, *, user_id: int | None = None,
                             email: str | None = None) -> str:
    """Create a refresh-token row (a live session) and return an access token for it."""
    uid = user.id if user is not None else user_id
    mail = user.email if user is not None else email
    sid = str(uuid.uuid4())
    _, hashed = create_refresh_token(uid)
    async with session_factory() as session:
        session.add(
            RefreshToken(
                jti=hashed,
                user_id=uid,
                token_hash=hashed,
                family_id=sid,
                expires_at=datetime.now(UTC) + timedelta(days=7),
            )
        )
        await session.commit()
    return create_access_token(uid, mail, sid=sid)
