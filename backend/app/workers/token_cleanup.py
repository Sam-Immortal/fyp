"""Periodic task that deletes expired refresh tokens."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import delete

from app.db.models import RefreshToken
from app.db.session import async_session_factory
from app.workers.broker import broker

logger = logging.getLogger(__name__)


async def purge_expired_refresh_tokens(session_factory=None) -> int:
    """Delete refresh tokens past their expiry. Returns the number removed.

    Revoked-but-unexpired tokens are kept on purpose: reuse detection needs them.
    """
    session_factory = session_factory or async_session_factory
    async with session_factory() as session:
        result = await session.execute(
            delete(RefreshToken).where(RefreshToken.expires_at < datetime.now(UTC))
        )
        await session.commit()
        removed = result.rowcount or 0
    if removed:
        logger.info("Purged %d expired refresh tokens", removed)
    return removed


@broker.task(task_name="auth.purge_refresh_tokens", schedule=[{"cron": "17 3 * * *"}])
async def purge_refresh_tokens_task() -> None:
    await purge_expired_refresh_tokens()
