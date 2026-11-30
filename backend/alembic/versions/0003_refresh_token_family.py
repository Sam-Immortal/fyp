"""add refresh token family id (sessions, reuse detection)

Revision ID: 0003
Revises: 0002
Create Date: 2025-11-29

"""
from typing import Sequence, Union

from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE refresh_tokens ADD COLUMN IF NOT EXISTS family_id VARCHAR(36)")
    # Existing tokens each become their own one-token session.
    op.execute("UPDATE refresh_tokens SET family_id = substr(jti, 1, 36) WHERE family_id IS NULL")
    op.execute("ALTER TABLE refresh_tokens ALTER COLUMN family_id SET NOT NULL")
    op.execute("CREATE INDEX IF NOT EXISTS ix_refresh_tokens_family_id ON refresh_tokens (family_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_refresh_tokens_family_id")
    op.execute("ALTER TABLE refresh_tokens DROP COLUMN IF EXISTS family_id")
