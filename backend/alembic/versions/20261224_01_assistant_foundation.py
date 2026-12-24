"""Assistant foundation tables (conversations, messages, feedback)

Revision ID: 20261224_01
Revises:
Create Date: 2026-12-24
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261224_01"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("assistant_conversations"):
        op.create_table(
            "assistant_conversations",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("session_id", sa.String(length=64), nullable=False),
            sa.Column("user_id", sa.String(length=64), nullable=True),
            sa.Column("title", sa.String(length=200), nullable=True),
            sa.Column("selected_symbol", sa.String(length=32), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_conversations_session_id", "assistant_conversations", ["session_id"])
        op.create_index("ix_assistant_conversations_user_id", "assistant_conversations", ["user_id"])

    if not inspector.has_table("assistant_messages"):
        op.create_table(
            "assistant_messages",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column(
                "conversation_id",
                sa.String(length=36),
                sa.ForeignKey("assistant_conversations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("role", sa.String(length=24), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("structured_content", sa.JSON(), nullable=True),
            sa.Column("sources", sa.JSON(), nullable=True),
            sa.Column("tool_metadata", sa.JSON(), nullable=True),
            sa.Column("model_name", sa.String(length=100), nullable=True),
            sa.Column("prompt_version", sa.String(length=32), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_messages_conversation_id", "assistant_messages", ["conversation_id"])

    if not inspector.has_table("assistant_feedback"):
        op.create_table(
            "assistant_feedback",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column(
                "message_id",
                sa.String(length=36),
                sa.ForeignKey("assistant_messages.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("session_id", sa.String(length=64), nullable=False),
            sa.Column("user_id", sa.String(length=64), nullable=True),
            sa.Column("rating", sa.String(length=24), nullable=False),
            sa.Column("comment", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_feedback_message_id", "assistant_feedback", ["message_id"])
        op.create_index("ix_assistant_feedback_session_id", "assistant_feedback", ["session_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("assistant_feedback"):
        op.drop_table("assistant_feedback")
    if inspector.has_table("assistant_messages"):
        op.drop_table("assistant_messages")
    if inspector.has_table("assistant_conversations"):
        op.drop_table("assistant_conversations")
