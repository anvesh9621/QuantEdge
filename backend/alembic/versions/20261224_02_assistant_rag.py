"""Assistant RAG document and chunk tables

Revision ID: 20261224_02
Revises: 20261224_01
Create Date: 2026-12-24
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261224_02"
down_revision: Union[str, Sequence[str], None] = "20261224_01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("assistant_documents"):
        op.create_table(
            "assistant_documents",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("slug", sa.String(length=120), nullable=False),
            sa.Column("title", sa.String(length=255), nullable=False),
            sa.Column("source_name", sa.String(length=255), nullable=False),
            sa.Column("source_url", sa.String(length=500), nullable=True),
            sa.Column("source_type", sa.String(length=64), nullable=False),
            sa.Column("category", sa.String(length=64), nullable=False),
            sa.Column("language", sa.String(length=16), nullable=False),
            sa.Column("access_scope", sa.String(length=32), nullable=False),
            sa.Column("owner_session_id", sa.String(length=64), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False),
            sa.Column("content_hash", sa.String(length=64), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("published_at", sa.DateTime(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_documents_slug", "assistant_documents", ["slug"])
        op.create_index("ix_assistant_documents_category", "assistant_documents", ["category"])
        op.create_index("ix_assistant_documents_access_scope", "assistant_documents", ["access_scope"])
        op.create_index("ix_assistant_documents_owner_session_id", "assistant_documents", ["owner_session_id"])
        op.create_index("ix_assistant_documents_status", "assistant_documents", ["status"])

    if not inspector.has_table("assistant_document_chunks"):
        op.create_table(
            "assistant_document_chunks",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column(
                "document_id",
                sa.String(length=36),
                sa.ForeignKey("assistant_documents.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("chunk_index", sa.Integer(), nullable=False),
            sa.Column("section_heading", sa.String(length=255), nullable=True),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("token_estimate", sa.Integer(), nullable=False),
            sa.Column("embedding_json", sa.JSON(), nullable=True),
            sa.Column("embedding_model", sa.String(length=100), nullable=True),
            sa.Column("embedding_dim", sa.Integer(), nullable=True),
            sa.Column("chunk_metadata", sa.JSON(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index(
            "ix_assistant_document_chunks_document_id",
            "assistant_document_chunks",
            ["document_id"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("assistant_document_chunks"):
        op.drop_table("assistant_document_chunks")
    if inspector.has_table("assistant_documents"):
        op.drop_table("assistant_documents")
