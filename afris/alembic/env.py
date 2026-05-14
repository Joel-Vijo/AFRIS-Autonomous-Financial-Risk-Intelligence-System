"""
Alembic environment configuration for AFRIS.
Handles async SQLAlchemy engine and database migrations.

To use:
  # Generate initial migration
  alembic revision -m "initial schema"

  # Apply migrations
  alembic upgrade head

  # Autogenerate migrations (requires running database)
  alembic revision --autogenerate -m "description"
"""
from __future__ import annotations

import asyncio
import sys
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import MetaData, Table, Column, String, Integer, Float, DateTime, Text, Boolean, JSON, ForeignKey, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.engine import Connection
from alembic import context

# This is the Alembic Config object
config = context.config

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import settings first
from core.config import settings

# Set database URL from settings (convert async URL to sync for Alembic)
database_url_sync = settings.database_url.replace(
    "postgresql+asyncpg", "postgresql"
)
config.set_main_option("sqlalchemy.url", database_url_sync)

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


# Define models locally to avoid import issues
metadata = MetaData(schema="public")

# TransactionModel
Table(
    "transactions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("sender_name", String(255), nullable=False),
    Column("receiver_name", String(255), nullable=False),
    Column("amount", Float, nullable=False),
    Column("currency", String(3), nullable=False),
    Column("description", Text, default=""),
    Column("sender_account", String(255), default=""),
    Column("receiver_account", String(255), default=""),
    Column("timestamp", DateTime(timezone=True), nullable=False),
    Column("metadata_json", JSON, default={}),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# AnalysisJobModel
Table(
    "analysis_jobs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("transaction_id", String(36), ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False),
    Column("status", String(20), default="queued"),
    Column("current_stage", String(50), nullable=True),
    Column("priority", String(10), default="normal"),
    Column("progress_pct", Integer, default=0),
    Column("error_message", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("completed_at", DateTime(timezone=True), nullable=True),
)

# AuditReportModel
Table(
    "audit_reports",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("job_id", String(36), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False),
    Column("transaction_id", String(36), nullable=False, index=True),
    Column("risk_score", Integer, nullable=False),
    Column("risk_level", String(10), nullable=False),
    Column("executive_summary", Text, default=""),
    Column("entity_analysis", Text, default=""),
    Column("risk_factors_json", JSON, default=[]),
    Column("regulatory_references_json", JSON, default=[]),
    Column("recommended_actions_json", JSON, default=[]),
    Column("full_report_text", Text, default=""),
    Column("entities_json", JSON, default={}),
    Column("risk_assessment_json", JSON, default={}),
    Column("generated_at", DateTime(timezone=True), server_default=func.now()),
)

# EntityRecordModel
Table(
    "entity_records",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("transaction_id", String(36), nullable=False, index=True),
    Column("name", String(255), nullable=False, index=True),
    Column("entity_type", String(20), nullable=False),
    Column("jurisdiction", String(100), nullable=True),
    Column("sanctions_hit", Boolean, default=False),
    Column("pep_hit", Boolean, default=False),
    Column("risk_flags_json", JSON, default=[]),
    Column("enriched_data_json", JSON, default={}),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# Model's MetaData object for 'autogenerate' support
target_metadata = metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
        version_table_schema="public",
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=True,
        version_table_schema="public",
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations in 'online' mode with async engine."""
    connectable = create_async_engine(
        settings.database_url,
        poolclass=None,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    # Create a new event loop for async operations
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run_async_migrations())
    finally:
        loop.close()


# Note: do not call migration functions at module level
# Alembic will invoke run_migrations_offline() or run_migrations_online() as needed
