"""initial schema

Revision ID: 8ac44c79c7a9
Revises:
Create Date: 2026-04-27 16:04:52.841735

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8ac44c79c7a9'
down_revision: Union[str, None] = None
branch_labels: Union[Sequence[str], None] = None
depends_on: Union[Sequence[str], None] = None


def upgrade() -> None:
    # Create schema if needed
    op.execute("CREATE SCHEMA IF NOT EXISTS public")

    # transactions table
    op.create_table(
        'transactions',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('sender_name', sa.String(length=255), nullable=False),
        sa.Column('receiver_name', sa.String(length=255), nullable=False),
        sa.Column('amount', sa.Float(), nullable=False),
        sa.Column('currency', sa.String(length=3), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('sender_account', sa.String(length=255), nullable=True),
        sa.Column('receiver_account', sa.String(length=255), nullable=True),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('metadata_json', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_transactions_created_at'), 'transactions', ['created_at'], unique=False)

    # analysis_jobs table
    op.create_table(
        'analysis_jobs',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('transaction_id', sa.String(length=36), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=True),
        sa.Column('current_stage', sa.String(length=50), nullable=True),
        sa.Column('priority', sa.String(length=10), nullable=True),
        sa.Column('progress_pct', sa.Integer(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['transaction_id'], ['transactions.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_analysis_jobs_transaction_id', 'analysis_jobs', ['transaction_id'], unique=False)
    op.create_index(op.f('ix_analysis_jobs_created_at'), 'analysis_jobs', ['created_at'], unique=False)

    # audit_reports table
    op.create_table(
        'audit_reports',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('job_id', sa.String(length=36), nullable=False),
        sa.Column('transaction_id', sa.String(length=36), nullable=False),
        sa.Column('risk_score', sa.Integer(), nullable=False),
        sa.Column('risk_level', sa.String(length=10), nullable=False),
        sa.Column('executive_summary', sa.Text(), nullable=True),
        sa.Column('entity_analysis', sa.Text(), nullable=True),
        sa.Column('risk_factors_json', sa.JSON(), nullable=True),
        sa.Column('regulatory_references_json', sa.JSON(), nullable=True),
        sa.Column('recommended_actions_json', sa.JSON(), nullable=True),
        sa.Column('full_report_text', sa.Text(), nullable=True),
        sa.Column('entities_json', sa.JSON(), nullable=True),
        sa.Column('risk_assessment_json', sa.JSON(), nullable=True),
        sa.Column('generated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.ForeignKeyConstraint(['job_id'], ['analysis_jobs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_audit_reports_transaction_id', 'audit_reports', ['transaction_id'], unique=False)
    op.create_index(op.f('ix_audit_reports_generated_at'), 'audit_reports', ['generated_at'], unique=False)

    # entity_records table
    op.create_table(
        'entity_records',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('transaction_id', sa.String(length=36), nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('entity_type', sa.String(length=20), nullable=False),
        sa.Column('jurisdiction', sa.String(length=100), nullable=True),
        sa.Column('sanctions_hit', sa.Boolean(), nullable=True),
        sa.Column('pep_hit', sa.Boolean(), nullable=True),
        sa.Column('risk_flags_json', sa.JSON(), nullable=True),
        sa.Column('enriched_data_json', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_entity_records_transaction_id', 'entity_records', ['transaction_id'], unique=False)
    op.create_index('ix_entity_records_name', 'entity_records', ['name'], unique=False)
    op.create_index(op.f('ix_entity_records_created_at'), 'entity_records', ['created_at'], unique=False)

    # job_progress table (for WebSocket progress tracking)
    op.create_table(
        'job_progress',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('job_id', sa.String(length=36), nullable=False),
        sa.Column('stage', sa.String(length=50), nullable=False),
        sa.Column('progress_pct', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.ForeignKeyConstraint(['job_id'], ['analysis_jobs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_job_progress_job_id', 'job_progress', ['job_id'], unique=False)
    op.create_index(op.f('ix_job_progress_created_at'), 'job_progress', ['created_at'], unique=False)


def downgrade() -> None:
    op.drop_table('job_progress')
    op.drop_table('entity_records')
    op.drop_table('audit_reports')
    op.drop_table('analysis_jobs')
    op.drop_table('transactions')
