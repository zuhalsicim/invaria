-- Copyright 2026 Zuhal Karadavut
-- SPDX-License-Identifier: Apache-2.0
-- Production PostgreSQL 16 Multi-Tenant Tamper-Evident Audit Ledger Schema
-- Unifies tenant-guard (PostgreSQL RLS) and verified-bio-ledger (SHA-256 hash chaining).

CREATE TABLE IF NOT EXISTS invaria_runs (
    seq BIGSERIAL NOT NULL,
    run_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id ~ '^[a-zA-Z0-9_-]{1,64}$'),
    suite_name TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('PASS', 'HOLD', 'INSUFFICIENT_POWER', 'FAIL')),
    report_json JSONB NOT NULL,
    prev_hash CHAR(64) NOT NULL,
    entry_hash CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, run_id),
    UNIQUE (tenant_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_invaria_runs_tenant_seq
    ON invaria_runs (tenant_id, seq ASC);

CREATE INDEX IF NOT EXISTS idx_invaria_runs_tenant_created
    ON invaria_runs (tenant_id, created_at DESC);

ALTER TABLE invaria_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE invaria_runs FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON invaria_runs;
CREATE POLICY tenant_isolation_policy ON invaria_runs
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
