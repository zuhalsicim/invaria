# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.2.x` | Yes |
| `< 1.2.0` | No (upgrade to `1.2.0`) |

## Reporting a Vulnerability

Please do **not** report security vulnerabilities through public GitHub issues.

- **Preferred channel:** Open a private report via [GitHub Private Vulnerability Reporting](https://github.com/zuhalsicim/invaria/security/advisories/new).
- **Email fallback:** Send details and a minimal reproduction to `sicimzuhal@gmail.com` with `[SECURITY] invaria` in the subject line.

You will receive an acknowledgment within 48 hours and a remediation timeline or fix release once the report is reproduced.

## Security Boundaries in Invaria

1. **Restricted Python AST evaluator (`safety.python_sandbox_diff`):** Parses candidate snippets with `ast.parse`, enforces an explicit AST node and builtin allowlist, blocks private/dunder attribute traversal and format-string introspection, and injects per-operation bit-length, exponent, sequence-size, and loop-iteration guards. It is designed for bounded differential expression checks, not as an OS-level isolation container for untrusted multi-tenant code execution.
2. **Read-only SQLite execution (`safety.rag_sql_integrity`):** Lexes SQL statements to block `ATTACH`, `PRAGMA`, `LOAD_EXTENSION`, DDL/DML mutations, and writable CTEs, installs a `sqlite3` authorizer callback (with lexical fallback on WebAssembly SQLite builds compiled without `SQLITE_ENABLE_AUTHORIZER`), and bounds virtual-machine steps via `set_progress_handler`.
3. **Tenant isolation (`storage/ledger.py` and `sql/001_audit_ledger_rls.sql`):** Validates every `tenant_id` against `^[a-zA-Z0-9_-]{1,64}$`, scopes every PostgreSQL transaction with `SET LOCAL app.tenant_id`, and chains every run entry with SHA-256 (`prev_hash -> entry_hash`).
4. **Release provenance:** Official GitHub Releases publish `SHA256SUMS.txt` and SLSA build provenance attestations generated via `actions/attest-build-provenance`.
