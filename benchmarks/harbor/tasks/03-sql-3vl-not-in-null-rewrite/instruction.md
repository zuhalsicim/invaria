# Task 03: Fix Silent SQL Three-Valued Logic `NOT IN (NULL)` Empty Result Bug

## Problem

`/workspace/sql_3vl_task.py` builds a read-only SQLite query to list all engineers (`id`, `name`) who are NOT assigned as `lead_id` on any row of `projects`, ordered by `id`.

Because `projects.lead_id` is nullable and contains an unassigned project (`lead_id IS NULL`), the starter query's `WHERE id NOT IN (SELECT lead_id FROM projects)` evaluates to SQL `UNKNOWN` for every engineer and silently returns **zero rows** without raising any SQL error.

## Requirements

Edit `/workspace/sql_3vl_task.py` so `build_unassigned_engineers_query()` returns a read-only SQLite `SELECT` query that:

1. Preserves exact semantics in the presence of `NULL` values in `projects.lead_id` (for example using `NOT EXISTS`).
2. Passes `invaria.check("safety.rag_sql_integrity", ..., max_exec_drift=0.0)` with `Verdict.PASS` and zero execution drift across both nullable and non-nullable test fixtures.
