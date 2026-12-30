---
trigger: always_on
description: Automatically record every work session with date, time, tasks, and verified results in logs/AI_WORK_LOG.md.
---

# AI Session Work Log Rule

Whenever the user starts a new task or work session in this workspace:

1. **Log Session Start:** At the start of the task (or before/alongside the first edit), append a new entry to `logs/AI_WORK_LOG.md` with:
   - **Timestamp:** Exact local date & time (`YYYY-MM-DD HH:MM +07:00`).
   - **Task / Goal:** Brief summary of what the user requested.
   - **Status:** `IN_PROGRESS`.
2. **Log Session Completion:** When the task finishes, update that entry in `logs/AI_WORK_LOG.md` with:
   - **End Timestamp:** Exact local date & time (`YYYY-MM-DD HH:MM +07:00`).
   - **Status:** `DONE` (or `PARTIAL` / `BLOCKED`).
   - **Files Changed:** Key files created/modified.
   - **Verification & Metrics:** Exact test results, command outcomes, and metrics observed (never fabricated).
3. Never delete previous entries; keep `logs/AI_WORK_LOG.md` as an append-only chronological audit trail for cross-referencing.
