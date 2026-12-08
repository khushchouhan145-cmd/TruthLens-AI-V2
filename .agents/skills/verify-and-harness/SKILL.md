---
name: verify-and-harness
description: >-
  Run the TruthLens AI V2 harness invariant checks, Django system check, and test suite.
  Use this skill after code edits, refactors, or before finishing any engineering task.
---

# Verify and Harness Check

Run the repo's feedforward/feedback sensors to verify architectural boundaries, root hygiene, and automated tests.

## Steps

1. Run the full harness check with tests from the workspace root:
   ```powershell
   .venv\Scripts\python.exe scripts/harness_check.py --with-tests
   ```
2. If only checking structural invariants and import boundaries (without running tests):
   ```powershell
   .venv\Scripts\python.exe scripts/harness_check.py
   ```
3. Confirm output reports all checks as `PASS` and `manage.py test` exits with code `0` (`OK`).
4. If an import boundary or test-isolation check fails, fix the offending module using `docs/architecture.md` and `docs/conventions.md` as the reference, then re-run step 1.
