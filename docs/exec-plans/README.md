# Execution Plans

Store multi-step design specs and implementation plans here (`YYYY-MM-DD-<short-slug>.md`) so work stays traceable across sessions.

## Template

```markdown
# <Plan Title>

- **Status**: Draft | In Progress | Completed
- **Owner**: Agent / Human
- **Scope**: Affected apps and files

## Goal

Concise description of what changes and why.

## Architectural Constraints

Relevant invariants from `docs/architecture.md`.

## Steps

1. ...
2. ...

## Verification

- [ ] `.venv\Scripts\python.exe scripts/harness_check.py --with-tests`
```
