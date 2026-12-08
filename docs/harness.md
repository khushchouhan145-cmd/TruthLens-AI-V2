# Harness Engineering & Sensors (Antigravity + OpenAI Pattern)

This repository applies the **Harness Engineering** pattern (`Agent = Model + Harness`) tailored for **Antigravity IDE** and OpenAI-style agentic workflows.

---

## Two Pillars of the Harness

### 1. Feedforward Controls (Guides)

Guides steer agent behavior *before* code is edited:

- **`AGENTS.md`**: Compact root routing contract discovered by both Antigravity IDE and OpenAI Codex.
- **`docs/architecture.md` & `docs/conventions.md`**: Authoritative specifications for module boundaries, RAG invariants, and repo layout.
- **`docs/exec-plans/`**: Repo-local execution plans for multi-step features or refactors.
- **`.agents/rules/`**: Antigravity workspace rules automatically loaded by the IDE.
- **`.agents/skills/`**: On-demand Antigravity workflows (`verify-and-harness`, `rag-pipeline-ops`) with exact commands and validation steps.

### 2. Feedback Controls (Sensors)

Sensors verify outcomes *after* edits are made:

- **`scripts/harness_check.py`**: Fast structural and invariant sensor checking:
  1. Required harness files (`AGENTS.md`, `docs/`, `.agents/`, `pyproject.toml`) are present.
  2. Root directory contains no stray debug/fix/ad-hoc test scripts.
  3. Python AST import inspection confirms architectural layer boundaries (`news_storage`, `news_collector`, `core.nlp`, `rag_engine`, `core`) are respected.
  4. `TempIndexTestCase` subclasses in `rag_engine/tests.py` that override `setUp()` invoke `super().setUp()`.
  5. Optional `--with-tests` flag runs `manage.py check` and `manage.py test`.
- **`manage.py check`**: Django framework & configuration validation.
- **`manage.py test`**: Full automated unit and integration test suite.

---

## Running & Extending the Harness

Run the structural sensor alone:

```powershell
.venv\Scripts\python.exe scripts/harness_check.py
```

Run the full verification loop (structural sensor + Django check + Django tests):

```powershell
.venv\Scripts\python.exe scripts/harness_check.py --with-tests
```

When adding a new Django app, service boundary, or invariant:
1. Document the boundary in `docs/architecture.md`.
2. Add or update the AST/filesystem rule in `scripts/harness_check.py`.
3. Update `.agents/rules/` if the agent needs an explicit guardrail.
