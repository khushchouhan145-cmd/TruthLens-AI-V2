# AGENTS.md — TruthLens AI V2

TruthLens AI V2 is a Django 6.1 RAG-based news claim verification system that ingests BBC News RSS summaries, builds a local vector index, and verifies user claims via a two-stage LLM pipeline.

> This file is the **map, not the manual**. Keep it concise; place detailed specifications in `docs/`.

---

## Quick Commands

Use the project virtual environment (`.venv\Scripts\python.exe` on Windows):

| Purpose | Command |
| :--- | :--- |
| Harness + invariant check | `.venv\Scripts\python.exe scripts/harness_check.py` |
| Full verification (harness + tests) | `.venv\Scripts\python.exe scripts/harness_check.py --with-tests` |
| Django system check | `.venv\Scripts\python.exe manage.py check` |
| Run test suite | `.venv\Scripts\python.exe manage.py test` |
| Fetch BBC RSS articles | `.venv\Scripts\python.exe manage.py fetch_bbc` |
| Build/rebuild vector index | `.venv\Scripts\python.exe manage.py build_index` |
| Verify claim via CLI | `.venv\Scripts\python.exe manage.py verify_claim "<claim>" --mock` |
| Inspect persisted index | `.venv\Scripts\python.exe scripts/check_index.py` |
| Start local dev server | `.venv\Scripts\python.exe manage.py runserver` |

---

## Repository Map

- `truthlens/` — Django project settings, root URLconf, WSGI/ASGI entrypoints.
- `news_storage/` — `Article` model and deduplicated persistence (`services/storage.py`).
- `news_collector/` — BBC RSS feed fetcher/parser (`services/rss_fetcher.py`, `fetch_bbc` command).
- `core/nlp/` — News-safe text preprocessing (`preprocessing.py`) preserving negations, quantifiers, numbers, and dates.
- `rag_engine/` — Embeddings, vector index (`sklearn` / optional `FAISS`), retrieval, LLM client, and two-stage claim verification (`services/`).
- `core/` — Web UI (`templates/index.html`, `static/`) and API endpoint (`POST /api/verify/`).
- `verification/` — Empty reserved Django app (all active verification logic lives in `rag_engine/services/verification.py`).
- `scripts/` — Operational/diagnostic scripts and harness invariant checker (`harness_check.py`).
- `docs/` — Single source of truth for architecture, conventions, harness controls, and execution plans.
- `.agents/` — Antigravity IDE workspace rules and skills.

---

## Deep Documentation

- [Architecture & Dependency Boundaries](docs/architecture.md)
- [Code Structure & Conventions](docs/conventions.md)
- [Harness Engineering & Sensors](docs/harness.md)
- [Execution Plans](docs/exec-plans/README.md)

---

## Hard Boundaries & Invariants

1. **Respect Layer Dependencies**:
   - `news_storage` must not import `news_collector`, `rag_engine`, or `core`.
   - `news_collector` may import `news_storage`, not `rag_engine` or `core`.
   - `core.nlp` must remain pure Python/stdlib (no Django models/views or `rag_engine` imports).
2. **Test Isolation**:
   - Any test touching embeddings or vector indices must inherit `TempIndexTestCase` and call `super().setUp()` so `rag_engine/index/` is never overwritten during tests.
   - LLM key tests must use `@override_settings(NVIDIA_API_KEY=None)` instead of assuming `.env` is unset.
3. **LLM Mock Safety**:
   - `MockLLMClient` must only be instantiated via `force_mock=True` (never cached into `_llm_client_instance`).
4. **Repository Hygiene**:
   - Never leave ad-hoc `debug_*.py`, `fix_*.py`, `repair_*.py`, or `test_*.py` scripts at the repository root. Place diagnostic utilities in `scripts/` and real tests in each app's `tests.py`.
   - Never commit `.env`, `db.sqlite3`, `logs/`, or `rag_engine/index/`.

---

## Standard Agent Work Loop

1. **Orient**: Read this file and the relevant `docs/` file before modifying code.
2. **Plan**: For multi-step changes, record or update an execution plan in `docs/exec-plans/`.
3. **Implement**: Keep changes scoped to the owning app and preserve factual NLP behavior and docstrings.
4. **Verify**: Run `.venv\Scripts\python.exe scripts/harness_check.py --with-tests` after final edits and confirm all checks pass.
