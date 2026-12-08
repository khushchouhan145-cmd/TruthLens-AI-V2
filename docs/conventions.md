# Code Structure & Conventions

## Directory Organization

```text
TruthLens-AI-V2/
├── AGENTS.md                  # Agent routing contract (map, not manual)
├── pyproject.toml             # Ruff, Black, Mypy, and Pytest configuration
├── manage.py                  # Django CLI entrypoint
├── requirements.txt           # Pinned dependency families
├── .agents/                   # Antigravity IDE rules and skills
│   ├── rules/                 # Always-on / contextual architectural rules
│   └── skills/                # Step-by-step operational & verification workflows
├── docs/                      # Single source of truth documentation
│   ├── architecture.md
│   ├── conventions.md
│   ├── harness.md
│   └── exec-plans/
├── scripts/                   # Developer & harness automation scripts
│   ├── harness_check.py       # Automated invariant & boundary checker
│   ├── check_index.py         # Index/embedding diagnostic script
│   └── check_claim_validation.py
├── truthlens/                 # Django settings & root URLs
├── core/                      # Web views, templates, and core/nlp
├── news_collector/            # RSS fetching & management command
├── news_storage/              # Article ORM model & storage service
├── rag_engine/                # Embeddings, vector index, retrieval, LLM & verification
├── verification/              # Reserved empty Django app
├── static/                    # CSS / JS assets
└── templates/                 # HTML templates
```

---

## Coding & Formatting Standards

- **Tooling Config**: Defined in [pyproject.toml](../pyproject.toml) (`ruff`, `black`, `mypy`, `pytest`).
- **Line Length**: Target 100–120 characters; keep functions focused and single-purpose with shallow nesting.
- **No Root Clutter**: Never place temporary debug scripts (`debug_*.py`, `fix_*.py`, `repair_*.py`, `test.json`, `test_*.py`) at the repository root. Put reusable diagnostics in `scripts/` and automated tests in `<app>/tests.py`.
- **Docstrings & Comments**: Preserve existing docstrings; document non-obvious invariants (why, not what).

---

## Testing Conventions

1. **Test Runner**:
   - Standard runner: `.venv\Scripts\python.exe manage.py test`
   - All RAG tests must inherit `TempIndexTestCase` (in `rag_engine/tests.py`) and **must call `super().setUp()`** when overriding `setUp()` so temporary index paths are isolated from `rag_engine/index/`.
2. **Environment Independence**:
   - Tests must never depend on values inside local `.env`. Use `@override_settings(...)` when testing missing or custom `NVIDIA_API_KEY` behavior.
3. **No Live Network or LLM Calls in Unit Tests**:
   - Mock RSS HTTP responses in `news_collector` tests and use `MockLLMClient` / `force_mock=True` in `rag_engine` tests.

---

## Secrets & Generated Artifacts

- `.env`, `db.sqlite3`, `logs/`, `rag_engine/index/`, and `.kilo/` are gitignored and must never be committed.
- Update `.env.example` whenever a new environment variable is added to `truthlens/settings.py`.
