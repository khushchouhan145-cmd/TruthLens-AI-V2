---
description: Enforce TruthLens AI V2 layer boundaries, test isolation, and repository hygiene.
---

# Architecture & Repository Boundaries

1. **Follow Dependency Direction** (see `docs/architecture.md`):
   - `news_storage` is a leaf app and must not import `news_collector`, `rag_engine`, or `core`.
   - `news_collector` may import `news_storage`, never `rag_engine` or `core`.
   - `core.nlp` must remain pure Python/stdlib with no Django model, view, or `rag_engine` imports.
   - Active verification logic lives in `rag_engine/services/verification.py`; do not split duplicate logic into the empty `verification/` app.
2. **Test Isolation**:
   - Subclasses of `TempIndexTestCase` in `rag_engine/tests.py` must call `super().setUp()` when overriding `setUp()`.
   - Tests validating missing API key errors must use `@override_settings(NVIDIA_API_KEY=None)`.
3. **Repository Hygiene**:
   - Do not create `debug_*.py`, `fix_*.py`, `repair_*.py`, `test_*.py`, or ad-hoc JSON files at the repository root. Place diagnostic utilities in `scripts/`.
4. **Verification Gate**:
   - After code or architecture changes, run `.venv\Scripts\python.exe scripts/harness_check.py --with-tests`.
