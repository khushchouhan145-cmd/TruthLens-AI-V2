# Architecture & Dependency Boundaries

TruthLens AI V2 is a modular Django 6.1 application implementing a Retrieval-Augmented Generation (RAG) pipeline for fact-checking claims against BBC News RSS summaries.

---

## End-to-End Pipeline

```mermaid
flowchart LR
    RSS["BBC RSS Feeds"] --> NC["news_collector (rss_fetcher)"]
    NC --> NS["news_storage (Article)"]
    NS --> IDX["rag_engine (embeddings + vector_index)"]
    UI["Web UI / POST /api/verify/ (core.views)"] --> NLP["core.nlp (preprocess_claim)"]
    NLP --> RET["rag_engine (retrieve_evidence)"]
    IDX --> RET
    RET --> VER["rag_engine (verify_claim -> classify + verdict)"]
    VER --> LLM["NVIDIAClient / MockLLMClient"]
    VER --> UI
```

---

## Module Responsibilities & Allowed Dependencies

| Layer / App | Owns | Allowed Project Imports |
| :--- | :--- | :--- |
| `news_storage` | `Article` ORM model, `save_articles`, `get_recent_articles` | None (leaf persistence layer) |
| `news_collector` | RSS HTTP fetch, date/HTML parsing, URL normalization, `content_hash`, `fetch_bbc` command | `news_storage` |
| `core.nlp` | `TextPreprocessor`, `preprocess_claim` (factual-safe normalization) | None (pure Python / stdlib) |
| `rag_engine` | `TFIDFEmbeddingModel` / `SentenceTransformerModel`, `SklearnVectorIndex` / `FAISSVectorIndex`, `retrieve_evidence`, `llm_client`, `verify_claim`, `build_index` & `verify_claim` commands | `news_storage`, `core.nlp` |
| `core` | `VerifyClaimView` (`POST /api/verify/`), `index` view, templates & static assets | `rag_engine`, `core.nlp` |
| `truthlens` | Django settings, root URL routing, WSGI/ASGI | Django config only |
| `verification` | Currently an empty reserved Django app (`models.py`, `views.py`, `tests.py` are stubs) | Do not split active verification logic out of `rag_engine` without a migration plan |

---

## Key Architectural Invariants

1. **Article Deduplication (`news_collector` + `news_storage`)**:
   - URLs are normalized (HTTPS, query/fragment stripped) before computing SHA-256 `content_hash = sha256(f"{title.strip().lower()}|{normalized_url}")`.
   - `save_articles()` handles both `content_hash` duplicates and `url` `IntegrityError` conflicts atomically, backfilling missing `thumbnail_url` when available.
2. **RSS Summary vs. Full Content Distinction**:
   - BBC RSS descriptions are stored in `Article.description`; `Article.content` remains separate (`None` unless full content exists).
   - Prompts in `rag_engine/services/verification.py` explicitly instruct the LLM to treat retrieved evidence as RSS summaries and state limitations.
3. **Synchronized Embedding & Index Pair (`rag_engine/index/`)**:
   - `TFIDFEmbeddingModel` (`embedding_model.pkl`) and `SklearnVectorIndex` (`sklearn_index.pkl`) are persisted and loaded as a synchronized pair.
   - `retrieve_evidence()` validates saved index dimension compatibility and automatically rebuilds via `build_index()` if empty or mismatched.
4. **Two-Stage Verification (`rag_engine/services/verification.py`)**:
   - Input validation (`validate_claim_input`) runs first (empty check, repeated characters, keyboard patterns).
   - Stage 1 (`classify_evidence`): classifies each retrieved evidence item as `Supporting`, `Contradicting`, or `Related / Relationship unclear`.
   - If evidence is both supporting and contradicting, or neither supporting nor contradicting, `verify_claim()` returns `Verdict.UNVERIFIED` without synthesizing a false verdict.
   - Stage 2: generates final `VERDICT`, `CONFIDENCE`, `EXPLANATION`, and `LIMITATIONS` via `LLMClient`.
5. **LLM Client Policy (`rag_engine/services/llm_client.py`)**:
   - `NVIDIAClient` reads `settings.NVIDIA_API_KEY` dynamically in `__init__` and `get_llm_client()` and raises `RuntimeError` when unconfigured.
   - `force_mock=True` returns a fresh `MockLLMClient` without polluting `_llm_client_instance`.
