---
description: Guardrails for TruthLens NLP preprocessing, RAG index synchronization, and LLM client safety.
---

# Django RAG & Fact-Checking Safety

1. **Preserve Factual Tokens in `core.nlp`**:
   - Never strip negations (`not`, `never`, `without`), quantifiers (`only`, `all`, `few`), numbers, currency, or dates in `core/nlp/preprocessing.py`.
2. **Keep Embedding Model & Vector Index Synchronized**:
   - `embedding_model.pkl` and `sklearn_index.pkl` in `rag_engine/index/` must always match in dimension and corpus build. Use `manage.py build_index` to rebuild together.
3. **LLM Client & Mock Safety**:
   - Never cache `MockLLMClient` into `_llm_client_instance`.
   - Only pass `force_mock=True` in tests, CLI `--mock`, or when `VerifyClaimView` explicitly detects unconfigured `NVIDIA_API_KEY`.
4. **RSS Summary Honesty**:
   - Keep `Article.description` (RSS summary) separate from `Article.content`, and preserve prompt disclaimers in `rag_engine/services/verification.py`.
