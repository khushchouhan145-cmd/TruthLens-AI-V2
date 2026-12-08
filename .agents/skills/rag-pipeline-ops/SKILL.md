---
name: rag-pipeline-ops
description: >-
  Operate and inspect the TruthLens BBC RSS ingestion, vector index build, and claim verification CLI pipeline.
  Use this skill when fetching fresh articles, rebuilding the RAG index, or diagnosing index mismatches.
---

# RAG Pipeline Operations

Use these commands with the workspace virtual environment (`.venv\Scripts\python.exe`).

## Steps

1. Fetch latest BBC News RSS articles into `news_storage`:
   ```powershell
   .venv\Scripts\python.exe manage.py fetch_bbc
   ```
2. Build or rebuild the synchronized TF-IDF/SVD embedding model and vector index:
   ```powershell
   .venv\Scripts\python.exe manage.py build_index
   ```
3. Inspect persisted index vector count and dimensions:
   ```powershell
   .venv\Scripts\python.exe scripts/check_index.py
   ```
4. Smoke-test claim verification from the CLI (use `--mock` if `NVIDIA_API_KEY` is not configured):
   ```powershell
   .venv\Scripts\python.exe manage.py verify_claim "Global temperatures hit record highs" --mock
   ```
5. Verify claim input validation rules if editing `validate_claim_input`:
   ```powershell
   .venv\Scripts\python.exe scripts/check_claim_validation.py
   ```
