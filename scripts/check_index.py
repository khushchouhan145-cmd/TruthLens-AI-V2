"""Diagnostic script to inspect persisted RAG vector index and embedding model."""

import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "rag_engine" / "index"


def main() -> None:
    index_path = INDEX_DIR / "sklearn_index.pkl"
    model_path = INDEX_DIR / "embedding_model.pkl"

    print("=== INDEX FILE ===")
    print(f"Path: {index_path}")
    print(f"Exists: {index_path.exists()}")

    if index_path.exists():
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        embeddings = data.get("embeddings")
        if embeddings is not None:
            dim = embeddings.shape[1] if len(embeddings) > 0 else "N/A"
            print(f"Vector count: {len(embeddings)}")
            print(f"Dimension: {dim}")

    print()
    print("=== EMBEDDING MODEL FILE ===")
    print(f"Path: {model_path}")
    print(f"Exists: {model_path.exists()}")

    if model_path.exists():
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
        svd = pipeline.named_steps["truncatedsvd"]
        print(f"Fitted: {hasattr(svd, 'components_')}")
        print(f"Dimension: {svd.components_.shape[0]}")
        print(f"n_components param: {svd.n_components}")


if __name__ == "__main__":
    main()
