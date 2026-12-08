import logging
import pickle
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from django.conf import settings

from .embeddings import get_embedding_model, EMBEDDING_MODEL_PATH
from .vector_index import get_vector_index

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = getattr(settings, "RAG_SIMILARITY_THRESHOLD", 0.7)
MAX_EVIDENCE = getattr(settings, "RAG_MAX_EVIDENCE", 5)


@dataclass
class Evidence:
    """Represents a piece of evidence from the corpus."""
    title: str
    url: str
    published_at: str
    similarity_score: float
    source: str = "BBC News"
    description: str = ""
    thumbnail_url: str = ""
    content_type: str = "rss_summary"

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "published_at": self.published_at,
            "similarity_score": round(self.similarity_score, 4),
            "source": self.source,
            "description": self.description[:500] if self.description else "",
            "thumbnail_url": self.thumbnail_url,
            "content_type": self.content_type,
        }


def build_corpus_texts() -> List[dict]:
    """Build corpus from stored articles."""
    from news_storage.models import Article

    articles = Article.objects.all().order_by("-published_at")
    corpus = []
    for article in articles:
        text = f"{article.title}. {article.description}"
        corpus.append({
            "text": text,
            "title": article.title,
            "url": article.url,
            "published_at": article.published_at.isoformat() if article.published_at else "",
            "source": article.source,
            "description": article.description,
            "thumbnail_url": article.thumbnail_url or "",
            "content_hash": article.content_hash,
        })
    return corpus


def _get_saved_index_dimension() -> Optional[int]:
    """Try to detect dimension from saved index."""
    try:
        import rag_engine.services.vector_index as vi
        if vi.SKLEARN_INDEX_PATH.exists():
            with open(vi.SKLEARN_INDEX_PATH, "rb") as f:
                data = pickle.load(f)
            embeddings = data.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                return embeddings.shape[1]
    except Exception as e:
        logger.debug("Could not detect saved index dimension: %s", e)
    return None


def _validate_index_compatibility(embedding_model, vector_index) -> bool:
    """Validate that embedding model and vector index are compatible."""
    if vector_index.size() == 0:
        return False
    model_dim = embedding_model.get_dimension()
    # Check if we can search with the model dimension
    try:
        test_embedding = embedding_model.encode(["test"], batch_size=1)
        if test_embedding.shape[1] != model_dim:
            return False
        return True
    except Exception as e:
        logger.warning("Index compatibility check failed: %s", e)
        return False


def build_index() -> dict:
    """Build or rebuild the vector index from stored articles."""
    corpus = build_corpus_texts()

    if not corpus:
        logger.warning("No articles found to index")
        return {"status": "empty", "indexed": 0}

    texts = [item["text"] for item in corpus]
    metadata = [
        {
            "title": item["title"],
            "url": item["url"],
            "published_at": item["published_at"],
            "source": item["source"],
            "description": item["description"],
            "thumbnail_url": item["thumbnail_url"],
            "content_hash": item["content_hash"],
        }
        for item in corpus
    ]

    embedding_model = get_embedding_model()
    if hasattr(embedding_model, "fit"):
        logger.info("Fitting embedding model on corpus")
        embedding_model.fit(texts)

    embeddings = embedding_model.encode(texts, batch_size=32)

    vector_index = get_vector_index(embeddings.shape[1])
    vector_index.rebuild(embeddings, metadata)
    vector_index.save()

    # Save embedding model as synchronized pair
    try:
        embedding_model.save(EMBEDDING_MODEL_PATH)
        logger.info("Saved embedding model to %s", EMBEDDING_MODEL_PATH)
    except Exception as e:
        logger.warning("Failed to save embedding model: %s", e)

    logger.info("Built index with %d articles", len(corpus))
    return {"status": "success", "indexed": len(corpus)}


def retrieve_evidence(query: str, k: int = MAX_EVIDENCE, threshold: float = SIMILARITY_THRESHOLD) -> List[Evidence]:
    """Retrieve relevant evidence for a query."""
    if not query or not query.strip():
        return []

    # First, try to detect saved index dimension
    saved_dim = _get_saved_index_dimension()
    
    # Get embedding model with expected dimension (will load saved model if available)
    embedding_model = get_embedding_model(expected_dimension=saved_dim)
    vector_index = get_vector_index(embedding_model.get_dimension())

    # Validate compatibility before retrieval
    if vector_index.size() == 0 or not _validate_index_compatibility(embedding_model, vector_index):
        logger.warning("Vector index is empty or incompatible, attempting to rebuild")
        build_index()
        # Re-get with new dimension
        embedding_model = get_embedding_model()
        vector_index = get_vector_index(embedding_model.get_dimension())
        if vector_index.size() == 0 or not _validate_index_compatibility(embedding_model, vector_index):
            logger.error("Failed to build compatible index")
            return []

    query_embedding = embedding_model.encode([query], batch_size=1)
    distances, indices = vector_index.search(query_embedding, k=k * 2)

    if len(distances) == 0:
        return []

    evidence = []
    for dist, idx in zip(distances, indices):
        if idx < 0:
            continue

        similarity = float(1.0 - dist)
        if similarity < threshold:
            continue

        meta = vector_index.get_metadata(int(idx))
        if meta is None:
            continue

        evidence.append(Evidence(
            title=meta.get("title", ""),
            url=meta.get("url", ""),
            published_at=meta.get("published_at", ""),
            similarity_score=similarity,
            source=meta.get("source", "BBC News"),
            description=meta.get("description", ""),
            thumbnail_url=meta.get("thumbnail_url", ""),
            content_type="rss_summary",
        ))

        if len(evidence) >= k:
            break

    logger.info("Retrieved %d evidence items for query (threshold=%.2f)", len(evidence), threshold)
    return evidence


def format_evidence(evidence: List[Evidence]) -> str:
    """Format evidence for LLM context."""
    if not evidence:
        return "No relevant evidence found in the BBC News corpus."

    lines = ["Retrieved evidence from BBC News RSS summaries:"]
    for i, ev in enumerate(evidence, 1):
        lines.append(f"\n[{i}] Title: {ev.title}")
        lines.append(f"    URL: {ev.url}")
        lines.append(f"    Published: {ev.published_at}")
        lines.append(f"    Similarity: {ev.similarity_score:.4f}")
        if ev.description:
            lines.append(f"    Summary: {ev.description[:300]}")
        lines.append(f"    Note: This is an RSS summary, not full article content.")

    lines.append("\n---\nNote: The above are RSS feed summaries from BBC News. They may not contain full article details.")
    return "\n".join(lines)