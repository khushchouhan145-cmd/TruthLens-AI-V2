import json
import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)

INDEX_DIR = Path(getattr(settings, "RAG_INDEX_DIR", "rag_engine/index"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.json"
SKLEARN_INDEX_PATH = INDEX_DIR / "sklearn_index.pkl"
SKLEARN_METADATA_PATH = INDEX_DIR / "sklearn_metadata.json"

USE_FAISS = getattr(settings, "RAG_USE_FAISS", False)


class VectorIndex(ABC):
    """Abstract base class for vector indices."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Add embeddings with metadata."""
        pass

    @abstractmethod
    def search(self, query_embedding: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Search for top-k similar vectors. Returns (distances, indices)."""
        pass

    @abstractmethod
    def save(self) -> None:
        """Persist index to disk."""
        pass

    @abstractmethod
    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        pass

    @abstractmethod
    def get_metadata(self, index: int) -> Optional[Dict[str, Any]]:
        """Get metadata for a given index."""
        pass

    @abstractmethod
    def size(self) -> int:
        """Return number of vectors in index."""
        pass

    @abstractmethod
    def rebuild(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Rebuild index from scratch."""
        pass


class FAISSVectorIndex(VectorIndex):
    """FAISS IndexFlatIP (cosine similarity with normalized vectors)."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = None
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        if self.index is None:
            try:
                import faiss
                self.index = faiss.IndexFlatIP(self.dimension)
            except Exception as e:
                logger.error("FAISS not available: %s", e)
                raise

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}")

        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata)
        logger.debug("Added %d vectors to FAISS index", len(embeddings))

    def search(self, query_embedding: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if self.index is None or self.index.ntotal == 0:
            return np.array([]), np.array([])

        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding.astype(np.float32), k)
        return distances[0], indices[0]

    def save(self) -> None:
        if self.index is None:
            return
        try:
            import faiss
            FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "w") as f:
                json.dump(self.metadata, f)
            logger.info("Saved FAISS index (%d vectors) to %s", self.index.ntotal, FAISS_INDEX_PATH)
        except Exception as e:
            logger.error("Failed to save FAISS index: %s", e)
            raise

    def load(self) -> bool:
        try:
            import faiss
            if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
                return False
            self.index = faiss.read_index(str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "r") as f:
                self.metadata = json.load(f)
            logger.info("Loaded FAISS index (%d vectors) from %s", self.index.ntotal, FAISS_INDEX_PATH)
            return True
        except Exception as e:
            logger.warning("Failed to load FAISS index: %s", e)
            return False

    def get_metadata(self, index: int) -> Optional[Dict[str, Any]]:
        if 0 <= index < len(self.metadata):
            return self.metadata[index]
        return None

    def size(self) -> int:
        return self.index.ntotal if self.index else 0

    def rebuild(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(embeddings.astype(np.float32))
            self.metadata = metadata
            logger.info("Rebuilt FAISS index with %d vectors", len(embeddings))
        except Exception as e:
            logger.error("Failed to rebuild FAISS index: %s", e)
            raise


class SklearnVectorIndex(VectorIndex):
    """scikit-learn NearestNeighbors fallback (pure Python)."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self._embeddings: Optional[np.ndarray] = None

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        from sklearn.neighbors import NearestNeighbors

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}")

        if self._embeddings is None:
            self._embeddings = embeddings.astype(np.float32)
            self.metadata = metadata
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings.astype(np.float32)])
            self.metadata.extend(metadata)

        self.index = NearestNeighbors(
            n_neighbors=min(50, len(self._embeddings)),
            metric="cosine",
            algorithm="brute",
        )
        self.index.fit(self._embeddings)
        logger.debug("Added %d vectors to sklearn index (total: %d)", len(embeddings), len(self._embeddings))

    def search(self, query_embedding: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if self.index is None or self._embeddings is None or len(self._embeddings) == 0:
            return np.array([]), np.array([])

        k = min(k, len(self._embeddings))
        distances, indices = self.index.kneighbors(query_embedding.astype(np.float32), n_neighbors=k)
        return distances[0], indices[0]

    def save(self) -> None:
        if self._embeddings is None:
            return
        SKLEARN_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SKLEARN_INDEX_PATH, "wb") as f:
            pickle.dump({"embeddings": self._embeddings, "metadata": self.metadata}, f)
        logger.info("Saved sklearn index (%d vectors) to %s", len(self._embeddings), SKLEARN_INDEX_PATH)

    def load(self) -> bool:
        try:
            if not SKLEARN_INDEX_PATH.exists():
                return False
            with open(SKLEARN_INDEX_PATH, "rb") as f:
                data = pickle.load(f)
            self._embeddings = data["embeddings"]
            self.metadata = data["metadata"]
            from sklearn.neighbors import NearestNeighbors
            self.index = NearestNeighbors(
                n_neighbors=min(50, len(self._embeddings)),
                metric="cosine",
                algorithm="brute",
            )
            self.index.fit(self._embeddings)
            logger.info("Loaded sklearn index (%d vectors) from %s", len(self._embeddings), SKLEARN_INDEX_PATH)
            return True
        except Exception as e:
            logger.warning("Failed to load sklearn index: %s", e)
            return False

    def get_metadata(self, index: int) -> Optional[Dict[str, Any]]:
        if 0 <= index < len(self.metadata):
            return self.metadata[index]
        return None

    def size(self) -> int:
        return len(self._embeddings) if self._embeddings is not None else 0

    def rebuild(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        from sklearn.neighbors import NearestNeighbors

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}")

        self._embeddings = embeddings.astype(np.float32)
        self.metadata = metadata
        self.index = NearestNeighbors(
            n_neighbors=min(50, len(self._embeddings)),
            metric="cosine",
            algorithm="brute",
        )
        self.index.fit(self._embeddings)
        logger.info("Rebuilt sklearn index with %d vectors", len(embeddings))


_vector_index_instance: Optional[VectorIndex] = None
_vector_index_dimension: Optional[int] = None


def _detect_saved_index_dimension() -> Optional[int]:
    """Try to detect dimension from saved index."""
    try:
        if SKLEARN_INDEX_PATH.exists():
            with open(SKLEARN_INDEX_PATH, "rb") as f:
                data = pickle.load(f)
            embeddings = data.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                return embeddings.shape[1]
    except Exception as e:
        logger.debug("Could not detect saved index dimension: %s", e)
    return None


def get_vector_index(dimension: int, force_reload: bool = False) -> VectorIndex:
    """Get or create the vector index instance."""
    global _vector_index_instance, _vector_index_dimension

    # If no explicit dimension given, try to detect from saved index
    if dimension == 384:  # default dimension
        detected_dim = _detect_saved_index_dimension()
        if detected_dim is not None:
            dimension = detected_dim
            logger.info("Detected saved index dimension: %d", dimension)

    if _vector_index_instance is not None and not force_reload and _vector_index_dimension == dimension:
        return _vector_index_instance

    if _vector_index_dimension != dimension:
        logger.info("Vector index dimension changed from %s to %d, forcing reload", _vector_index_dimension, dimension)
        _vector_index_instance = None
        _vector_index_dimension = dimension

    if USE_FAISS:
        try:
            _vector_index_instance = FAISSVectorIndex(dimension)
            if _vector_index_instance.load():
                logger.info("Loaded existing FAISS index")
                return _vector_index_instance
            logger.info("Using FAISS vector index (new)")
        except Exception as e:
            logger.warning("FAISS unavailable, falling back to sklearn: %s", e)
            _vector_index_instance = SklearnVectorIndex(dimension)
    else:
        _vector_index_instance = SklearnVectorIndex(dimension)
        if _vector_index_instance.load():
            logger.info("Loaded existing sklearn index")
            return _vector_index_instance
        logger.info("Using sklearn vector index (new)")

    return _vector_index_instance