import logging
import os
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import numpy as np
from django.conf import settings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

logger = logging.getLogger(__name__)

INDEX_DIR = Path(getattr(settings, "RAG_INDEX_DIR", "rag_engine/index"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL_NAME = getattr(settings, "RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
USE_SENTENCE_TRANSFORMERS = getattr(settings, "RAG_USE_SENTENCE_TRANSFORMERS", False)

EMBEDDING_MODEL_PATH = INDEX_DIR / "embedding_model.pkl"


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts to embeddings."""
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return embedding dimension."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return model identifier."""
        pass


class TFIDFEmbeddingModel(EmbeddingModel):
    """TF-IDF + SVD embedding model (pure Python, no DLL dependencies)."""

    def __init__(self, n_components: int = 384):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.normalizer = Normalizer(copy=False)
        self.pipeline = make_pipeline(self.vectorizer, self.svd, self.normalizer)
        self._fitted = False
        self._actual_components = n_components

    def fit(self, texts: List[str]) -> "TFIDFEmbeddingModel":
        """Fit the TF-IDF + SVD pipeline on corpus."""
        logger.info("Fitting TF-IDF + SVD on %d texts", len(texts))
        
        # Fit vectorizer first to get vocabulary
        self.vectorizer.fit(texts)
        n_features = len(self.vectorizer.vocabulary_)
        
        # Adjust n_components to not exceed n_features - 1
        actual_components = min(self.n_components, max(1, n_features - 1))
        if actual_components != self.n_components:
            logger.info("Adjusting n_components from %d to %d (n_features=%d)", 
                       self.n_components, actual_components, n_features)
            self.svd = TruncatedSVD(n_components=actual_components, random_state=42)
            self.normalizer = Normalizer(copy=False)
            self.pipeline = make_pipeline(self.vectorizer, self.svd, self.normalizer)
        
        self.pipeline.fit(texts)
        # Get actual output dimension from fitted SVD components
        self._actual_components = self.pipeline.named_steps["truncatedsvd"].components_.shape[0]
        self._fitted = True
        return self

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Model must be fitted before encoding")
        embeddings = self.pipeline.transform(texts)
        return embeddings.astype(np.float32)

    def get_dimension(self) -> int:
        return self._actual_components

    def get_model_name(self) -> str:
        return f"tfidf-svd-{self.n_components}"

    def save(self, path: Path) -> None:
        """Save fitted pipeline."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)
        logger.info("Saved TF-IDF model to %s", path)

    @classmethod
    def load(cls, path: Path) -> "TFIDFEmbeddingModel":
        """Load fitted pipeline."""
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        model = cls.__new__(cls)
        model.pipeline = pipeline
        model.n_components = pipeline.named_steps["truncatedsvd"].n_components
        model.vectorizer = pipeline.named_steps["tfidfvectorizer"]
        model.svd = pipeline.named_steps["truncatedsvd"]
        model.normalizer = pipeline.named_steps["normalizer"]
        model._fitted = True
        # Get actual output dimension from fitted SVD components
        model._actual_components = pipeline.named_steps["truncatedsvd"].components_.shape[0]
        logger.info("Loaded TF-IDF model from %s", path)
        return model


class SentenceTransformerEmbeddingModel(EmbeddingModel):
    """Sentence Transformers embedding model (requires torch)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._dimension = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info("Loaded SentenceTransformer model: %s (dim=%d)", self.model_name, self._dimension)
            except Exception as e:
                logger.error("Failed to load SentenceTransformer: %s", e)
                raise

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def get_dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        return self._dimension

    def get_model_name(self) -> str:
        return f"sentence-transformers/{self.model_name}"


_embedding_model_instance: Optional[EmbeddingModel] = None


def get_embedding_model(force_reload: bool = False, expected_dimension: Optional[int] = None) -> EmbeddingModel:
    """Get or create the embedding model instance.
    
    Args:
        force_reload: Force creation of new model
        expected_dimension: If provided, try to load a saved model with this dimension
    """
    global _embedding_model_instance

    # If we have a cached instance and no force_reload, validate it
    if _embedding_model_instance is not None and not force_reload:
        # If expected_dimension is provided, validate the cached model
        if expected_dimension is not None:
            # Check if model is fitted
            if not getattr(_embedding_model_instance, '_fitted', False):
                logger.warning("Cached embedding model is not fitted, will reload")
            # Check if dimension matches
            elif _embedding_model_instance.get_dimension() != expected_dimension:
                logger.warning("Cached model dimension (%d) != expected (%d), will reload", 
                              _embedding_model_instance.get_dimension(), expected_dimension)
            else:
                # Cached model is valid
                return _embedding_model_instance
        else:
            # No expected_dimension check, return cached if available
            return _embedding_model_instance

    # Try to load saved model first (for fresh process persistence)
    if expected_dimension is not None and EMBEDDING_MODEL_PATH.exists():
        try:
            logger.info("Attempting to load saved embedding model from %s", EMBEDDING_MODEL_PATH)
            _embedding_model_instance = TFIDFEmbeddingModel.load(EMBEDDING_MODEL_PATH)
            if _embedding_model_instance.get_dimension() == expected_dimension:
                logger.info("Loaded saved embedding model (dim=%d)", _embedding_model_instance.get_dimension())
                return _embedding_model_instance
            else:
                logger.warning("Saved model dimension (%d) != expected (%d), will create new", 
                              _embedding_model_instance.get_dimension(), expected_dimension)
        except Exception as e:
            logger.warning("Failed to load saved embedding model: %s", e)

    if USE_SENTENCE_TRANSFORMERS:
        try:
            _embedding_model_instance = SentenceTransformerEmbeddingModel()
            logger.info("Using SentenceTransformer embedding model")
        except Exception as e:
            logger.warning("SentenceTransformer unavailable, falling back to TF-IDF: %s", e)
            _embedding_model_instance = TFIDFEmbeddingModel()
    else:
        _embedding_model_instance = TFIDFEmbeddingModel()
        logger.info("Using TF-IDF embedding model")

    return _embedding_model_instance