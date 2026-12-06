"""core.nlp - NLP preprocessing module for TruthLens AI."""

from .preprocessing import PreprocessedText, TextPreprocessor, preprocess_claim

__all__ = [
    "PreprocessedText",
    "TextPreprocessor",
    "preprocess_claim",
]