"""NLP preprocessing module for TruthLens AI.

Provides news-safe text preprocessing that preserves factual information
while normalizing text for retrieval and analysis.
"""

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import List


@dataclass
class PreprocessedText:
    """Container for original and processed text versions."""
    original_text: str
    processed_text: str


class TextPreprocessor:
    """News-safe text preprocessor that preserves factual information.

    The normalizations applied (unicode, HTML decode, tag stripping, whitespace)
    are inherently safe for factual content like numbers, dates, currency,
    quoted text, hyphenated terms, and special words.
    """

    # Negation words that must be preserved
    NEGATION_WORDS = frozenset({
        "not", "no", "never", "neither", "nor", "none", "nothing",
        "nowhere", "cannot", "can't", "won't", "wouldn't", "shouldn't",
        "couldn't", "didn't", "doesn't", "don't", "isn't", "aren't",
        "wasn't", "weren't", "hasn't", "haven't", "hadn't", "mustn't",
        "mightn't", "needn't", "shan't", "without", "lacking", "devoid",
        "absent", "missing", "free", "void"
    })

    # Quantifier words that modify meaning
    QUANTIFIER_WORDS = frozenset({
        "only", "just", "merely", "solely", "exclusively", "simply",
        "barely", "hardly", "scarcely", "rarely", "seldom", "few",
        "little", "much", "many", "most", "all", "every", "each",
        "both", "either", "neither", "any", "some", "several"
    })

    # Temporal words
    TEMPORAL_WORDS = frozenset({
        "before", "after", "during", "since", "until", "while",
        "when", "then", "now", "today", "yesterday", "tomorrow",
        "recently", "previously", "formerly", "later", "earlier",
        "immediately", "simultaneously", "concurrently"
    })

    # Attribution verbs
    ATTRIBUTION_VERBS = frozenset({
        "said", "stated", "claimed", "reported", "announced", "declared",
        "asserted", "contended", "maintained", "argued", "suggested",
        "indicated", "mentioned", "noted", "observed", "commented",
        "remarked", "added", "explained", "confirmed", "denied",
        "refuted", "disputed", "challenged", "questioned"
    })

    # Regex patterns for factual information extraction
    PATTERNS = {
        # Currency with magnitude (e.g., $10 billion, €50 million, £5 thousand)
        # Matches currency symbol followed by number and magnitude word
        'currency_with_magnitude': re.compile(
            r'(?:USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|trillion|thousand|hundred)\b',
            re.IGNORECASE
        ),
        # Numbers with optional commas, decimals, and units (postfix units)
        'number_with_unit': re.compile(
            r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|percent|°[CF]|celsius|fahrenheit|'
            r'km|m|cm|mm|kg|g|mg|lb|oz|ton|tonne|'
            r'million|billion|trillion|thousand|hundred)\b',
            re.IGNORECASE
        ),
        # Percentages
        'percentage': re.compile(r'\b\d+(?:\.\d+)?\s*%\b'),
        # Currency amounts (prefix currency symbols)
        'currency': re.compile(
            r'(?:USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b'
            r'|\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\s*(?:USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\b',
            re.IGNORECASE
        ),
        # Dates (various formats)
        'date_iso': re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),
        'date_us': re.compile(r'\b\d{1,2}/\d{1,2}/\d{4}\b'),
        'date_uk': re.compile(r'\b\d{1,2}/\d{1,2}/\d{4}\b'),
        'date_written': re.compile(
            r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b',
            re.IGNORECASE
        ),
        'year': re.compile(r'\b(?:19|20)\d{2}\b'),
        # Quoted text
        'quoted': re.compile(r'"[^"]*"|\'[^\']*\'|"[^"]*$|\'[^\']*$'),
        # Hyphenated terms
        'hyphenated': re.compile(r'\b\w+(?:-\w+)+\b'),
        # Email and URLs (preserve as-is)
        'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
        'url': re.compile(r'\bhttps?://[^\s]+\b'),
    }

    def preprocess(self, text: str) -> PreprocessedText:
        """Preprocess text while preserving factual information.

        The normalizations applied are inherently safe for factual content:
        - Unicode normalization (NFC)
        - HTML entity decoding
        - HTML tag stripping
        - Whitespace normalization

        These operations do not remove or alter numbers, dates, currency,
        quoted text, hyphenated terms, special words, or punctuation.

        Args:
            text: Raw input text (claim or query)

        Returns:
            PreprocessedText with original_text and processed_text
        """
        if not text or not text.strip():
            return PreprocessedText(original_text=text, processed_text="")

        # Store original exactly
        original = text

        # Step 1: Normalize unicode
        normalized = self._normalize_unicode(text)

        # Step 2: Decode HTML entities
        normalized = html.unescape(normalized)

        # Step 3: Remove HTML tags
        normalized = self._strip_html_tags(normalized)

        # Step 4: Normalize whitespace (safe for factual content)
        processed = self._normalize_whitespace(normalized)

        return PreprocessedText(original_text=original, processed_text=processed)

    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters to NFC form."""
        return unicodedata.normalize('NFC', text)

    def _strip_html_tags(self, text: str) -> str:
        """Remove HTML tags while preserving content."""
        # Remove script and style tags entirely
        text = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', text, flags=re.DOTALL | re.IGNORECASE)
        # Remove other tags but keep content
        text = re.sub(r'<[^>]+>', '', text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace while preserving content.

        - Replace newlines/tabs with spaces
        - Collapse multiple spaces to single space
        - Strip leading/trailing whitespace
        """
        # Replace newlines/tabs with spaces
        text = re.sub(r'[\n\r\t]+', ' ', text)
        # Collapse multiple spaces to single space
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def extract_entities(self, text: str) -> dict:
        """Extract key entities from text using pattern matching.

        Returns dict with categories: numbers, dates, currency, percentages,
        quoted_text, hyphenated_terms, urls, emails
        """
        entities = {
            'numbers': [],
            'dates': [],
            'currency': [],
            'percentages': [],
            'quoted_text': [],
            'hyphenated_terms': [],
            'urls': [],
            'emails': [],
        }

        # Currency with magnitude (e.g., $10 billion) - check first to avoid splitting
        for match in self.PATTERNS['currency_with_magnitude'].finditer(text):
            entities['currency'].append(match.group())
            entities['numbers'].append(match.group())

        # Numbers with postfix units (e.g., 10 billion, 50 km, 25%)
        for match in self.PATTERNS['number_with_unit'].finditer(text):
            entities['numbers'].append(match.group())

        # Currency amounts (e.g., $10, €100, USD 50)
        for match in self.PATTERNS['currency'].finditer(text):
            entities['currency'].append(match.group())

        for pattern_name in ['date_iso', 'date_us', 'date_uk', 'date_written', 'year']:
            for match in self.PATTERNS[pattern_name].finditer(text):
                entities['dates'].append(match.group())

        for match in self.PATTERNS['percentage'].finditer(text):
            entities['percentages'].append(match.group())

        for match in self.PATTERNS['quoted'].finditer(text):
            entities['quoted_text'].append(match.group())

        for match in self.PATTERNS['hyphenated'].finditer(text):
            entities['hyphenated_terms'].append(match.group())

        for match in self.PATTERNS['url'].finditer(text):
            entities['urls'].append(match.group())

        for match in self.PATTERNS['email'].finditer(text):
            entities['emails'].append(match.group())

        return entities


def preprocess_claim(claim: str) -> PreprocessedText:
    """Convenience function to preprocess a single claim."""
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(claim)