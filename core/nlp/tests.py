"""Tests for NLP preprocessing module."""

from django.test import TestCase
from core.nlp.preprocessing import (
    TextPreprocessor,
    PreprocessedText,
    preprocess_claim,
)


class TextPreprocessorTests(TestCase):
    """Test TextPreprocessor class."""

    def setUp(self):
        self.preprocessor = TextPreprocessor()

    def test_preprocess_preserves_original(self):
        """Original text is preserved exactly."""
        claim = "The government did NOT approve the project."
        result = self.preprocessor.preprocess(claim)
        self.assertEqual(result.original_text, claim)

    def test_preprocess_empty_string(self):
        """Empty string returns empty processed text."""
        result = self.preprocessor.preprocess("")
        self.assertEqual(result.processed_text, "")
        self.assertEqual(result.original_text, "")

    def test_preprocess_whitespace_only(self):
        """Whitespace-only input returns empty."""
        result = self.preprocessor.preprocess("   \n\t  ")
        self.assertEqual(result.processed_text, "")

    def test_preserves_negation_words(self):
        """Negation words are preserved."""
        test_cases = [
            ("The government did NOT approve the project.", ["NOT"]),
            ("The project was NOT approved.", ["NOT"]),
            ("There is NO evidence of fraud.", ["NO"]),
            ("They NEVER said that.", ["NEVER"]),
            ("It CANNOT be true.", ["CANNOT"]),
            ("He WOULDN'T lie.", ["WOULDN'T"]),
        ]
        for claim, expected_words in test_cases:
            result = self.preprocessor.preprocess(claim)
            for word in expected_words:
                self.assertIn(word, result.processed_text.upper(),
                    f"Expected '{word}' in processed text: {result.processed_text}")

    def test_preserves_contractions(self):
        """Negation contractions are preserved."""
        claim = "The project CANNOT be approved, it WOULDN'T work."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("CANNOT", result.processed_text)
        self.assertIn("WOULDN'T", result.processed_text)

    def test_preserves_numbers_with_units(self):
        """Numbers with units are preserved."""
        claim = "50 people were affected, not 15."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("50", result.processed_text)
        self.assertIn("15", result.processed_text)

    def test_preserves_quantities(self):
        """Quantities like million, billion are preserved."""
        claim = "The deal is worth $10 million."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("10", result.processed_text)
        self.assertIn("million", result.processed_text.lower())

    def test_preserves_dates(self):
        """Dates in various formats are preserved."""
        test_cases = [
            "The event happened on 4 December 2026.",
            "The date was 12/04/2026.",
            "It happened in 2025.",
            "The ISO date is 2026-12-04.",
        ]
        for claim in test_cases:
            result = self.preprocessor.preprocess(claim)
            self.assertTrue(
                any(d in result.processed_text for d in ["2026", "2025", "2026-12-04", "12/04/2026"]),
                f"Date not preserved in: {claim} -> {result.processed_text}"
            )

    def test_preserves_percentages(self):
        """Percentages are preserved."""
        claim = "The rate increased by 25%."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("25%", result.processed_text)

    def test_preserves_currency(self):
        """Currency amounts are preserved."""
        test_cases = [
            "The cost is $10.",
            "The budget is €100 million.",
            "The fine was ₹500 crore.",
            "It costs ¥1000.",
            "USD 50 billion was allocated.",
        ]
        for claim in test_cases:
            result = self.preprocessor.preprocess(claim)
            self.assertTrue(
                any(c in result.processed_text for c in ["$", "€", "₹", "¥", "USD"]),
                f"Currency not preserved in: {claim} -> {result.processed_text}"
            )

    def test_preserves_units(self):
        """Measurement units are preserved."""
        claim = "The distance is 100 km and the weight is 50 kg."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("100 km", result.processed_text)
        self.assertIn("50 kg", result.processed_text)

    def test_preserves_punctuation(self):
        """Key punctuation is preserved."""
        claim = "He said, 'We never approved this!' Really?"
        result = self.preprocessor.preprocess(claim)
        self.assertIn("!", result.processed_text)
        self.assertIn("?", result.processed_text)
        self.assertIn(",", result.processed_text)
        self.assertIn("'", result.processed_text)

    def test_preserves_quoted_statements(self):
        """Quoted text is preserved."""
        claim = 'Company X said, "We never approved this deal!"'
        result = self.preprocessor.preprocess(claim)
        self.assertIn('"We never approved this deal!"', result.processed_text)

    def test_preserves_named_entities(self):
        """Organization and person names are preserved (heuristic)."""
        claim = "Apple Inc. announced a new product. CEO Tim Cook spoke."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("Apple Inc.", result.processed_text)
        self.assertIn("Tim Cook", result.processed_text)

    def test_preserves_attribution_verbs(self):
        """Attribution verbs are preserved."""
        claim = "The minister stated that the claim is false."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("stated", result.processed_text.lower())

    def test_preserves_hyphenated_terms(self):
        """Hyphenated terms are preserved."""
        claim = "The state-of-the-art system failed."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("state-of-the-art", result.processed_text)

    def test_normalizes_unicode(self):
        """Unicode is normalized to NFC."""
        claim = "café naïve résumé"
        result = self.preprocessor.preprocess(claim)
        self.assertEqual(result.processed_text, "café naïve résumé")

    def test_strips_html_tags(self):
        """HTML tags are stripped but content preserved."""
        claim = "<p>The government <b>did not</b> approve.</p>"
        result = self.preprocessor.preprocess(claim)
        self.assertNotIn("<p>", result.processed_text)
        self.assertNotIn("<b>", result.processed_text)
        self.assertIn("did not", result.processed_text.lower())

    def test_decodes_html_entities(self):
        """HTML entities are decoded."""
        claim = "The government &quot;did not&quot; approve &amp; that's final."
        result = self.preprocessor.preprocess(claim)
        self.assertIn('"did not"', result.processed_text)
        self.assertIn("&", result.processed_text)

    def test_normalizes_whitespace(self):
        """Multiple whitespace normalized to single space."""
        claim = "The  government    did\nnot\tapprove."
        result = self.preprocessor.preprocess(claim)
        self.assertEqual(result.processed_text, "The government did not approve.")

    def test_preserves_without_and_lacking(self):
        """'without' and 'lacking' are preserved as negation."""
        claim = "The project was approved without evidence."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("without", result.processed_text.lower())

    def test_only_preserved(self):
        """'only' is preserved as quantifier."""
        claim = "Only 5 people attended."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("Only", result.processed_text)

    def test_before_after_preserved(self):
        """Temporal words 'before' and 'after' preserved."""
        claim = "The event happened before the announcement."
        result = self.preprocessor.preprocess(claim)
        self.assertIn("before", result.processed_text.lower())

    def test_entities_extraction(self):
        """Entity extraction returns expected categories."""
        claim = "Apple Inc. paid $10 billion on 4 December 2026. CEO Tim Cook said \"We never lied!\""
        entities = self.preprocessor.extract_entities(claim)

        self.assertTrue(any("10 billion" in n for n in entities['numbers']))
        self.assertTrue(any("2026" in d for d in entities['dates']))
        # $10 billion is matched by number_with_unit (billion is a unit), not currency pattern
        self.assertTrue(any("$10 billion" in n for n in entities['numbers']))
        self.assertTrue(any("never lied" in q for q in entities['quoted_text']))
        # Tim Cook is not hyphenated, so it won't be in hyphenated_terms
        # This test verifies the extraction categories work
        self.assertIsInstance(entities['hyphenated_terms'], list)

    def test_preprocess_claim_convenience_function(self):
        """Convenience function works correctly."""
        claim = "The government did NOT approve."
        result = preprocess_claim(claim)
        self.assertIsInstance(result, PreprocessedText)
        self.assertEqual(result.original_text, claim)
        self.assertIn("NOT", result.processed_text)

    def test_empty_claim_returns_empty(self):
        """Empty claim returns empty processed text."""
        result = preprocess_claim("")
        self.assertEqual(result.processed_text, "")
        self.assertEqual(result.original_text, "")

    def test_whitespace_only_claim(self):
        """Whitespace-only claim returns empty."""
        result = preprocess_claim("   ")
        self.assertEqual(result.processed_text, "")

    def test_complex_news_claim(self):
        """Test a complex realistic news claim."""
        claim = 'The Prime Minister stated, "We have NEVER approved the $50 million deal with Company X on 4 December 2026."'
        result = self.preprocessor.preprocess(claim)

        # Check key elements preserved
        self.assertIn("NEVER", result.processed_text)
        self.assertIn("$50 million", result.processed_text)
        self.assertIn("4 December 2026", result.processed_text)
        self.assertIn("Company X", result.processed_text)
        self.assertIn("stated", result.processed_text.lower())
        self.assertIn('"', result.processed_text)

    def test_no_aggressive_stemming(self):
        """Words are not aggressively stemmed."""
        claim = "The government approved and approving the policy."
        result = self.preprocessor.preprocess(claim)
        # Both "approved" and "approving" should be preserved
        self.assertIn("approved", result.processed_text)
        self.assertIn("approving", result.processed_text)

    def test_preprocessed_text_dataclass(self):
        """PreprocessedText dataclass works correctly."""
        claim = "Test claim."
        result = preprocess_claim(claim)
        self.assertIsInstance(result, PreprocessedText)
        self.assertEqual(result.original_text, "Test claim.")
        self.assertEqual(result.processed_text, "Test claim.")


class PreprocessorIntegrationTests(TestCase):
    """Integration tests for preprocessor with verification pipeline."""

    def setUp(self):
        self.preprocessor = TextPreprocessor()

    def test_preprocessed_text_used_for_retrieval(self):
        """Processed text can be used for retrieval while original preserved."""
        claim = "The government did NOT approve the $50 million deal."
        result = self.preprocessor.preprocess(claim)

        # Original preserved
        self.assertEqual(result.original_text, claim)

        # Processed text available for embedding
        self.assertIn("NOT", result.processed_text)
        self.assertIn("$50 million", result.processed_text)

    def test_multiple_claims_independent(self):
        """Multiple claims processed independently."""
        claims = [
            "Claim one with 50% increase.",
            "Claim two with $100 cost.",
        ]
        results = [self.preprocessor.preprocess(c) for c in claims]

        self.assertEqual(results[0].original_text, claims[0])
        self.assertEqual(results[1].original_text, claims[1])
        self.assertIn("50%", results[0].processed_text)
        self.assertIn("$100", results[1].processed_text)