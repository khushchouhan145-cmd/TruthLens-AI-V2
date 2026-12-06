import json
import logging

from django.core.management.base import BaseCommand

from rag_engine.services.verification import verify_claim, VerificationResult

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Verify a claim against the BBC News corpus using RAG"

    def add_arguments(self, parser):
        parser.add_argument("claim", type=str, help="The claim to verify")
        parser.add_argument(
            "--k",
            type=int,
            default=5,
            help="Number of evidence items to retrieve (default: 5)",
        )
        parser.add_argument(
            "--threshold",
            type=float,
            default=0.7,
            help="Similarity threshold for evidence (default: 0.7)",
        )
        parser.add_argument(
            "--mock",
            action="store_true",
            help="Use mock LLM (for testing without API key)",
        )
        parser.add_argument(
            "--output-json",
            action="store_true",
            help="Output result as JSON",
        )

    def handle(self, *args, **options):
        claim = options["claim"]
        k = options["k"]
        threshold = options["threshold"]
        mock = options["mock"]
        output_json = options["output_json"]

        self.stdout.write(f"Verifying claim: {claim[:80]}...")

        result = verify_claim(claim, k=k, threshold=threshold, force_mock=mock)

        if output_json:
            self.stdout.write(json.dumps(result.to_dict(), indent=2))
        else:
            self.stdout.write(f"\nClaim: {result.claim}")
            self.stdout.write(self.style.SUCCESS(f"Verdict: {result.verdict.value}"))
            self.stdout.write(f"Confidence: {result.confidence:.2f}")
            self.stdout.write(f"\nExplanation: {result.explanation}")
            self.stdout.write(f"\nLimitations: {result.limitations}")
            self.stdout.write(f"\nEvidence ({len(result.evidence)} items):")
            for i, ev in enumerate(result.evidence, 1):
                self.stdout.write(f"  [{i}] {ev.title} (similarity: {ev.similarity_score:.4f})")
                self.stdout.write(f"      URL: {ev.url}")
                self.stdout.write(f"      Published: {ev.published_at}")