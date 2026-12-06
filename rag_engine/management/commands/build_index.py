import json
import logging

from django.core.management.base import BaseCommand

from rag_engine.services.retrieval import build_index

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Build or rebuild the RAG vector index from stored BBC articles"

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Force rebuild even if index exists",
        )
        parser.add_argument(
            "--output-json",
            action="store_true",
            help="Output result as JSON",
        )

    def handle(self, *args, **options):
        force = options.get("force", False)
        output_json = options.get("output_json", False)

        self.stdout.write("Building RAG vector index...")
        result = build_index()

        if output_json:
            self.stdout.write(json.dumps(result, indent=2))
        else:
            status = result.get("status", "unknown")
            indexed = result.get("indexed", 0)
            if status == "success":
                self.stdout.write(self.style.SUCCESS(f"Index built successfully: {indexed} articles indexed"))
            elif status == "empty":
                self.stdout.write(self.style.WARNING("No articles found to index"))
            else:
                self.stdout.write(self.style.ERROR(f"Index build failed: {result}"))