import logging

from django.core.management.base import BaseCommand

from news_collector.services import fetch_bbc_rss
from news_storage.services import save_articles

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Fetch BBC News RSS feed and store articles"

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Fetch and parse RSS but do not save to database",
        )

    def handle(self, *args, **options):
        dry_run = options.get("dry_run", False)

        self.stdout.write("Fetching BBC News RSS feed...")
        articles = fetch_bbc_rss()

        if not articles:
            self.stdout.write(self.style.WARNING("No articles found in RSS feed"))
            return

        self.stdout.write(f"Parsed {len(articles)} articles from RSS")

        if dry_run:
            self.stdout.write(self.style.SUCCESS("Dry run complete - no articles saved"))
            for article in articles[:5]:
                self.stdout.write(f"  - {article['title'][:80]}")
            return

        self.stdout.write("Saving articles to database...")
        stats = save_articles(articles)

        self.stdout.write(
            self.style.SUCCESS(
                f"Done: saved={stats['saved']}, skipped={stats['skipped']}, errors={stats['errors']}"
            )
        )