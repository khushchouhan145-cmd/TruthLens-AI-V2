import logging
from typing import Any

from django.db import IntegrityError, transaction
from django.utils import timezone

from news_storage.models import Article

logger = logging.getLogger(__name__)


def save_articles(articles: list[dict]) -> dict[str, int]:
    """Save articles to database with deduplication.

    Args:
        articles: List of article dicts with keys:
            title, description, content, url, published_at, content_hash, thumbnail_url

    Returns:
        Dict with 'saved', 'skipped', 'errors' counts
    """
    stats = {"saved": 0, "skipped": 0, "errors": 0, "updated_thumbnail": 0}

    for article_data in articles:
        try:
            with transaction.atomic():
                article, created = Article.objects.get_or_create(
                    content_hash=article_data["content_hash"],
                    defaults={
                        "title": article_data["title"],
                        "description": article_data.get("description", ""),
                        "content": article_data.get("content"),
                        "source": article_data.get("source", "BBC News"),
                        "url": article_data["url"],
                        "published_at": article_data["published_at"] or timezone.now(),
                        "fetched_at": timezone.now(),
                        "thumbnail_url": article_data.get("thumbnail_url"),
                    },
                )
                if created:
                    stats["saved"] += 1
                    logger.debug("Saved article: %s", article.title[:80])
                else:
                    # Check for URL-based duplicate and update thumbnail if needed
                    incoming_thumb = article_data.get("thumbnail_url")
                    if incoming_thumb and not article.thumbnail_url:
                        article.thumbnail_url = incoming_thumb
                        article.save(update_fields=["thumbnail_url"])
                        stats["updated_thumbnail"] += 1
                        logger.debug("Updated thumbnail for: %s", article.title[:80])
                    stats["skipped"] += 1
                    logger.debug("Skipped duplicate: %s", article.title[:80])
        except IntegrityError:
            # URL conflict - check existing article by URL
            try:
                existing = Article.objects.get(url=article_data["url"])
                incoming_thumb = article_data.get("thumbnail_url")
                if incoming_thumb and not existing.thumbnail_url:
                    existing.thumbnail_url = incoming_thumb
                    existing.save(update_fields=["thumbnail_url"])
                    stats["updated_thumbnail"] += 1
                    logger.debug("Updated thumbnail (URL conflict): %s", existing.title[:80])
                stats["skipped"] += 1
            except Article.DoesNotExist:
                stats["errors"] += 1
                logger.error("IntegrityError but article not found by URL: %s", article_data.get("title", "")[:80])
        except Exception as e:
            stats["errors"] += 1
            logger.error("Error saving article: %s", e)

    logger.info(
        "Storage stats: saved=%d, skipped=%d, errors=%d, updated_thumbnail=%d",
        stats["saved"], stats["skipped"], stats["errors"], stats["updated_thumbnail"]
    )
    return stats


def get_recent_articles(limit: int = 50, source: str | None = None) -> list[Article]:
    """Get recently fetched articles."""
    queryset = Article.objects.all()
    if source:
        queryset = queryset.filter(source=source)
    return list(queryset.order_by("-fetched_at")[:limit])