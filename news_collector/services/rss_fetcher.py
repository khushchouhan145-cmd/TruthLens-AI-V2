import hashlib
import logging
import re
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import feedparser

from django.conf import settings

logger = logging.getLogger(__name__)


BBC_RSS_URL = getattr(settings, "BBC_RSS_FEEDS", "http://feeds.bbci.co.uk/news/rss.xml")


def normalize_url(url: str) -> str:
    """Normalize URL by removing fragments, query params for tracking, and ensuring HTTPS."""
    if not url:
        return ""
    parsed = urlparse(url)
    clean = parsed._replace(fragment="", query="").geturl()
    if clean.startswith("http://"):
        clean = "https://" + clean[7:]
    return clean


def generate_content_hash(title: str, url: str) -> str:
    """Generate SHA-256 hash for deduplication."""
    normalized = normalize_url(url).lower().strip()
    combined = f"{title.strip().lower()}|{normalized}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def parse_rss_date(date_str: str | None) -> datetime | None:
    """Parse various RSS date formats safely, returning timezone-aware datetime."""
    if not date_str:
        return None
    formats = [
        "%a, %d %b %Y %H:%M:%S %Z",
        "%a, %d %b %Y %H:%M:%S %z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        logger.warning("Unable to parse date: %s", date_str)
        return None


def parse_rss_entry(entry: dict) -> dict | None:
    """Parse a single RSS entry into article data."""
    title = entry.get("title", "").strip()
    if not title:
        return None

    link = entry.get("link", "").strip()
    if not link:
        return None

    # Use description (summary) - feedparser handles CDATA
    description = entry.get("description", "").strip()
    description = re.sub(r"<[^>]+>", "", description).strip()

    # Do NOT treat RSS description as full content - keep separate
    content = entry.get("content", [{}])[0].get("value", "") if entry.get("content") else ""
    content = re.sub(r"<[^>]+>", "", content).strip() if content else ""

    published = parse_rss_date(entry.get("published") or entry.get("pubDate"))

    # Extract thumbnail from media_thumbnail (BBC RSS includes this)
    thumbnail_url = ""
    media_thumbnails = entry.get("media_thumbnail")
    if media_thumbnails and isinstance(media_thumbnails, list) and len(media_thumbnails) > 0:
        thumbnail_url = media_thumbnails[0].get("url", "")
        if thumbnail_url:
            thumbnail_url = normalize_url(thumbnail_url)

    return {
        "title": title,
        "description": description,
        "content": content or None,
        "url": normalize_url(link),
        "published_at": published,
        "content_hash": generate_content_hash(title, link),
        "thumbnail_url": thumbnail_url or None,
    }


def fetch_bbc_rss() -> list[dict]:
    """Fetch and parse BBC RSS feed. Returns list of article dicts."""
    logger.info("Fetching BBC RSS from: %s", BBC_RSS_URL)

    try:
        feed = feedparser.parse(BBC_RSS_URL)
    except Exception as e:
        logger.error("Failed to fetch RSS feed: %s", e)
        return []

    if feed.bozo and feed.bozo_exception:
        logger.warning("RSS feed may be malformed: %s", feed.bozo_exception)

    articles = []
    for entry in feed.entries:
        parsed = parse_rss_entry(entry)
        if parsed:
            articles.append(parsed)

    logger.info("Parsed %d articles from BBC RSS", len(articles))
    return articles