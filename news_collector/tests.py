from unittest.mock import MagicMock, patch

from django.test import TestCase
from django.utils import timezone

from news_collector.services.rss_fetcher import (
    fetch_bbc_rss,
    generate_content_hash,
    normalize_url,
    parse_rss_date,
    parse_rss_entry,
)


SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/" xmlns:content="http://purl.org/rss/1.0/modules/content/">
<channel>
    <title>BBC News</title>
    <link>https://www.bbc.co.uk/news</link>
    <item>
        <title><![CDATA[Test Article Title with CDATA]]></title>
        <link>https://www.bbc.co.uk/news/test-article-123</link>
        <guid isPermaLink="false">https://www.bbc.co.uk/news/test-article-123#1</guid>
        <description><![CDATA[<p>This is a test description with HTML</p>]]></description>
        <pubDate>Mon, 04 Dec 2026 10:30:00 GMT</pubDate>
        <content:encoded><![CDATA[<p>Full article content here</p>]]></content:encoded>
        <media:thumbnail url="https://ichef.bbci.co.uk/ace/standard/240/image.jpg" width="240" height="135"/>
    </item>
    <item>
        <title>Second Article</title>
        <link>https://www.bbc.co.uk/news/second-article-456</link>
        <guid>https://www.bbc.co.uk/news/second-article-456#2</guid>
        <description>Plain text description</description>
        <pubDate>Tue, 05 Dec 2026 14:15:00 +0000</pubDate>
    </item>
    <item>
        <title>  Article with Extra Whitespace  </title>
        <link>https://www.bbc.co.uk/news/whitespace-test</link>
        <description>Description</description>
        <pubDate>Wed, 06 Dec 2026 09:00:00 GMT</pubDate>
    </item>
    <item>
        <title>Video Entry</title>
        <link>https://www.bbc.co.uk/news/video-test-789</link>
        <guid isPermaLink="true">https://www.bbc.co.uk/news/video-test-789</guid>
        <description>Video description</description>
        <pubDate>Thu, 07 Dec 2026 12:00:00 GMT</pubDate>
        <media:thumbnail url="https://ichef.bbci.co.uk/ace/standard/480/video-thumb.jpg" width="480" height="270"/>
    </item>
</channel>
</rss>
"""


class NormalizeUrlTests(TestCase):
    def test_normalize_removes_fragment(self):
        url = "https://example.com/article#section"
        self.assertEqual(normalize_url(url), "https://example.com/article")

    def test_normalize_removes_tracking_params(self):
        url = "https://example.com/article?utm_source=feed&id=123"
        self.assertEqual(normalize_url(url), "https://example.com/article")

    def test_normalize_http_to_https(self):
        url = "http://example.com/article"
        self.assertEqual(normalize_url(url), "https://example.com/article")

    def test_normalize_empty_string(self):
        self.assertEqual(normalize_url(""), "")

    def test_normalize_none(self):
        self.assertEqual(normalize_url(None), "")


class GenerateContentHashTests(TestCase):
    def test_consistent_hash(self):
        title = "Test Article"
        url = "https://example.com/article"
        hash1 = generate_content_hash(title, url)
        hash2 = generate_content_hash(title, url)
        self.assertEqual(hash1, hash2)

    def test_different_title_produces_different_hash(self):
        hash1 = generate_content_hash("Title A", "https://example.com/article")
        hash2 = generate_content_hash("Title B", "https://example.com/article")
        self.assertNotEqual(hash1, hash2)

    def test_different_url_produces_different_hash(self):
        hash1 = generate_content_hash("Title", "https://example.com/a")
        hash2 = generate_content_hash("Title", "https://example.com/b")
        self.assertNotEqual(hash1, hash2)

    def test_case_insensitive(self):
        hash1 = generate_content_hash("Title", "https://example.com/Article")
        hash2 = generate_content_hash("title", "https://example.com/article")
        self.assertEqual(hash1, hash2)


class ParseRssDateTests(TestCase):
    def test_rfc2822_format(self):
        result = parse_rss_date("Mon, 04 Dec 2026 10:30:00 GMT")
        self.assertIsNotNone(result)
        self.assertEqual(result.year, 2026)
        self.assertEqual(result.month, 12)
        self.assertEqual(result.day, 4)

    def test_iso_format(self):
        result = parse_rss_date("2026-12-04T10:30:00Z")
        self.assertIsNotNone(result)
        self.assertEqual(result.year, 2026)

    def test_invalid_date_returns_none(self):
        result = parse_rss_date("not a date")
        self.assertIsNone(result)

    def test_none_returns_none(self):
        result = parse_rss_date(None)
        self.assertIsNone(result)


class ParseRssEntryTests(TestCase):
    def test_parse_valid_entry(self):
        entry = {
            "title": "Test Article",
            "link": "https://www.bbc.co.uk/news/test-123",
            "description": "<p>Description with HTML</p>",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
        }
        result = parse_rss_entry(entry)
        self.assertIsNotNone(result)
        self.assertEqual(result["title"], "Test Article")
        self.assertEqual(result["url"], "https://www.bbc.co.uk/news/test-123")
        self.assertIn("Description with HTML", result["description"])
        self.assertIsNotNone(result["published_at"])

    def test_parse_entry_strips_html(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/test",
            "description": "<b>Bold</b> and <i>italic</i> text",
        }
        result = parse_rss_entry(entry)
        self.assertEqual(result["description"], "Bold and italic text")

    def test_missing_title_returns_none(self):
        entry = {"link": "https://example.com/test"}
        result = parse_rss_entry(entry)
        self.assertIsNone(result)

    def test_missing_link_returns_none(self):
        entry = {"title": "Test"}
        result = parse_rss_entry(entry)
        self.assertIsNone(result)

    def test_content_fallback(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/test",
            "content": [{"value": "<p>Full content</p>"}],
        }
        result = parse_rss_entry(entry)
        self.assertEqual(result["content"], "Full content")

    def test_cdata_title_and_description(self):
        # feedparser automatically handles CDATA - it's already stripped
        entry = {
            "title": "Test & Article",
            "link": "https://example.com/cdata-test",
            "description": "Description with <b>HTML</b> & entities",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
        }
        result = parse_rss_entry(entry)
        self.assertEqual(result["title"], "Test & Article")
        self.assertIn("Description with HTML & entities", result["description"])

    def test_guid_field_extraction(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/guid-test",
            "id": "https://example.com/guid-test#1",
            "guid": "https://example.com/guid-test#1",
            "description": "Description",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
        }
        result = parse_rss_entry(entry)
        self.assertIsNotNone(result)
        # GUID is used for deduplication but not stored separately
        self.assertEqual(result["url"], "https://example.com/guid-test")

    def test_media_thumbnail_extraction(self):
        entry = {
            "title": "Test with Thumbnail",
            "link": "https://example.com/thumb-test",
            "description": "Description",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
            "media_thumbnail": [
                {"url": "https://ichef.bbci.co.uk/image.jpg", "width": "240", "height": "135"}
            ],
        }
        result = parse_rss_entry(entry)
        self.assertIsNotNone(result)
        self.assertEqual(result["thumbnail_url"], "https://ichef.bbci.co.uk/image.jpg")

    def test_media_thumbnail_http_to_https(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/thumb-test",
            "description": "Description",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
            "media_thumbnail": [
                {"url": "http://ichef.bbci.co.uk/image.jpg", "width": "240", "height": "135"}
            ],
        }
        result = parse_rss_entry(entry)
        self.assertEqual(result["thumbnail_url"], "https://ichef.bbci.co.uk/image.jpg")

    def test_missing_media_thumbnail(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/no-thumb",
            "description": "Description",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
        }
        result = parse_rss_entry(entry)
        self.assertIsNone(result.get("thumbnail_url"))

    def test_empty_media_thumbnail_list(self):
        entry = {
            "title": "Test",
            "link": "https://example.com/empty-thumb",
            "description": "Description",
            "published": "Mon, 04 Dec 2026 10:30:00 GMT",
            "media_thumbnail": [],
        }
        result = parse_rss_entry(entry)
        self.assertIsNone(result.get("thumbnail_url"))

    def test_video_entry_with_thumbnail(self):
        entry = {
            "title": "Video Entry",
            "link": "https://www.bbc.co.uk/news/video-test",
            "description": "Video description",
            "published": "Thu, 07 Dec 2026 12:00:00 GMT",
            "media_thumbnail": [
                {"url": "https://ichef.bbci.co.uk/video-thumb.jpg", "width": "480", "height": "270"}
            ],
        }
        result = parse_rss_entry(entry)
        self.assertEqual(result["thumbnail_url"], "https://ichef.bbci.co.uk/video-thumb.jpg")


class FetchBbcRssTests(TestCase):
    @patch("news_collector.services.rss_fetcher.feedparser.parse")
    def test_fetch_returns_articles(self, mock_parse):
        mock_feed = MagicMock()
        mock_feed.bozo = False
        mock_feed.entries = [
            {
                "title": "Test Article",
                "link": "https://www.bbc.co.uk/news/test-123",
                "description": "Test description",
                "published": "Mon, 04 Dec 2026 10:30:00 GMT",
            }
        ]
        mock_parse.return_value = mock_feed

        articles = fetch_bbc_rss()

        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["title"], "Test Article")

    @patch("news_collector.services.rss_fetcher.feedparser.parse")
    def test_fetch_includes_thumbnail(self, mock_parse):
        mock_feed = MagicMock()
        mock_feed.bozo = False
        mock_feed.entries = [
            {
                "title": "Test with Thumbnail",
                "link": "https://example.com/thumb-test",
                "description": "Description",
                "published": "Mon, 04 Dec 2026 10:30:00 GMT",
                "media_thumbnail": [
                    {"url": "https://ichef.bbci.co.uk/image.jpg", "width": "240", "height": "135"}
                ],
            }
        ]
        mock_parse.return_value = mock_feed

        articles = fetch_bbc_rss()

        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["thumbnail_url"], "https://ichef.bbci.co.uk/image.jpg")

    @patch("news_collector.services.rss_fetcher.feedparser.parse")
    def test_fetch_handles_malformed_feed(self, mock_parse):
        mock_feed = MagicMock()
        mock_feed.bozo = True
        mock_feed.bozo_exception = Exception("Malformed XML")
        mock_feed.entries = []
        mock_parse.return_value = mock_feed

        articles = fetch_bbc_rss()
        self.assertEqual(articles, [])

    @patch("news_collector.services.rss_fetcher.feedparser.parse")
    def test_fetch_handles_network_error(self, mock_parse):
        mock_parse.side_effect = ConnectionError("Network error")

        articles = fetch_bbc_rss()
        self.assertEqual(articles, [])
