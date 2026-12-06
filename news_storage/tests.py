from unittest.mock import patch

from django.test import TestCase
from django.utils import timezone

from news_storage.models import Article
from news_storage.services.storage import save_articles, get_recent_articles


class ArticleModelTests(TestCase):
    def test_create_article(self):
        article = Article.objects.create(
            title="Test Article",
            description="Test description",
            content="Full content",
            source="BBC News",
            url="https://www.bbc.co.uk/news/test-123",
            published_at=timezone.now(),
            content_hash="abc123",
            thumbnail_url="https://example.com/thumb.jpg",
        )
        self.assertEqual(Article.objects.count(), 1)
        self.assertEqual(str(article), "Test Article")
        self.assertEqual(article.thumbnail_url, "https://example.com/thumb.jpg")

    def test_create_article_without_thumbnail(self):
        article = Article.objects.create(
            title="Test Article",
            description="Test description",
            content="Full content",
            source="BBC News",
            url="https://www.bbc.co.uk/news/test-123",
            published_at=timezone.now(),
            content_hash="abc123",
        )
        self.assertEqual(Article.objects.count(), 1)
        self.assertIsNone(article.thumbnail_url)

    def test_unique_url_constraint(self):
        Article.objects.create(
            title="Article 1",
            url="https://example.com/article",
            published_at=timezone.now(),
            content_hash="hash1",
        )
        with self.assertRaises(Exception):
            Article.objects.create(
                title="Article 2",
                url="https://example.com/article",
                published_at=timezone.now(),
                content_hash="hash2",
            )

    def test_unique_content_hash_constraint(self):
        Article.objects.create(
            title="Article 1",
            url="https://example.com/article1",
            published_at=timezone.now(),
            content_hash="samehash",
        )
        with self.assertRaises(Exception):
            Article.objects.create(
                title="Article 2",
                url="https://example.com/article2",
                published_at=timezone.now(),
                content_hash="samehash",
            )

    def test_ordering_by_published_at(self):
        now = timezone.now()
        older = now - timezone.timedelta(days=1)
        Article.objects.create(
            title="Older", url="https://example.com/1", published_at=older, content_hash="h1"
        )
        Article.objects.create(
            title="Newer", url="https://example.com/2", published_at=now, content_hash="h2"
        )
        articles = list(Article.objects.all())
        self.assertEqual(articles[0].title, "Newer")


class SaveArticlesTests(TestCase):
    def test_save_new_articles(self):
        articles = [
            {
                "title": "Article 1",
                "description": "Desc 1",
                "content": "Content 1",
                "url": "https://example.com/1",
                "published_at": timezone.now(),
                "content_hash": "hash1",
                "thumbnail_url": "https://example.com/thumb1.jpg",
            },
            {
                "title": "Article 2",
                "description": "Desc 2",
                "content": None,
                "url": "https://example.com/2",
                "published_at": timezone.now(),
                "content_hash": "hash2",
            },
        ]
        stats = save_articles(articles)
        self.assertEqual(stats["saved"], 2)
        self.assertEqual(stats["skipped"], 0)
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(Article.objects.count(), 2)
        a1 = Article.objects.get(content_hash="hash1")
        self.assertEqual(a1.thumbnail_url, "https://example.com/thumb1.jpg")
        a2 = Article.objects.get(content_hash="hash2")
        self.assertIsNone(a2.thumbnail_url)

    def test_skip_duplicate_content_hash(self):
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/1",
            "published_at": timezone.now(),
            "content_hash": "duplicate_hash",
        }
        save_articles([article_data])
        stats = save_articles([article_data])
        self.assertEqual(stats["saved"], 0)
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(Article.objects.count(), 1)

    def test_skip_duplicate_url(self):
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/same",
            "published_at": timezone.now(),
            "content_hash": "hash1",
        }
        save_articles([article_data])
        # Different hash but same URL
        article_data2 = {
            "title": "Article 2",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/same",
            "published_at": timezone.now(),
            "content_hash": "hash2",
        }
        stats = save_articles([article_data2])
        self.assertEqual(stats["saved"], 0)
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(Article.objects.count(), 1)

    def test_save_handles_missing_optional_fields(self):
        articles = [
            {
                "title": "Minimal Article",
                "url": "https://example.com/minimal",
                "published_at": timezone.now(),
                "content_hash": "minimal_hash",
            }
        ]
        stats = save_articles(articles)
        self.assertEqual(stats["saved"], 1)
        article = Article.objects.first()
        self.assertEqual(article.description, "")
        self.assertIsNone(article.content)
        self.assertEqual(article.source, "BBC News")
        self.assertIsNone(article.thumbnail_url)

    def test_empty_list_returns_zero_stats(self):
        stats = save_articles([])
        self.assertEqual(stats, {"saved": 0, "skipped": 0, "errors": 0, "updated_thumbnail": 0})

    def test_update_thumbnail_on_content_hash_duplicate(self):
        """When article exists by content_hash, update thumbnail if empty."""
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/1",
            "published_at": timezone.now(),
            "content_hash": "thumb_hash",
            "thumbnail_url": None,
        }
        save_articles([article_data])
        
        # Re-save with thumbnail
        article_data["thumbnail_url"] = "https://example.com/thumb.jpg"
        stats = save_articles([article_data])
        
        self.assertEqual(stats["saved"], 0)
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(stats["updated_thumbnail"], 1)
        article = Article.objects.get(content_hash="thumb_hash")
        self.assertEqual(article.thumbnail_url, "https://example.com/thumb.jpg")

    def test_do_not_overwrite_existing_thumbnail(self):
        """Existing non-empty thumbnail should not be overwritten."""
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/1",
            "published_at": timezone.now(),
            "content_hash": "thumb_hash2",
            "thumbnail_url": "https://example.com/original.jpg",
        }
        save_articles([article_data])
        
        # Re-save with different thumbnail
        article_data["thumbnail_url"] = "https://example.com/new.jpg"
        stats = save_articles([article_data])
        
        self.assertEqual(stats["updated_thumbnail"], 0)
        article = Article.objects.get(content_hash="thumb_hash2")
        self.assertEqual(article.thumbnail_url, "https://example.com/original.jpg")

    def test_update_thumbnail_on_url_conflict(self):
        """When different content_hash but same URL, update thumbnail if empty."""
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/same-url",
            "published_at": timezone.now(),
            "content_hash": "hash1",
        }
        save_articles([article_data])
        
        # Different hash, same URL, with thumbnail
        article_data2 = {
            "title": "Article 2",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/same-url",
            "published_at": timezone.now(),
            "content_hash": "hash2",
            "thumbnail_url": "https://example.com/thumb.jpg",
        }
        stats = save_articles([article_data2])
        
        self.assertEqual(stats["saved"], 0)
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(stats["updated_thumbnail"], 1)
        article = Article.objects.get(url="https://example.com/same-url")
        self.assertEqual(article.thumbnail_url, "https://example.com/thumb.jpg")

    def test_no_thumbnail_update_when_incoming_empty(self):
        """No update when incoming thumbnail is None/empty."""
        article_data = {
            "title": "Article 1",
            "description": "Desc",
            "content": "Content",
            "url": "https://example.com/1",
            "published_at": timezone.now(),
            "content_hash": "thumb_hash3",
            "thumbnail_url": "https://example.com/existing.jpg",
        }
        save_articles([article_data])
        
        # Re-save without thumbnail
        article_data["thumbnail_url"] = None
        stats = save_articles([article_data])
        
        self.assertEqual(stats["updated_thumbnail"], 0)
        article = Article.objects.get(content_hash="thumb_hash3")
        self.assertEqual(article.thumbnail_url, "https://example.com/existing.jpg")


class GetRecentArticlesTests(TestCase):
    def test_get_recent_articles(self):
        now = timezone.now()
        Article.objects.create(
            title="Article 1", url="https://example.com/1", published_at=now, content_hash="h1"
        )
        Article.objects.create(
            title="Article 2", url="https://example.com/2", published_at=now, content_hash="h2"
        )
        articles = get_recent_articles(limit=10)
        self.assertEqual(len(articles), 2)

    def test_get_recent_articles_limit(self):
        for i in range(5):
            Article.objects.create(
                title=f"Article {i}",
                url=f"https://example.com/{i}",
                published_at=timezone.now(),
                content_hash=f"h{i}",
            )
        articles = get_recent_articles(limit=3)
        self.assertEqual(len(articles), 3)

    def test_get_recent_articles_filter_by_source(self):
        Article.objects.create(
            title="BBC Article",
            url="https://bbc.com/1",
            published_at=timezone.now(),
            content_hash="h1",
            source="BBC News",
        )
        Article.objects.create(
            title="Other Article",
            url="https://other.com/1",
            published_at=timezone.now(),
            content_hash="h2",
            source="Other Source",
        )
        articles = get_recent_articles(limit=10, source="BBC News")
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].source, "BBC News")
