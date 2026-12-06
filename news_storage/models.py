from django.db import models
from django.utils import timezone


class Article(models.Model):
    """Model for storing news articles fetched from RSS feeds."""

    title = models.CharField(max_length=500)
    description = models.TextField(blank=True, default="")
    content = models.TextField(blank=True, default="", null=True)
    source = models.CharField(max_length=200, default="BBC News")
    url = models.URLField(max_length=1000, unique=True)
    published_at = models.DateTimeField()
    fetched_at = models.DateTimeField(default=timezone.now)
    content_hash = models.CharField(max_length=64, unique=True, db_index=True)
    thumbnail_url = models.URLField(max_length=1000, blank=True, default="", null=True)

    class Meta:
        ordering = ["-published_at"]
        indexes = [
            models.Index(fields=["-published_at"]),
            models.Index(fields=["source"]),
        ]

    def __str__(self):
        return self.title

    def save(self, *args, **kwargs):
        if self.thumbnail_url == "":
            self.thumbnail_url = None
        super().save(*args, **kwargs)
