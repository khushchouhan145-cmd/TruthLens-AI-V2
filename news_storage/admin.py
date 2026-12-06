from django.contrib import admin
from news_storage.models import Article


@admin.register(Article)
class ArticleAdmin(admin.ModelAdmin):
    list_display = ["title", "source", "published_at", "fetched_at"]
    list_filter = ["source", "fetched_at"]
    search_fields = ["title", "description", "url"]
    readonly_fields = ["fetched_at", "content_hash"]
    ordering = ["-published_at"]
