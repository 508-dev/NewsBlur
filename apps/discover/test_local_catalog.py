from unittest.mock import mock_open, patch

from django.core.management import call_command
from django.test import TestCase

from apps.discover.models import PopularFeed


class Test_CuratedSubset(TestCase):
    def test_category_and_limit_bound_import(self):
        entries = [
            {"feed_url": "https://example.org/a", "feed_type": "rss", "title": "A", "category": "Science"},
            {"feed_url": "https://example.org/b", "feed_type": "rss", "title": "B", "category": "Science"},
            {"feed_url": "https://example.org/c", "feed_type": "rss", "title": "C", "category": "Art"},
        ]
        with patch(
            "apps.discover.management.commands.bootstrap_popular_feeds.os.path.exists", return_value=True
        ), patch(
            "apps.discover.management.commands.bootstrap_popular_feeds.open", mock_open(), create=True
        ), patch(
            "apps.discover.management.commands.bootstrap_popular_feeds.json.load", return_value=entries
        ):
            call_command("bootstrap_popular_feeds", type="rss", category="Science", limit=1, skip_fetch=True)
        self.assertEqual(
            list(PopularFeed.objects.values_list("feed_url", flat=True)), ["https://example.org/a"]
        )
