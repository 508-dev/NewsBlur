"""Build new embedding indexes during offline maintenance; never remove old indexes."""

from django.contrib.auth.models import User
from django.core.management.base import BaseCommand, CommandError
from django.test.utils import override_settings

from apps.reader.models import UserSubscription
from apps.rss_feeds.models import Feed, MStory
from apps.search.models import DiscoverStory, SearchFeed


class Command(BaseCommand):
    help = "Build new embedding indexes for a user's subscriptions without deleting existing indexes."

    def add_arguments(self, parser):
        parser.add_argument("--user", required=True)
        parser.add_argument("--story-index", required=True)
        parser.add_argument("--feed-index", required=True)
        parser.add_argument("--workers-stopped", action="store_true")

    def handle(self, *args, **options):
        if not options["workers_stopped"]:
            raise CommandError("Stop discover indexing workers and pass --workers-stopped")
        story_index, feed_index = options["story_index"], options["feed_index"]
        if story_index == feed_index:
            raise CommandError("Story and feed indexes must be distinct")
        user = User.objects.get(username=options["user"])
        feed_ids = list(
            UserSubscription.objects.filter(user=user, active=True).values_list("feed_id", flat=True)
        )
        if not feed_ids:
            raise CommandError("User has no active subscriptions")
        if story_index == DiscoverStory.index_name() or feed_index == SearchFeed.index_name():
            raise CommandError("Targets must differ from the currently configured indexes")
        if DiscoverStory.ES().indices.exists(index=story_index) or SearchFeed.ES().indices.exists(
            index=feed_index
        ):
            raise CommandError("Target index already exists; choose new names. No indexes were deleted")

        with override_settings(EMBEDDINGS_STORY_INDEX=story_index, EMBEDDINGS_FEED_INDEX=feed_index):
            DiscoverStory.create_elasticsearch_mapping()
            SearchFeed.create_elasticsearch_mapping()
            DiscoverStory.validate_vector_index()
            SearchFeed.validate_vector_index()
            feeds = 0
            stories = 0
            for feed in Feed.objects.filter(pk__in=feed_ids).iterator():
                vector = SearchFeed.generate_feed_content_vector(feed.pk)
                if not vector:
                    continue
                if SearchFeed.index(
                    feed.pk, feed.feed_title, feed.feed_address, feed.feed_link, feed.num_subscribers, vector
                ):
                    feeds += 1
                # Mirror the online discover window (apps/rss_feeds/models.py:643): the latest
                # 1000 stories per feed, newest first. DiscoverStory.index skips empty-content
                # stories, and only successes are counted against the index.
                for story in MStory.objects(story_feed_id=feed.pk).order_by("-story_date").no_cache()[:1000]:
                    if DiscoverStory.index(story.story_hash, feed.pk, story.story_date):
                        stories += 1
            DiscoverStory.ES().indices.refresh(index=story_index)
            SearchFeed.ES().indices.refresh(index=feed_index)
            DiscoverStory.validate_vector_index()
            SearchFeed.validate_vector_index()
            actual_stories = DiscoverStory.ES().count(index=story_index)["count"]
            actual_feeds = SearchFeed.ES().count(index=feed_index)["count"]
            if (actual_stories, actual_feeds) != (stories, feeds):
                raise CommandError("Embedding counts do not match source counts; do not switch indexes")
            self.stdout.write(
                f"Verified {stories} stories and {feeds} feeds. Set EMBEDDINGS_STORY_INDEX={story_index!r} "
                f"and EMBEDDINGS_FEED_INDEX={feed_index!r}, then restart workers. Old indexes were kept."
            )
