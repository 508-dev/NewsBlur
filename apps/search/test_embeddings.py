from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import elasticsearch
from django.core.exceptions import ImproperlyConfigured
from django.core.management.base import CommandError
from django.test import SimpleTestCase, override_settings

from apps.search.embeddings import (
    EmbeddingSpaceMismatch,
    clear_validated_indexes,
    embed_text,
    embedding_fingerprint,
    truncate_text,
    validate_index,
    validate_index_cached,
)


class Test_EmbeddingBackend(SimpleTestCase):
    def setUp(self):
        clear_validated_indexes()

    @staticmethod
    def _connection_error():
        # elasticsearch.exceptions.ConnectionError.__str__ reads args[1] (error) and args[2]
        # (info), so build one that logs cleanly the way the client does.
        return elasticsearch.exceptions.ConnectionError("N/A", "down", OSError("down"))

    @override_settings(
        EMBEDDINGS_BACKEND="openai_compatible",
        EMBEDDINGS_BASE_URL="http://embedding.test/v1",
        EMBEDDINGS_API_KEY="dummy",
        EMBEDDINGS_MODEL="test-model",
        EMBEDDINGS_DIMS=3,
        EMBEDDINGS_QUERY_PREFIX="query: ",
        EMBEDDINGS_DOCUMENT_PREFIX="document: ",
    )
    def test_roles_use_same_backend_and_validate_dimensions(self):
        response = SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0, 0.0])], usage=None)
        with patch("apps.search.embeddings.OpenAI") as client, patch(
            "apps.search.embeddings.LLMCostTracker.record_embedding"
        ):
            client.return_value.embeddings.create.return_value = response
            self.assertEqual(embed_text("one", role="query", feature="test"), [1.0, 0.0, 0.0])
            self.assertEqual(embed_text("two", role="document", feature="test"), [1.0, 0.0, 0.0])
            self.assertEqual(
                client.return_value.embeddings.create.call_args_list[0].kwargs["input"], "query: one"
            )
            self.assertEqual(
                client.return_value.embeddings.create.call_args_list[1].kwargs["input"], "document: two"
            )
            response.data[0].embedding = [1.0, 0.0]
            with self.assertRaises(ImproperlyConfigured):
                embed_text("wrong dimensions", role="query", feature="test")

    @override_settings(EMBEDDINGS_BACKEND="openai_compatible", EMBEDDINGS_BASE_URL=None)
    def test_local_missing_endpoint_never_falls_back_to_openai(self):
        with patch("apps.search.embeddings.OpenAI") as client:
            with self.assertRaises(ImproperlyConfigured):
                embed_text("private", role="query", feature="test")
            client.assert_not_called()

    @override_settings(
        EMBEDDINGS_BACKEND="openai_compatible",
        EMBEDDINGS_MODEL="model-a",
        EMBEDDINGS_DIMS=3,
        EMBEDDINGS_SPACE_ID="space-a",
    )
    def test_stale_worker_refuses_same_dimension_new_model(self):
        client = MagicMock()
        client.indices.get_mapping.return_value = {
            "index": {
                "mappings": {
                    "properties": {"content_vector": {"dims": 3}},
                    "_meta": {"embedding_fingerprint": embedding_fingerprint()},
                }
            }
        }
        validate_index(client, "index", 3)
        with override_settings(EMBEDDINGS_MODEL="model-b"):
            with self.assertRaises(EmbeddingSpaceMismatch):
                validate_index(client, "index", 3)

    @override_settings(
        EMBEDDINGS_BACKEND="openai_compatible",
        EMBEDDINGS_MODEL="new-model",
        EMBEDDINGS_DIMS=3,
        EMBEDDINGS_SPACE_ID="new-space",
    )
    def test_stale_worker_cannot_write_to_new_index(self):
        from apps.search.models import DiscoverStory

        client = MagicMock()
        client.indices.get_mapping.return_value = {
            "index": {
                "mappings": {
                    "properties": {"content_vector": {"dims": 3}},
                    "_meta": {"embedding_fingerprint": embedding_fingerprint()},
                }
            }
        }
        with override_settings(EMBEDDINGS_MODEL="old-model", EMBEDDINGS_SPACE_ID="old-space"):
            with patch.object(DiscoverStory, "ES", return_value=client), patch.object(
                DiscoverStory, "create_elasticsearch_mapping"
            ):
                with self.assertRaises(EmbeddingSpaceMismatch):
                    DiscoverStory.index("1:abc", 1, "2026-01-01", [1.0, 0.0, 0.0])
                client.create.assert_not_called()

    @override_settings(EMBEDDINGS_BACKEND="openai", OPENAI_API_KEY="test-key")
    def test_default_story_uses_original_openai_model_and_projection(self):
        from apps.search.models import DiscoverStory
        from apps.search.projection_matrix import project_vector

        story = MagicMock(
            story_title="Title",
            story_tags=[],
            story_original_content_z=None,
            story_content_z=None,
            story_content="Content",
        )
        response = SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0] * 1536)], usage=SimpleNamespace(total_tokens=2)
        )
        with patch("apps.rss_feeds.models.MStory.objects") as objects, patch(
            "apps.search.models.setup_openai_model"
        ) as tokenizer, patch("apps.search.models.OpenAI") as client, patch(
            "apps.search.models.project_vector", wraps=project_vector
        ) as projection, patch(
            "apps.search.models.LLMCostTracker.record_embedding"
        ):
            objects.get.return_value = story
            tokenizer.return_value.encode.return_value = [1, 2]
            tokenizer.return_value.decode.return_value = "title content"
            client.return_value.embeddings.create.return_value = response
            self.assertEqual(len(DiscoverStory.generate_story_content_vector("1:abc")), 256)
            client.return_value.embeddings.create.assert_called_once_with(
                model="text-embedding-3-small", input="title content"
            )
            projection.assert_called_once_with(response.data[0].embedding)

    def test_rebuild_refuses_to_run_without_stopped_workers(self):
        from apps.search.management.commands.rebuild_embeddings import Command

        with self.assertRaisesMessage(CommandError, "Stop discover indexing workers"):
            Command().handle(workers_stopped=False)

    @override_settings(DEBUG=False)
    def test_single_subscriber_feed_requires_opt_in(self):
        from apps.rss_feeds.models import Feed
        from apps.search.models import SearchFeed

        feed = Feed(pk=42, num_subscribers=1, feed_title="Example", feed_address="https://example.org/feed")
        with patch.object(SearchFeed, "generate_feed_content_vector", return_value=[1.0]), patch.object(
            SearchFeed, "index"
        ) as index:
            feed.index_feed_for_search()
            index.assert_not_called()
            with override_settings(EMBEDDINGS_SINGLE_SUBSCRIBER=True):
                feed.index_feed_for_search()
            index.assert_called_once()

    def test_index_degrades_gracefully_when_es_is_down(self):
        from apps.search.models import DiscoverStory

        client = MagicMock()
        client.indices.get_mapping.side_effect = self._connection_error()
        client.exists.side_effect = self._connection_error()
        with patch.object(DiscoverStory, "ES", return_value=client), patch.object(
            DiscoverStory, "create_elasticsearch_mapping"
        ):
            self.assertFalse(DiscoverStory.index("1:abc", 1, "2026-01-01", [1.0, 0.0, 0.0]))
        client.create.assert_not_called()

    def test_vector_query_degrades_gracefully_when_es_is_down(self):
        from apps.search.models import SearchFeed

        client = MagicMock()
        client.indices.get_mapping.side_effect = self._connection_error()
        client.search.side_effect = self._connection_error()
        with patch.object(SearchFeed, "ES", return_value=client):
            self.assertEqual(SearchFeed.vector_query([1.0, 0.0, 0.0]), [])

    def test_legacy_default_mapping_without_meta_is_accepted(self):
        client = MagicMock()
        client.indices.get_mapping.return_value = {
            "index": {"mappings": {"properties": {"content_vector": {"dims": 1536}}}}
            # No _meta: the pre-embedding legacy index.
        }
        # Default (unset) config reproduces the OpenAI legacy space, so a _meta-less index passes.
        validate_index(client, "index", 1536)

    def test_default_index_names_and_story_dims_are_unchanged(self):
        from apps.search.models import DiscoverStory, SearchFeed

        self.assertEqual(DiscoverStory.index_name(), "discover-stories-openai-index")
        self.assertEqual(SearchFeed.index_name(), "discover-feeds-openai-index")
        self.assertEqual(DiscoverStory.vector_dims(), 256)
        # The feed index keeps the OpenAI 1536-d space: a legacy 1536-d mapping validates.
        client = MagicMock()
        client.indices.get_mapping.return_value = {
            "index": {"mappings": {"properties": {"content_vector": {"dims": 1536}}}}
        }
        with patch.object(SearchFeed, "ES", return_value=client):
            SearchFeed.validate_vector_index()

    @override_settings(EMBEDDINGS_BACKEND="openai_compatible", EMBEDDINGS_MODEL="model-a", EMBEDDINGS_DIMS=3)
    def test_validate_is_cached_within_ttl(self):
        client = MagicMock()
        client.indices.get_mapping.return_value = {
            "index": {
                "mappings": {
                    "properties": {"content_vector": {"dims": 3}},
                    "_meta": {"embedding_fingerprint": embedding_fingerprint()},
                }
            }
        }
        validate_index_cached(client, "index", 3)
        validate_index_cached(client, "index", 3)
        self.assertEqual(client.indices.get_mapping.call_count, 1)

    def test_validate_revalidates_after_config_change(self):
        client = MagicMock()
        with override_settings(
            EMBEDDINGS_BACKEND="openai_compatible", EMBEDDINGS_MODEL="model-a", EMBEDDINGS_DIMS=3
        ):
            client.indices.get_mapping.return_value = {
                "index": {
                    "mappings": {
                        "properties": {"content_vector": {"dims": 3}},
                        "_meta": {"embedding_fingerprint": embedding_fingerprint()},
                    }
                }
            }
            validate_index_cached(client, "index", 3)
        with override_settings(
            EMBEDDINGS_BACKEND="openai_compatible", EMBEDDINGS_MODEL="model-b", EMBEDDINGS_DIMS=3
        ):
            client.indices.get_mapping.return_value = {
                "index": {
                    "mappings": {
                        "properties": {"content_vector": {"dims": 3}},
                        "_meta": {"embedding_fingerprint": embedding_fingerprint()},
                    }
                }
            }
            validate_index_cached(client, "index", 3)
        self.assertEqual(client.indices.get_mapping.call_count, 2)

    @override_settings(EMBEDDINGS_BACKEND="openai_compatible", EMBEDDINGS_BASE_URL=None)
    def test_hybrid_query_reraises_misconfiguration(self):
        from apps.search.models import SearchFeed

        with patch.object(SearchFeed, "query", return_value=[]):
            with self.assertRaises(ImproperlyConfigured):
                SearchFeed.hybrid_query("cooking")

    def test_truncation_never_splits_a_multibyte_character(self):
        # Each CJK character encodes as 3 UTF-8 bytes; a byte budget of 10 holds 3 whole characters.
        self.assertEqual(truncate_text("你" * 100, 10), "你" * 3)
        self.assertEqual(len(truncate_text("你" * 100, 10).encode("utf-8")), 9)
        self.assertEqual(truncate_text("你好", 3), "你")
        self.assertEqual(truncate_text("你", 3), "你")
