from types import SimpleNamespace
from unittest.mock import patch

from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, override_settings

from apps.search.embeddings import EmbeddingSpaceMismatch, embed_text, embedding_fingerprint, validate_index


class Test_EmbeddingBackend(SimpleTestCase):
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
        from unittest.mock import MagicMock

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
