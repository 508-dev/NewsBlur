from types import SimpleNamespace
from unittest.mock import patch

from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, override_settings

from apps.search.embeddings import embed_text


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
