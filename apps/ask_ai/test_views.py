from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import redis
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import RequestFactory, SimpleTestCase, override_settings
from django.utils import translation

from apps.ask_ai import providers, stt
from apps.ask_ai.views import MAX_CUSTOM_QUESTION_LENGTH, ask_ai_question, transcribe_audio
from utils import json_functions as json


class Test_AskAIValidation(SimpleTestCase):
    @patch("apps.ask_ai.views.AskAIQuestion.apply_async")
    @patch("apps.ask_ai.views.MStory.find_story", return_value=(object(), True))
    @patch("apps.ask_ai.views.AskAIUsageTracker")
    def test_oversized_custom_question_returns_localized_validation_error(self, tracker, story, enqueue):
        tracker.return_value.can_use.return_value = (True, None)
        messages = []
        for language in ("en", "es"):
            request = RequestFactory().post(
                "/ask-ai/question",
                {
                    "story_hash": "123:abc",
                    "question_id": "custom",
                    "custom_question": "x" * (MAX_CUSTOM_QUESTION_LENGTH + 1),
                },
            )
            request.user = SimpleNamespace(pk=1, is_anonymous=False, is_authenticated=True)
            with translation.override(language):
                response = ask_ai_question(request)
            self.assertEqual(response.status_code, 200)
            payload = json.decode(response.content)
            self.assertEqual(payload["code"], -1)
            self.assertIn(str(MAX_CUSTOM_QUESTION_LENGTH), payload["message"])
            messages.append(payload["message"])
        self.assertNotEqual(messages[0], messages[1])
        enqueue.assert_not_called()


class Test_STTConfig(SimpleTestCase):
    """The STT settings default to OpenAI Whisper and switch to a local server only when configured."""

    @override_settings(
        TRANSCRIPTION_BASE_URL=None, TRANSCRIPTION_MODEL="whisper-1", TRANSCRIPTION_LANGUAGE="en"
    )
    def test_unset_defaults_to_openai(self):
        self.assertEqual(stt.model(), "whisper-1")
        self.assertEqual(stt.language(), "en")
        self.assertEqual(stt.provider(), "openai")

    @override_settings(TRANSCRIPTION_BASE_URL="http://speaches:8000/v1", OPENAI_API_KEY=None)
    def test_local_base_url_is_configured_without_an_openai_key(self):
        self.assertTrue(stt.is_configured())
        client = stt.client()
        self.assertEqual(client.api_key, "unused")
        self.assertIn("http://speaches:8000", str(client.base_url))
        self.assertEqual(stt.provider(), "openai_compatible")

    @override_settings(TRANSCRIPTION_LANGUAGE="")
    def test_empty_language_is_falsey(self):
        self.assertFalse(stt.language())


class Test_TranscribeAudio(SimpleTestCase):
    def _request(self):
        request = RequestFactory().post("/ask-ai/transcribe", {})
        request.user = SimpleNamespace(pk=1, is_anonymous=False, is_authenticated=True)
        request.FILES["audio"] = SimpleUploadedFile(
            "recording.webm", b"fake-audio", content_type="audio/webm"
        )
        return request

    @patch("apps.ask_ai.views.logging.user")
    @patch("apps.ask_ai.views.TranscriptionUsageTracker")
    @patch("apps.ask_ai.views.LLMCostTracker.record_transcription")
    @patch("apps.ask_ai.stt.openai.OpenAI")
    @override_settings(OPENAI_API_KEY="sk-real-test-key")
    def test_default_openai_path_builds_the_openai_client_and_file_tuple(
        self, openai_cls, record_transcription, tracker, log_user
    ):
        client = MagicMock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(text="hi")
        openai_cls.return_value = client
        tracker.return_value.can_use.return_value = (True, None)

        response = transcribe_audio(self._request())

        self.assertEqual(response.status_code, 200)
        openai_cls.assert_called_once_with(api_key="sk-real-test-key")
        create = client.audio.transcriptions.create
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["model"], "whisper-1")
        self.assertEqual(create.call_args.kwargs["language"], "en")
        filename, content, content_type = create.call_args.kwargs["file"]
        self.assertEqual(filename, "recording.webm")
        self.assertEqual(content, b"fake-audio")
        self.assertEqual(content_type, "audio/webm")
        record_transcription.assert_called_once()
        self.assertEqual(record_transcription.call_args.kwargs["model"], "whisper-1")
        self.assertEqual(record_transcription.call_args.kwargs["provider"], "openai")

    @patch("apps.ask_ai.views.logging.user")
    @patch("apps.ask_ai.views.TranscriptionUsageTracker")
    @patch("apps.ask_ai.views.LLMCostTracker.record_transcription")
    @patch("apps.ask_ai.stt.openai.OpenAI")
    @override_settings(
        TRANSCRIPTION_BASE_URL="http://speaches:8000/v1",
        TRANSCRIPTION_MODEL="Systran/faster-whisper-small",
        TRANSCRIPTION_LANGUAGE="",
    )
    def test_local_path_builds_the_local_client_and_omits_empty_language(
        self, openai_cls, record_transcription, tracker, log_user
    ):
        client = MagicMock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(text="  hello world  ")
        openai_cls.return_value = client
        tracker.return_value.can_use.return_value = (True, None)

        response = transcribe_audio(self._request())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.decode(response.content)["text"], "hello world")
        openai_cls.assert_called_once_with(base_url="http://speaches:8000/v1", api_key="unused")
        create = client.audio.transcriptions.create
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["model"], "Systran/faster-whisper-small")
        self.assertNotIn("language", create.call_args.kwargs)
        record_transcription.assert_called_once()
        self.assertEqual(record_transcription.call_args.kwargs["model"], "Systran/faster-whisper-small")
        self.assertEqual(record_transcription.call_args.kwargs["provider"], "openai_compatible")


class Test_AskAIModelCompatibility(SimpleTestCase):
    def setUp(self):
        # test_views.py: these tests are about model resolution, so the stand-in story skips the
        # subscription check apps/ask_ai/views.py runs before queueing.
        can_read = patch("apps.ask_ai.views.FeedCredential.can_read_story", return_value=True)
        can_read.start()
        self.addCleanup(can_read.stop)
        self.factory = RequestFactory()
        self.user = SimpleNamespace(pk=1, is_anonymous=False, is_authenticated=True)
        self.local = {
            "provider_class": providers.OpenAICompatibleProvider,
            "model_id": "local-model",
            "display_name": "Local model",
            "vendor": "openai_compatible",
            "vendor_display": "Local",
            "base_url": "http://private-server/v1",
            "api_key": "secret-key",
            "extra_body": {"private_option": True},
        }

    def request(self, model):
        request = self.factory.post(
            "/ask-ai/question", {"story_hash": "123:abc", "question_id": "sentence", "model": model}
        )
        request.user = self.user
        return request

    @patch("apps.ask_ai.views.AskAIQuestion.apply_async")
    @patch("apps.ask_ai.views.MStory.find_story", return_value=(object(), True))
    @patch("apps.ask_ai.views.AskAIUsageTracker")
    def test_stock_key_requires_opt_in_before_queueing_local_default(self, tracker, story, enqueue):
        tracker.return_value.can_use.return_value = (True, None)
        with patch.object(providers, "MODELS", {"local": self.local}), patch.object(
            providers, "DEFAULT_MODEL", "local"
        ), patch("apps.ask_ai.views.VALID_MODELS", ["local"]):
            with override_settings(ASK_AI_UNAVAILABLE_MODEL_FALLBACK=False):
                rejected = json.decode(ask_ai_question(self.request("anthropic")).content)
            self.assertEqual(rejected["code"], -1)
            enqueue.assert_not_called()
            with override_settings(ASK_AI_UNAVAILABLE_MODEL_FALLBACK=True):
                accepted = json.decode(ask_ai_question(self.request("anthropic")).content)
            self.assertEqual(accepted["resolved_model"], "local")
            self.assertEqual(enqueue.call_args.kwargs["kwargs"]["model"], "local")

    @patch("apps.ask_ai.views.AskAIQuestion.apply_async")
    @patch("apps.ask_ai.views.MStory.find_story", return_value=(object(), True))
    @patch("apps.ask_ai.views.AskAIUsageTracker")
    @override_settings(ASK_AI_UNAVAILABLE_MODEL_FALLBACK=True)
    def test_legacy_alias_resolves_to_configured_vendor(self, tracker, story, enqueue):
        tracker.return_value.can_use.return_value = (True, None)
        with patch.object(providers, "MODELS", {"anthropic": self.local, "local": self.local}), patch.object(
            providers, "DEFAULT_MODEL", "local"
        ):
            result = json.decode(ask_ai_question(self.request("opus")).content)
        self.assertEqual(result["resolved_model"], "anthropic")
        self.assertEqual(enqueue.call_args.kwargs["kwargs"]["model"], "anthropic")

    @patch("apps.ask_ai.views.AskAIQuestion.apply_async")
    @patch("apps.ask_ai.views.MStory.find_story", return_value=(object(), True))
    @patch("apps.ask_ai.views.AskAIUsageTracker")
    @override_settings(ASK_AI_UNAVAILABLE_MODEL_FALLBACK=True, OPENAI_API_KEY=None)
    def test_unconfigured_provider_falls_back_but_configured_choice_is_preserved(
        self, tracker, story, enqueue
    ):
        tracker.return_value.can_use.return_value = (True, None)
        cloud = {**self.local, "provider_class": providers.OpenAIProvider}
        models = {"local": self.local, "other": self.local, "openai": cloud}
        with patch.object(providers, "MODELS", models), patch.object(
            providers, "DEFAULT_MODEL", "local"
        ), patch("apps.ask_ai.views.VALID_MODELS", list(models)):
            for requested, expected in (("openai", "local"), ("other", "other")):
                result = json.decode(ask_ai_question(self.request(requested)).content)
                self.assertEqual(result["resolved_model"], expected)
                self.assertEqual(enqueue.call_args.kwargs["kwargs"]["model"], expected)

    @patch("apps.ask_ai.views.AskAIQuestion.apply_async")
    @override_settings(ASK_AI_UNAVAILABLE_MODEL_FALLBACK=True, OPENAI_API_KEY=None)
    def test_unconfigured_default_returns_error_without_queueing(self, enqueue):
        cloud = {**self.local, "provider_class": providers.OpenAIProvider}
        with patch.object(providers, "MODELS", {"openai": cloud}), patch.object(
            providers, "DEFAULT_MODEL", "openai"
        ):
            result = json.decode(ask_ai_question(self.request("anthropic")).content)
        self.assertEqual(result["code"], -1)
        enqueue.assert_not_called()

    def test_models_endpoint_hides_unconfigured_and_private_fields(self):
        from apps.ask_ai.views import ask_ai_models

        request = self.factory.get("/ask-ai/models")
        request.user = self.user
        cloud = {**self.local, "provider_class": providers.OpenAIProvider}
        with override_settings(OPENAI_API_KEY=None), patch.object(
            providers, "MODELS", {"local": self.local, "openai": cloud}
        ), patch.object(providers, "DEFAULT_MODEL", "local"):
            response = ask_ai_models(request)
        payload = json.decode(response.content)
        self.assertEqual([item["key"] for item in payload["models"]], ["local"])
        self.assertTrue(payload["models"][0]["is_default"])
        for secret in ("private-server", "secret-key", "private_option"):
            self.assertNotIn(secret, response.content.decode())

    @patch("apps.ask_ai.views.AskAIWarmup.apply_async")
    @patch("apps.ask_ai.views.redis.Redis")
    def test_warmup_requires_opt_in_and_deduplicates(self, redis_client, enqueue):
        from apps.ask_ai.views import ask_ai_warmup

        request = self.factory.post("/ask-ai/warmup", {"model": "local"})
        request.user = self.user
        client = redis_client.return_value
        with patch.object(providers, "MODELS", {"local": self.local}):
            self.assertEqual(json.decode(ask_ai_warmup(request).content)["code"], -1)
            enqueue.assert_not_called()
            self.local["warmup"] = True
            client.set.side_effect = [True, True, False]
            self.assertEqual(json.decode(ask_ai_warmup(request).content)["code"], 1)
            self.assertEqual(json.decode(ask_ai_warmup(request).content)["code"], 1)
            self.assertEqual(enqueue.call_count, 1)

    def test_only_opted_in_compatible_models_advertise_warmup(self):
        cloud = {**self.local, "provider_class": providers.OpenAIProvider, "warmup": True}
        enabled = {**self.local, "warmup": True}
        with override_settings(OPENAI_API_KEY="sk-real"), patch.object(
            providers, "MODELS", {"off": self.local, "on": enabled, "cloud": cloud}
        ), patch.object(providers, "DEFAULT_MODEL", "on"):
            models = {entry["key"]: entry for entry in providers.get_available_models()}
        self.assertFalse(models["off"]["warmup"])
        self.assertTrue(models["on"]["warmup"])
        self.assertFalse(models["cloud"]["warmup"])

    def test_warmup_requires_authentication(self):
        from apps.ask_ai.views import ask_ai_warmup

        request = self.factory.post("/ask-ai/warmup", {"model": "local"})
        request.user = SimpleNamespace(is_anonymous=True)
        self.assertEqual(ask_ai_warmup(request).status_code, 403)

    @patch("apps.ask_ai.tasks.redis.Redis")
    @patch.object(providers.OpenAICompatibleProvider, "_client")
    def test_warmup_task_uses_registry_model_and_preserves_options(self, provider_client, redis_client):
        from apps.ask_ai.tasks import AskAIWarmup

        client = redis_client.return_value
        client.get.return_value = "token"
        config = {**self.local, "warmup": True, "max_tokens_parameter": "max_completion_tokens"}
        with patch.object(providers, "MODELS", {"local": config}):
            AskAIWarmup.run("local", "token")
        completion = provider_client.return_value.with_options.return_value.chat.completions.create
        self.assertEqual(completion.call_args.kwargs["model"], "local-model")
        self.assertEqual(completion.call_args.kwargs["extra_body"], {"private_option": True})
        self.assertEqual(completion.call_args.kwargs["max_completion_tokens"], 1)
        client.get.return_value = "different-token"
        completion.reset_mock()
        with patch.object(providers, "MODELS", {"local": config}):
            AskAIWarmup.run("local", "token")
        completion.assert_not_called()

    @patch.object(providers.OpenAICompatibleProvider, "_client")
    def test_warmup_task_reads_a_decoded_string_from_real_redis(self, provider_client):
        from apps.ask_ai.tasks import AskAIWarmup

        client = redis.Redis(connection_pool=settings.REDIS_PUBSUB_POOL)
        token = "test-decoded-string-token"
        self.assertTrue(client.set("ask-ai:warmup:lock", token, nx=True, ex=30))
        self.assertIsInstance(client.get("ask-ai:warmup:lock"), str)
        config = {**self.local, "warmup": True}
        with patch.object(providers, "MODELS", {"local": config}):
            AskAIWarmup.run("local", token)
        completion = provider_client.return_value.with_options.return_value.chat.completions.create
        completion.assert_called_once()

    def test_models_endpoint_requires_authentication(self):
        from apps.ask_ai.views import ask_ai_models

        request = self.factory.get("/ask-ai/models")
        request.user = SimpleNamespace(is_anonymous=True)
        self.assertEqual(ask_ai_models(request).status_code, 403)
