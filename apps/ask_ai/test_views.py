from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import RequestFactory, SimpleTestCase, override_settings
from django.utils import translation

from apps.ask_ai import stt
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
    @patch("apps.ask_ai.views.stt_is_configured", return_value=True)
    @patch("apps.ask_ai.views.stt_model", return_value="Systran/faster-whisper-small")
    @patch("apps.ask_ai.views.stt_language", return_value="")
    @patch("apps.ask_ai.views.stt_provider", return_value="openai_compatible")
    @patch("apps.ask_ai.views.stt_client")
    def test_transcribe_sends_configured_model_and_omits_empty_language(
        self,
        client_factory,
        stt_provider,
        stt_language,
        stt_model,
        stt_is_configured,
        record_transcription,
        tracker,
        log_user,
    ):
        client = MagicMock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(text="  hello world  ")
        client_factory.return_value = client
        tracker.return_value.can_use.return_value = (True, None)

        response = transcribe_audio(self._request())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.decode(response.content)["text"], "hello world")
        create = client.audio.transcriptions.create
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["model"], "Systran/faster-whisper-small")
        self.assertNotIn("language", create.call_args.kwargs)
        record_transcription.assert_called_once()
        self.assertEqual(record_transcription.call_args.kwargs["model"], "Systran/faster-whisper-small")
        self.assertEqual(record_transcription.call_args.kwargs["provider"], "openai_compatible")

    @patch("apps.ask_ai.views.logging.user")
    @patch("apps.ask_ai.views.TranscriptionUsageTracker")
    @patch("apps.ask_ai.views.LLMCostTracker.record_transcription")
    @patch("apps.ask_ai.views.stt_is_configured", return_value=True)
    @patch("apps.ask_ai.views.stt_model", return_value="whisper-1")
    @patch("apps.ask_ai.views.stt_language", return_value="en")
    @patch("apps.ask_ai.views.stt_provider", return_value="openai")
    @patch("apps.ask_ai.views.stt_client")
    def test_transcribe_keeps_language_and_provider_when_openai(
        self,
        client_factory,
        stt_provider,
        stt_language,
        stt_model,
        stt_is_configured,
        record_transcription,
        tracker,
        log_user,
    ):
        client = MagicMock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(text="hi")
        client_factory.return_value = client
        tracker.return_value.can_use.return_value = (True, None)

        transcribe_audio(self._request())

        create = client.audio.transcriptions.create
        self.assertEqual(create.call_args.kwargs["language"], "en")
        record_transcription.assert_called_once()
        self.assertEqual(record_transcription.call_args.kwargs["model"], "whisper-1")
        self.assertEqual(record_transcription.call_args.kwargs["provider"], "openai")
