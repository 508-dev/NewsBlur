"""Tests for the configurable decisions backends in apps/analyzer/jev.py.

The default backend (openrouter) is covered by test_jev.py's FakeJev, which already asserts
its request shape. These tests cover the new wire backends (systemone, decisions), the logprobs
and vision chat backends, and the settings that gate them.
"""

import math
from unittest.mock import MagicMock, patch

import openai
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, override_settings

from apps.analyzer import jev
from utils.llm_models import JEV_MODEL


class FakeChatClient:
    """A stand-in for openai.OpenAI whose completions return canned responses."""

    def __init__(self, response_factory):
        self.response_factory = response_factory
        self.kwargs = []
        self.chat = self._Chat(self)

    class _Chat:
        def __init__(self, client):
            self.client = client
            self.completions = self

        def create(self, **kwargs):
            self.client.kwargs.append(kwargs)
            return self.client.response_factory(kwargs)


def logprobs_response(yes_lp, no_lp, extra_tokens=None):
    """A chat-completions response whose first token's top_logprobs carry yes/no."""
    response = MagicMock()
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 3
    top = [{"token": "yes", "logprob": yes_lp}, {"token": " no", "logprob": no_lp}]
    for token, logprob in extra_tokens or []:
        top.append({"token": token, "logprob": logprob})
    choice = MagicMock()
    choice.logprobs = {"content": [{"token": "yes", "logprob": yes_lp, "top_logprobs": top}]}
    response.choices = [choice]
    return response


def text_response(text, prompt_tokens=100, completion_tokens=3):
    response = MagicMock()
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    choice = MagicMock()
    choice.message.content = text
    response.choices = [choice]
    return response


def logprobs_client(response_factory):
    client = FakeChatClient(response_factory)
    return client, "qwen36-35b", {"chat_template_kwargs": {"enable_thinking": False}}


def raising_client(exc):
    """A client whose chat.completions.create always raises `exc`."""
    client = MagicMock()
    client.chat.completions.create.side_effect = exc
    return client


def connection_error():
    return openai.APIConnectionError(request=MagicMock())


class Test_YesProbability(SimpleTestCase):
    def test_yes_dominates(self):
        logprobs = {
            "content": [
                {
                    "token": "yes",
                    "logprob": -0.1,
                    "top_logprobs": [{"token": "yes", "logprob": -0.1}, {"token": " no", "logprob": -7.0}],
                }
            ]
        }
        self.assertGreater(jev._yes_probability(logprobs), 0.99)

    def test_no_dominates(self):
        logprobs = {
            "content": [
                {
                    "token": "no",
                    "logprob": -0.1,
                    "top_logprobs": [{"token": "no", "logprob": -0.1}, {"token": " yes", "logprob": -7.0}],
                }
            ]
        }
        self.assertLess(jev._yes_probability(logprobs), 0.01)

    def test_case_and_space_variants_count(self):
        logprobs = {
            "content": [
                {
                    "token": "Yes",
                    "logprob": -0.2,
                    "top_logprobs": [{"token": "Yes", "logprob": -0.2}, {"token": " no", "logprob": -0.3}],
                }
            ]
        }
        probability = jev._yes_probability(logprobs)
        self.assertAlmostEqual(probability, math.exp(-0.2) / (math.exp(-0.2) + math.exp(-0.3)), places=5)

    def test_no_yes_no_returns_none(self):
        logprobs = {
            "content": [
                {
                    "token": "instruments",
                    "logprob": -0.1,
                    "top_logprobs": [
                        {"token": "instruments", "logprob": -0.1},
                        {"token": "The", "logprob": -2.0},
                    ],
                }
            ]
        }
        self.assertIsNone(jev._yes_probability(logprobs))

    def test_empty_content_returns_none(self):
        self.assertIsNone(jev._yes_probability({"content": []}))
        self.assertIsNone(jev._yes_probability(None))


class Test_AskYesNo(SimpleTestCase):
    def test_request_pins_temperature_zero_and_merges_extra_body(self):
        client, model_id, extra_body = logprobs_client(lambda kwargs: logprobs_response(-0.1, -7.0))
        probability, usage = jev._ask_yes_no(client, model_id, extra_body, "Story: T.", "Is it sports?")
        self.assertGreater(probability, 0.99)
        self.assertEqual(usage, {"prompt_tokens": 100, "completion_tokens": 3})
        kwargs = client.kwargs[0]
        self.assertEqual(kwargs["model"], "qwen36-35b")
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertTrue(kwargs["logprobs"])
        self.assertEqual(kwargs["top_logprobs"], 20)
        self.assertEqual(kwargs["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(kwargs["messages"][0]["role"], "system")
        self.assertIn("Story: T.", kwargs["messages"][1]["content"])
        self.assertIn("Is it sports?", kwargs["messages"][1]["content"])

    def test_unusable_answer_returns_none(self):
        client, model_id, extra_body = logprobs_client(lambda kwargs: logprobs_response(-0.1, -0.2))
        # A response with no yes/no in top_logprobs: build one directly.
        response = MagicMock()
        response.usage.prompt_tokens = 10
        response.usage.completion_tokens = 1
        choice = MagicMock()
        choice.logprobs = {
            "content": [
                {
                    "token": "a",
                    "logprob": -1.0,
                    "top_logprobs": [{"token": "a", "logprob": -1.0}, {"token": "b", "logprob": -1.1}],
                }
            ]
        }
        response.choices = [choice]
        client, model_id, extra_body = logprobs_client(lambda kwargs: response)
        probability, _ = jev._ask_yes_no(client, model_id, extra_body, "Story: T.", "Is it sports?")
        self.assertIsNone(probability)

    def test_sdk_exception_fails_closed(self):
        client = raising_client(connection_error())
        probability, usage = jev._ask_yes_no(client, "qwen36-35b", {}, "Story: T.", "Is it sports?")
        self.assertIsNone(probability)
        self.assertIsNone(usage)


class Test_WireBackends(SimpleTestCase):
    def setUp(self):
        self.state = {"stories": [{"id": "s0", "title": "T", "text": "Body"}]}
        self.questions = {"s0_f0": {"type": "noul", "instructions": "Is story s0 about sports?"}}

    @override_settings(OPENROUTER_API_KEY="test-openrouter-key")
    def test_openrouter_request_is_byte_identical(self):
        url, headers, payload, model = jev._wire_request(self.state, self.questions, jev.BACKEND_OPENROUTER)
        self.assertEqual(url, jev.DECISIONS_URL)
        self.assertEqual(model, JEV_MODEL)
        self.assertEqual(
            payload,
            {
                "model": JEV_MODEL,
                "state": self.state,
                "questions": self.questions,
                "provider": {"allow_fallbacks": False, "data_collection": "deny"},
            },
        )
        self.assertEqual(
            headers,
            {
                "Authorization": "Bearer test-openrouter-key",
                "Content-Type": "application/json",
            },
        )

    @override_settings(DECISIONS_BASE_URL="http://openjev:8080", DECISIONS_MODEL="verdict-1.4")
    def test_systemone_drops_provider_and_flattens_state(self):
        url, headers, payload, model = jev._wire_request(self.state, self.questions, jev.BACKEND_SYSTEMONE)
        self.assertEqual(url, "http://openjev:8080/v1/systemone")
        self.assertEqual(model, "verdict-1.4")
        self.assertNotIn("provider", payload)
        self.assertEqual(payload["state"], "Story s0: T. Body")
        self.assertEqual(payload["questions"], self.questions)

    @override_settings(DECISIONS_BASE_URL="http://openjev:8080")
    def test_decisions_maps_questions_and_state_to_openai_shape(self):
        url, headers, payload, model = jev._wire_request(self.state, self.questions, jev.BACKEND_DECISIONS)
        self.assertEqual(url, "http://openjev:8080/v1/decisions")
        self.assertEqual(payload["input"], "Story s0: T. Body")
        self.assertEqual(
            payload["questions"],
            [
                {"type": "predicate", "name": "s0_f0", "instructions": "Is story s0 about sports?"},
            ],
        )

    @override_settings(DECISIONS_BASE_URL="http://openjev:8080")
    def test_decisions_parses_a_list_of_answers_in_order(self):
        data = {
            "answers": [{"type": "predicate", "name": "s0_f0", "probability": 0.87}],
            "usage": {"input_tokens": 500},
        }
        result = jev._parse_answers(data, self.questions, jev.BACKEND_DECISIONS)
        self.assertEqual(result, {"s0_f0": 0.87})

    @override_settings(DECISIONS_BASE_URL="http://openjev:8080")
    def test_decisions_mismatched_answers_fail(self):
        data = {"answers": [{"type": "predicate", "name": "s0_f0", "probability": 0.87}]}
        self.assertIsNone(jev._parse_answers(data, {"s0_f0": {}, "s0_f1": {}}, jev.BACKEND_DECISIONS))

    @override_settings(DECISIONS_BASE_URL="http://openjev:8080")
    def test_decisions_image_payload_keeps_the_story_state(self):
        state = {
            "stories": [
                {
                    "id": "s0",
                    "images": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}],
                }
            ]
        }
        questions = {
            "f0": {"type": "noul", "instructions": "Does an image in story s0 fit this filter: food?"}
        }
        url, headers, payload, model = jev._wire_request(state, questions, jev.BACKEND_DECISIONS)
        self.assertEqual(payload["input"][0], {"type": "input_text", "text": "story s0"})
        self.assertEqual(
            payload["input"][1],
            {"type": "input_image", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
        )


class Test_ClassifyTextLogprobs(SimpleTestCase):
    def setUp(self):
        self.stories = [
            {"story_hash": "1:a", "story_title": "Dodgers win", "story_content": "<p>Baseball.</p>"},
            {"story_hash": "1:b", "story_title": "Rust 2.0", "story_content": "<p>Programming.</p>"},
        ]

    def test_each_story_is_asked_about_each_filter(self):
        def factory(kwargs):
            content = kwargs["messages"][1]["content"]
            if "sports?" in content and "Dodgers" in content:
                return logprobs_response(-0.1, -7.0)
            if "programming?" in content and "Rust" in content:
                return logprobs_response(-0.1, -7.0)
            return logprobs_response(-7.0, -0.1)

        client, model_id, extra_body = logprobs_client(factory)
        with patch("apps.analyzer.jev._chat_client", return_value=(client, model_id, extra_body)), patch(
            "apps.analyzer.jev._record_usage"
        ) as record:
            results = jev._classify_text_logprobs(
                [("f0", "sports"), ("f1", "programming")], self.stories, None
            )
        # The baseball story matches sports, not programming; the Rust story the reverse.
        self.assertGreater(results["f0"]["1:a"], 0.9)
        self.assertLess(results["f0"]["1:b"], 0.1)
        self.assertLess(results["f1"]["1:a"], 0.1)
        self.assertGreater(results["f1"]["1:b"], 0.9)
        self.assertEqual(len(client.kwargs), 4)
        self.assertTrue(record.called)

    def test_no_client_returns_empty(self):
        with patch("apps.analyzer.jev._chat_client", return_value=(None, None, None)):
            self.assertEqual(jev._classify_text_logprobs([("f0", "sports")], self.stories, None), {})

    def test_sdk_exception_leaves_stories_unscored(self):
        client = raising_client(connection_error())
        with patch("apps.analyzer.jev._chat_client", return_value=(client, "qwen36-35b", {})), patch(
            "apps.analyzer.jev._record_usage"
        ) as record:
            results = jev._classify_text_logprobs([("f0", "sports")], self.stories, None)
        self.assertEqual(results, {})
        self.assertFalse(record.called)

    def test_usage_recorded_when_every_answer_is_unusable(self):
        def unusable(kwargs):
            response = MagicMock()
            response.usage.prompt_tokens = 10
            response.usage.completion_tokens = 1
            choice = MagicMock()
            choice.logprobs = {
                "content": [
                    {
                        "token": "a",
                        "logprob": -1.0,
                        "top_logprobs": [{"token": "a", "logprob": -1.0}, {"token": "b", "logprob": -1.1}],
                    }
                ]
            }
            response.choices = [choice]
            return response

        client = FakeChatClient(unusable)
        with patch("apps.analyzer.jev._chat_client", return_value=(client, "qwen36-35b", {})), patch(
            "apps.analyzer.jev._record_usage"
        ) as record:
            results = jev._classify_text_logprobs([("f0", "sports")], self.stories[:1], None)
        self.assertEqual(results, {})
        self.assertTrue(record.called, "Usage is recorded even though no answer was usable")


class Test_VisionBackend(SimpleTestCase):
    def test_ask_vision_yes_no_reads_the_first_word(self):
        client, model_id, extra_body = logprobs_client(lambda kwargs: text_response("Yes."))
        value, _ = jev._ask_vision_yes_no(
            client, model_id, extra_body, ["data:image/jpeg;base64,AAA"], "fit?"
        )
        self.assertEqual(value, 1.0)
        client, model_id, extra_body = logprobs_client(lambda kwargs: text_response("No, it's a chart"))
        value, _ = jev._ask_vision_yes_no(
            client, model_id, extra_body, ["data:image/jpeg;base64,AAA"], "fit?"
        )
        self.assertEqual(value, 0.0)
        client, model_id, extra_body = logprobs_client(lambda kwargs: text_response("Maybe"))
        value, _ = jev._ask_vision_yes_no(
            client, model_id, extra_body, ["data:image/jpeg;base64,AAA"], "fit?"
        )
        self.assertIsNone(value)

    def test_ask_vision_yes_no_sends_the_image(self):
        client, model_id, extra_body = logprobs_client(lambda kwargs: text_response("yes"))
        jev._ask_vision_yes_no(client, model_id, extra_body, ["data:image/jpeg;base64,AAA"], "fit?")
        content = client.kwargs[0]["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "fit?"})
        self.assertEqual(
            content[1], {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}
        )

    def test_decide_story_vision_returns_verdicts(self):
        client, model_id, extra_body = logprobs_client(lambda kwargs: text_response("yes"))
        with patch("apps.analyzer.jev._chat_client", return_value=(client, model_id, extra_body)), patch(
            "apps.analyzer.jev._record_usage"
        ):
            parts = [{"image_url": {"url": "data:image/jpeg;base64,AAA"}}]
            probabilities = jev._decide_story_vision({}, parts, [("f0", "food")], None)
        self.assertEqual(probabilities, {"f0": 1.0})

    def test_sdk_exception_fails_closed(self):
        client = raising_client(connection_error())
        value, usage = jev._ask_vision_yes_no(client, "qwen3-vl", {}, ["data:image/jpeg;base64,AAA"], "fit?")
        self.assertIsNone(value)
        self.assertIsNone(usage)

    def test_decide_story_vision_records_usage_when_every_answer_unusable(self):
        client = FakeChatClient(lambda kwargs: text_response("Maybe"))
        with patch("apps.analyzer.jev._chat_client", return_value=(client, "qwen3-vl", {})), patch(
            "apps.analyzer.jev._record_usage"
        ) as record:
            parts = [{"image_url": {"url": "data:image/jpeg;base64,AAA"}}]
            probabilities = jev._decide_story_vision({}, parts, [("f0", "food")], None)
        self.assertIsNone(probabilities)
        self.assertTrue(record.called)

    def test_classify_images_leaves_unsolved_filters_unscored(self):
        def mixed(kwargs):
            question = kwargs["messages"][0]["content"][0]["text"]
            return text_response("yes") if "food" in question else text_response("Maybe")

        client, model_id, extra_body = logprobs_client(mixed)
        story = {"story_hash": "1:a", "image_urls": ["https://example.com/a.jpg"]}
        part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}
        with override_settings(DECISIONS_IMAGE_BACKEND="vision", DECISIONS_IMAGE_MODEL="qwen3-vl"), patch(
            "apps.analyzer.jev._chat_client", return_value=(client, model_id, extra_body)
        ), patch("apps.analyzer.jev.fetch_image", return_value=(part, False)), patch(
            "apps.analyzer.jev._record_usage"
        ):
            results = jev._classify_images([("f0", "food"), ("f1", "charts")], [story], None)
        self.assertEqual(results["f0"], {"1:a": 1.0})
        self.assertNotIn("f1", results)


class Test_DecisionsConfig(SimpleTestCase):
    def test_match_threshold_defaults_to_0_6(self):
        self.assertEqual(jev._match_threshold(), 0.6)

    @override_settings(DECISIONS_MATCH_THRESHOLD=0.75)
    def test_match_threshold_override(self):
        self.assertEqual(jev._match_threshold(), 0.75)

    def test_image_backend_follows_openrouter_by_default(self):
        with override_settings(OPENROUTER_API_KEY="test-openrouter-key"):
            self.assertEqual(jev._image_backend(), jev.BACKEND_OPENROUTER)

    @override_settings(DECISIONS_BACKEND="logprobs")
    def test_image_backend_is_empty_for_a_non_openrouter_text_backend(self):
        self.assertEqual(jev._image_backend(), "")

    @override_settings(DECISIONS_IMAGE_BACKEND="vision")
    def test_image_backend_override(self):
        self.assertEqual(jev._image_backend(), "vision")

    def test_registry_entry_unknown_key_raises(self):
        with patch("apps.ask_ai.providers.MODELS", {}), patch("apps.ask_ai.providers.BRIEFING_MODELS", {}):
            self.assertIsNone(jev._registry_entry(""))
            with self.assertRaises(ImproperlyConfigured):
                jev._registry_entry("no-such-model")

    def test_chat_client_rejects_a_non_openai_compatible_vendor(self):
        with patch("apps.ask_ai.providers.MODELS", {"anthropic": {"vendor": "anthropic", "model_id": "x"}}):
            with self.assertRaises(ImproperlyConfigured):
                jev._chat_client("anthropic")

    @override_settings(OPENROUTER_API_KEY="test-openrouter-key")
    def test_is_configured_defaults_to_openrouter_key(self):
        self.assertTrue(jev.is_configured())

    def test_is_configured_false_without_any_backend(self):
        self.assertFalse(jev.is_configured())

    def test_classify_images_returns_empty_without_an_image_backend(self):
        with override_settings(DECISIONS_BACKEND="logprobs"):
            self.assertEqual(jev._classify_images([("f0", "food")], [], None), {})
