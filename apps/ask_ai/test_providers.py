import json
from types import SimpleNamespace
from unittest.mock import patch

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, override_settings

from apps.ask_ai import providers
from apps.ask_ai.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
    TaskModelError,
    TaskToolResult,
    UnsupportedTaskCapability,
    get_task_model,
)
from utils.llm_models import (
    ANTHROPIC_ARCHIVE_MODEL,
    ANTHROPIC_CHAT_MODEL,
    ANTHROPIC_MODEL,
)

FILTER_TOOL = {
    "type": "function",
    "function": {
        "name": "describe_filter",
        "description": "The neutral description of what the filter matches",
        "parameters": {
            "type": "object",
            "properties": {"description": {"type": "string"}},
            "required": ["description"],
        },
    },
}
FILTER_CHOICE = {"type": "function", "function": {"name": "describe_filter"}}
WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 4}


def _registry_model(model_id="qwen36-35b", vendor="openai_compatible", **extra):
    model = {
        "provider_class": OpenAICompatibleProvider if vendor == "openai_compatible" else AnthropicProvider,
        "model_id": model_id,
        "display_name": model_id,
        "vendor": vendor,
        "vendor_display": vendor,
        "order": 1,
        "base_url": "http://host-llm:8090/v1",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    model.update(extra)
    return model


def _anthropic_response(text="", tool_calls=None, stop_reason="end_turn", cached=False):
    content = []
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    content.extend(tool_calls or [])
    server_tool_use = SimpleNamespace(web_search_requests=2) if cached else None
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_creation_input_tokens=30 if cached else 0,
        cache_read_input_tokens=40 if cached else 0,
        server_tool_use=server_tool_use,
    )
    return SimpleNamespace(content=content, usage=usage, stop_reason=stop_reason)


def _openai_response(text="", tool_calls=None, finish_reason="stop", cached_tokens=0):
    message = SimpleNamespace(content=text, tool_calls=tool_calls or [])
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=20,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=usage,
    )


def _openai_tool_call(call_id, name, arguments, index=None):
    call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    if index is not None:
        call.index = index
    return call


def _openai_stream_chunk(content=None, tool_calls=None, finish_reason=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


ANSWER = "word " * 1500
MESSAGES = [{"role": "system", "content": "Write a briefing."}, {"role": "user", "content": "Stories"}]
# What the longest briefings ask for (apps/briefing/summary.py).
BRIEFING_LIMIT = 4096


def answer_within(limit, thinking_tokens):
    """A model that thinks first and answers with whatever the limit leaves, a word per token."""
    words = ANSWER.split()[: max(limit - thinking_tokens, 0)]
    return " ".join(words), len(words)


class _FakeAnthropicStream:
    def __init__(self, events, final_message):
        self.events = events
        self.final_message = final_message

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final_message


class Test_TaskModelResolution(SimpleTestCase):
    def test_unset_features_keep_their_legacy_models(self):
        expected = {
            "describe": ANTHROPIC_MODEL,
            "reorganize": ANTHROPIC_MODEL,
            "archive_assistant": ANTHROPIC_ARCHIVE_MODEL,
            "archive_categorize": ANTHROPIC_MODEL,
            "filter_describe": ANTHROPIC_MODEL,
        }
        for feature, model_id in expected.items():
            with self.subTest(feature=feature):
                task = get_task_model(feature)
                self.assertIsInstance(task.provider, AnthropicProvider)
                self.assertEqual(task.model_id, model_id)
                self.assertEqual(task.vendor, "anthropic")
                self.assertIsNone(task.max_concurrency)
                self.assertIsNone(task.max_tool_turns)

    def test_archive_requested_model_applies_only_to_the_legacy_path(self):
        task = get_task_model("archive_assistant", requested_model_id="claude-custom")
        self.assertEqual(task.model_id, "claude-custom")

        local = _registry_model()
        with patch.multiple(providers, MODELS={"qwen36": local}, BRIEFING_MODELS={}):
            with override_settings(AI_FEATURE_MODELS={"archive_assistant": "qwen36"}):
                task = get_task_model("archive_assistant", requested_model_id="claude-custom")
        self.assertEqual(task.model_id, "qwen36-35b")

    @override_settings(AI_FEATURE_MODELS={"describe": "shared", "filter_describe": "briefing"})
    def test_override_uses_ask_ai_then_briefing_and_local_limits(self):
        ask = _registry_model(model_id="ask-model")
        briefing = _registry_model(model_id="briefing-model", task_max_concurrency=3, task_max_tool_turns=5)
        with patch.multiple(
            providers,
            MODELS={"shared": ask},
            BRIEFING_MODELS={"shared": _registry_model(model_id="wrong-model"), "briefing": briefing},
        ):
            describe = get_task_model("describe")
            filter_task = get_task_model("filter_describe")
        self.assertEqual(describe.model_id, "ask-model")
        self.assertEqual(describe.max_concurrency, 1)
        self.assertEqual(describe.max_tool_turns, 8)
        self.assertEqual(filter_task.model_id, "briefing-model")
        self.assertEqual(filter_task.max_concurrency, 3)
        self.assertEqual(filter_task.max_tool_turns, 5)

    def test_global_shared_keeps_custom_briefing_resolution(self):
        local = _registry_model()
        with patch.multiple(
            providers, MODELS={}, BRIEFING_MODELS={"local": local}, DEFAULT_BRIEFING_MODEL="local"
        ):
            task = get_task_model("global_shared")
        self.assertEqual(task.model_id, "qwen36-35b")
        self.assertEqual(task.vendor, "openai_compatible")
        self.assertEqual(task.max_concurrency, 1)

    def test_default_global_shared_is_the_chat_tier(self):
        task = get_task_model("global_shared")
        self.assertEqual(task.model_id, ANTHROPIC_CHAT_MODEL)

    @override_settings(AI_FEATURE_MODELS={"describe": "missing"})
    def test_unknown_registry_key_is_a_configuration_error(self):
        with patch.multiple(providers, MODELS={}, BRIEFING_MODELS={}):
            with self.assertRaises(ImproperlyConfigured):
                get_task_model("describe")

    @override_settings(AI_FEATURE_MODELS={"unknown_feature": "local"})
    def test_unknown_feature_is_a_configuration_error(self):
        with self.assertRaises(ImproperlyConfigured):
            get_task_model("describe")

    @override_settings(AI_FEATURE_MODELS=["not", "a", "dict"])
    def test_non_dict_overrides_are_a_configuration_error(self):
        with self.assertRaises(ImproperlyConfigured):
            get_task_model("describe")

    @override_settings(AI_FEATURE_MODELS={"reorganize": "anthropic"})
    def test_explicit_anthropic_override_uses_its_registry_model_without_local_limits(self):
        task = get_task_model("reorganize")
        self.assertEqual(task.model_id, ANTHROPIC_CHAT_MODEL)
        self.assertIsNone(task.max_concurrency)
        self.assertIsNone(task.max_tool_turns)

    def test_other_providers_report_unsupported_task_capabilities(self):
        with self.assertRaises(UnsupportedTaskCapability):
            GeminiProvider().complete_task([], "gemini-test")


class Test_AnthropicTaskWireContracts(SimpleTestCase):
    def setUp(self):
        self.client = patch("apps.ask_ai.providers.anthropic.Anthropic").start()
        self.addCleanup(patch.stopall)
        self.provider = AnthropicProvider()

    def test_describe_plain_request_is_unchanged(self):
        self.client.return_value.messages.create.return_value = _anthropic_response('{"sub_queries": []}')
        response = self.provider.complete_task(
            messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "description"}],
            model_id=ANTHROPIC_MODEL,
            max_tokens=400,
            timeout=120.0,
            max_retries=1,
        )
        self.client.assert_called_once_with(api_key=settings.ANTHROPIC_API_KEY, timeout=120.0, max_retries=1)
        self.assertEqual(
            self.client.return_value.messages.create.call_args.kwargs,
            {
                "model": ANTHROPIC_MODEL,
                "max_tokens": 400,
                "messages": [{"role": "user", "content": "description"}],
                "system": "system",
            },
        )
        self.assertEqual(response.text, '{"sub_queries": []}')

    def test_filter_describe_forced_tool_request_and_response(self):
        tool_block = SimpleNamespace(
            type="tool_use", id="toolu_1", name="describe_filter", input={"description": "sports"}
        )
        self.client.return_value.messages.create.return_value = _anthropic_response(tool_calls=[tool_block])
        response = self.provider.complete_task(
            messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "Hide sports"}],
            model_id=ANTHROPIC_MODEL,
            max_tokens=200,
            tools=[FILTER_TOOL],
            tool_choice=FILTER_CHOICE,
            timeout=10,
            max_retries=1,
        )
        request = self.client.return_value.messages.create.call_args.kwargs
        self.assertEqual(
            request["tools"],
            [
                {
                    "name": "describe_filter",
                    "description": "The neutral description of what the filter matches",
                    "input_schema": FILTER_TOOL["function"]["parameters"],
                }
            ],
        )
        self.assertEqual(request["tool_choice"], {"type": "tool", "name": "describe_filter"})
        self.assertEqual(response.tool_call("describe_filter").arguments, {"description": "sports"})

    def test_reorganize_schema_effort_system_and_timeout_are_unchanged(self):
        self.client.return_value.messages.create.return_value = _anthropic_response(
            '{"targets": []}', cached=True
        )
        system = [{"type": "text", "text": "cached system", "cache_control": {"type": "ephemeral"}}]
        schema = {"type": "object", "properties": {}}
        response = self.provider.complete_task(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": "sites"}],
            model_id=ANTHROPIC_MODEL,
            max_tokens=32000,
            json_schema=schema,
            schema_name="reorganize",
            effort="medium",
            timeout=300,
            connect_timeout=5,
            max_retries=1,
        )
        client_args = self.client.call_args.kwargs
        self.assertEqual(client_args["max_retries"], 1)
        self.assertEqual(client_args["timeout"].as_dict()["connect"], 5)
        request = self.client.return_value.messages.create.call_args.kwargs
        self.assertIs(request["system"], system)
        self.assertEqual(
            request["extra_body"],
            {"output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}},
        )
        self.assertEqual(response.usage.input_tokens, 170)
        self.assertEqual(response.usage.web_search_requests, 2)

    def test_server_tools_share_the_anthropic_tools_array(self):
        self.client.return_value.messages.create.return_value = _anthropic_response("[]")
        self.provider.complete_task(
            messages=[{"role": "user", "content": "find sites"}],
            model_id=ANTHROPIC_MODEL,
            max_tokens=2500,
            tools=[FILTER_TOOL],
            server_tools=[WEB_SEARCH_TOOL],
        )
        request = self.client.return_value.messages.create.call_args.kwargs
        self.assertNotIn("system", request)
        self.assertEqual(request["tools"][-1], WEB_SEARCH_TOOL)
        self.assertEqual(len(request["tools"]), 2)

    def test_streaming_preserves_thinking_and_tool_result_continuation(self):
        thinking = SimpleNamespace(type="thinking", thinking="", signature="sig-1")
        tool_block = SimpleNamespace(
            type="tool_use", id="toolu_1", name="describe_filter", input={"description": "sports"}
        )
        text_block = SimpleNamespace(type="text", text="Working")
        final = _anthropic_response(tool_calls=[tool_block])
        final.content = [thinking, text_block, tool_block]
        events = [
            SimpleNamespace(type="content_block_start", content_block=thinking),
            SimpleNamespace(type="content_block_stop"),
            SimpleNamespace(type="content_block_start", content_block=text_block),
            SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text="Working")),
            SimpleNamespace(type="content_block_stop"),
            SimpleNamespace(type="content_block_start", content_block=tool_block),
            SimpleNamespace(
                type="content_block_delta", delta=SimpleNamespace(partial_json='{"description":')
            ),
            SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(partial_json='"sports"}')),
            SimpleNamespace(type="content_block_stop"),
        ]
        self.client.return_value.messages.stream.return_value = _FakeAnthropicStream(events, final)
        stream = self.provider.stream_task(
            messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "Hide sports"}],
            model_id=ANTHROPIC_ARCHIVE_MODEL,
            max_tokens=4096,
            tools=[FILTER_TOOL],
        )
        emitted = list(stream)
        self.assertEqual([event.type for event in emitted], ["text", "tool_call_start", "tool_call", "done"])
        response = emitted[-1].response
        self.assertEqual(response.text, "Working")
        self.assertEqual(response.tool_calls[0].arguments, {"description": "sports"})
        continuation = self.provider.tool_result_messages(
            response, [TaskToolResult(tool_call_id="toolu_1", content='{"ok":true}')]
        )
        self.assertIs(continuation[0]["content"], final.content)
        self.assertEqual(
            continuation[1],
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"ok":true}'}],
            },
        )


class Test_OpenAICompatibleTask(SimpleTestCase):
    def setUp(self):
        self.client = patch("apps.ask_ai.providers.openai.OpenAI").start()
        self.addCleanup(patch.stopall)
        self.provider = OpenAICompatibleProvider(_registry_model())

    def test_hosted_openai_supports_task_completion(self):
        self.client.return_value.chat.completions.create.return_value = _openai_response("hosted")
        provider = OpenAIProvider()
        response = provider.complete_task(
            messages=[{"role": "user", "content": "test"}], model_id="gpt-test", max_tokens=200
        )
        self.assertEqual(response.text, "hosted")
        self.client.assert_called_once_with(api_key=settings.OPENAI_API_KEY)
        request = self.client.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-test")
        self.assertEqual(request["max_completion_tokens"], 16384)
        self.assertNotIn("max_tokens", request)

    def test_forced_tool_request_usage_and_continuation(self):
        call = _openai_tool_call("call_1", "describe_filter", '{"description":"sports"}')
        self.client.return_value.chat.completions.create.return_value = _openai_response(
            tool_calls=[call], finish_reason="tool_calls", cached_tokens=90
        )
        response = self.provider.complete_task(
            messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "Hide sports"}],
            model_id="qwen36-35b",
            max_tokens=200,
            tools=[FILTER_TOOL],
            tool_choice=FILTER_CHOICE,
            timeout=10,
            max_retries=1,
        )
        self.client.assert_called_once_with(
            base_url="http://host-llm:8090/v1", api_key="unused", timeout=10, max_retries=1
        )
        request = self.client.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["tools"], [FILTER_TOOL])
        self.assertEqual(request["tool_choice"], FILTER_CHOICE)
        self.assertEqual(request["max_tokens"], 200)
        self.assertEqual(request["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(response.stop_reason, "tool_use")
        self.assertEqual(response.usage.input_tokens, 100)
        self.assertEqual(response.tool_call("describe_filter").arguments, {"description": "sports"})
        continuation = self.provider.tool_result_messages(
            response, [TaskToolResult(tool_call_id="call_1", content="{}")]
        )
        self.assertEqual(
            continuation[0]["tool_calls"][0]["function"]["arguments"], '{"description":"sports"}'
        )
        self.assertEqual(continuation[1], {"role": "tool", "tool_call_id": "call_1", "content": "{}"})

    def test_json_schema_flattens_only_the_local_system_cache_marker(self):
        self.client.return_value.chat.completions.create.return_value = _openai_response('{"targets":[]}')
        system = [
            {"type": "text", "text": "first", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "second"},
        ]
        schema = {"type": "object", "properties": {}}
        self.provider.complete_task(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": "sites"}],
            model_id="qwen36-35b",
            max_tokens=32000,
            json_schema=schema,
            schema_name="reorganize",
            effort="medium",
        )
        request = self.client.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["messages"][0]["content"], "firstsecond")
        self.assertNotIn("cache_control", json.dumps(request))
        self.assertEqual(
            request["response_format"],
            {"type": "json_schema", "json_schema": {"name": "reorganize", "strict": True, "schema": schema}},
        )
        self.assertNotIn("output_config", json.dumps(request))

    def test_json_schema_strict_can_be_disabled_per_model(self):
        provider = OpenAICompatibleProvider(_registry_model(task_json_schema_strict=False))
        self.client.return_value.chat.completions.create.return_value = _openai_response('{"targets":[]}')
        provider.complete_task(
            messages=[{"role": "user", "content": "sites"}],
            model_id="qwen36-35b",
            json_schema={"type": "object"},
            schema_name="reorganize",
        )
        request = self.client.return_value.chat.completions.create.call_args.kwargs
        self.assertFalse(request["response_format"]["json_schema"]["strict"])

    def test_empty_choices_raise_a_task_model_error(self):
        self.client.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[], usage=None
        )
        with self.assertRaises(TaskModelError):
            self.provider.complete_task(messages=[{"role": "user", "content": "test"}], model_id="qwen36-35b")

    def test_stream_accumulates_fragmented_parallel_tools_and_usage(self):
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
        chunks = [
            _openai_stream_chunk(content="Working"),
            _openai_stream_chunk(
                tool_calls=[
                    _openai_tool_call("", "describe_", '{"des', index=0),
                    _openai_tool_call("call_2", "other", "{", index=1),
                ]
            ),
            _openai_stream_chunk(
                tool_calls=[
                    _openai_tool_call("call_1", "filter", 'cription":"sports"}', index=0),
                    _openai_tool_call("", "", '"x":1}', index=1),
                ],
                finish_reason="tool_calls",
            ),
            SimpleNamespace(choices=[], usage=usage),
        ]
        self.client.return_value.chat.completions.create.return_value = iter(chunks)
        emitted = list(
            self.provider.stream_task(
                messages=[{"role": "user", "content": "Hide sports"}],
                model_id="qwen36-35b",
                max_tokens=200,
                tools=[FILTER_TOOL],
            )
        )
        self.assertEqual(
            [event.type for event in emitted],
            ["text", "tool_call_start", "tool_call_start", "tool_call", "tool_call", "done"],
        )
        starts = {
            event.tool_call.id: event.tool_call.name for event in emitted if event.type == "tool_call_start"
        }
        self.assertEqual(starts, {"call_1": "describe_filter", "call_2": "other"})
        response = emitted[-1].response
        self.assertEqual(response.text, "Working")
        self.assertEqual(response.stop_reason, "tool_use")
        self.assertEqual(response.usage.input_tokens, 120)
        self.assertEqual(response.tool_calls[0].arguments, {"description": "sports"})
        self.assertEqual(response.tool_calls[1].arguments, {"x": 1})
        self.assertEqual(response._provider_message["tool_calls"][1]["function"]["arguments"], '{"x":1}')
        continuation = self.provider.tool_result_messages(
            response,
            [
                TaskToolResult(tool_call_id="call_1", content="{}"),
                TaskToolResult(tool_call_id="call_2", content='{"ok":true}'),
            ],
        )
        self.assertEqual(continuation[0], response._provider_message)
        self.assertEqual(
            continuation[1:],
            [
                {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
                {"role": "tool", "tool_call_id": "call_2", "content": '{"ok":true}'},
            ],
        )
        request = self.client.return_value.chat.completions.create.call_args.kwargs
        self.assertTrue(request["stream"])
        self.assertEqual(request["stream_options"], {"include_usage": True})

    def test_invalid_tool_arguments_and_length_stop_are_normalized(self):
        call = _openai_tool_call("call_1", "describe_filter", "{")
        self.client.return_value.chat.completions.create.return_value = _openai_response(
            text="partial", tool_calls=[call], finish_reason="length"
        )
        response = self.provider.complete_task(
            messages=[{"role": "user", "content": "test"}], model_id="qwen36-35b", tools=[FILTER_TOOL]
        )
        self.assertEqual(response.text, "partial")
        self.assertEqual(response.stop_reason, "max_tokens")
        self.assertIsNone(response.tool_calls[0].arguments)


class Test_ThinkingLeavesRoomForTheAnswer(SimpleTestCase):
    """Claude and Gemini count their thinking toward the output limit. A caller's max_tokens is
    how long an answer it wants, so thinking must not use it up: in December 2026 more than a
    quarter of Gemini's briefings stopped in the middle of a sentence. apps/ask_ai/providers.py"""

    @patch("apps.ask_ai.providers.genai.Client")
    def test_gemini_finishes_and_its_thinking_is_counted_as_paid_output(self, mock_client):
        def generate_content(model, contents, config):
            text, tokens = answer_within(config.max_output_tokens, 3900)
            usage = SimpleNamespace(
                prompt_token_count=4800, candidates_token_count=tokens, thoughts_token_count=3900
            )
            return SimpleNamespace(text=text, usage_metadata=usage)

        mock_client.return_value.models.generate_content.side_effect = generate_content
        provider = GeminiProvider()

        text = provider.generate(MESSAGES, "gemini", max_tokens=BRIEFING_LIMIT)

        self.assertEqual(text.split(), ANSWER.split())
        self.assertEqual(provider.get_last_usage(), (4800, 5400))

    @patch("apps.ask_ai.providers.genai.Client")
    def test_gemini_streaming_counts_its_thinking_and_answers_without_any(self, mock_client):
        for thoughts, expected in ((250, (20, 260)), (None, (20, 10))):
            with self.subTest(thoughts=thoughts):
                usage = SimpleNamespace(
                    prompt_token_count=20, candidates_token_count=10, thoughts_token_count=thoughts
                )
                mock_client.return_value.models.generate_content_stream.return_value = iter(
                    [SimpleNamespace(text="Hello", usage_metadata=usage)]
                )
                provider = GeminiProvider()

                self.assertEqual("".join(provider.stream_response(MESSAGES, "gemini")), "Hello")
                self.assertEqual(provider.get_last_usage(), expected)

    @patch("apps.ask_ai.providers.anthropic.Anthropic")
    def test_claude_finishes(self, mock_client):
        def create(max_tokens, **kwargs):
            text, tokens = answer_within(max_tokens, 3900)
            return SimpleNamespace(
                content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
                usage=SimpleNamespace(input_tokens=7000, output_tokens=3900 + tokens),
            )

        mock_client.return_value.messages.create.side_effect = create

        text = AnthropicProvider().generate(MESSAGES, "claude", max_tokens=BRIEFING_LIMIT)

        self.assertEqual(text.split(), ANSWER.split())
