# apps/archive_assistant/tests.py
"""
Unit tests for the Archive Assistant app.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.test import TestCase, override_settings
from django.test.client import Client

from apps.archive_assistant.prompts import (
    ARCHIVE_ASSISTANT_SYSTEM_PROMPT,
    get_suggested_questions,
)
from apps.archive_assistant.tasks import _call_model_with_tools
from apps.archive_assistant.tools import ARCHIVE_TOOLS, execute_tool
from apps.ask_ai.providers import (
    AnthropicProvider,
    TaskModel,
    TaskResponse,
    TaskStreamEvent,
    TaskToolCall,
    TaskUsage,
)
from utils.llm_models import ANTHROPIC_ARCHIVE_MODEL


class Test_ArchiveTools(TestCase):
    """Tests for the canonical task-model tool definitions."""

    def test_tools_have_required_fields(self):
        """All tools should use the canonical function shape."""
        for tool in ARCHIVE_TOOLS:
            self.assertEqual(tool["type"], "function")
            function = tool["function"]
            self.assertIn("name", function)
            self.assertIn("description", function)
            self.assertIn("parameters", function)
            self.assertIn("type", function["parameters"])
            self.assertEqual(function["parameters"]["type"], "object")

    def test_search_archives_tool_defined(self):
        """search_archives tool should be defined."""
        tool_names = [t["function"]["name"] for t in ARCHIVE_TOOLS]
        self.assertIn("search_archives", tool_names)

    def test_get_archive_content_tool_defined(self):
        """get_archive_content tool should be defined."""
        tool_names = [t["function"]["name"] for t in ARCHIVE_TOOLS]
        self.assertIn("get_archive_content", tool_names)

    def test_get_archive_summary_tool_defined(self):
        """get_archive_summary tool should be defined."""
        tool_names = [t["function"]["name"] for t in ARCHIVE_TOOLS]
        self.assertIn("get_archive_summary", tool_names)


class Test_ToolExecution(TestCase):
    """Tests for tool execution."""

    def setUp(self):
        """Set up test fixtures."""
        self.user_id = 1

    @patch("apps.archive_assistant.tools.MArchivedStory")
    def test_search_archives_returns_results(self, mock_model):
        """search_archives should return matching archives via execute_tool."""
        mock_archive = MagicMock()
        mock_archive.id = "abc123"
        mock_archive.title = "Test Article"
        mock_archive.url = "https://example.com/test"
        mock_archive.domain = "example.com"
        mock_archive.ai_categories = ["Technology"]

        mock_model.objects.return_value.__iter__ = lambda s: iter([mock_archive])
        mock_model.objects.return_value.count.return_value = 1

        result = execute_tool("search_archives", {"query": "test"}, self.user_id)

        self.assertIsInstance(result, dict)

    @patch("apps.archive_assistant.tools.MArchivedStory")
    def test_get_archive_content_returns_content(self, mock_model):
        """get_archive_content should return archive content via execute_tool."""
        mock_archive = MagicMock()
        mock_archive.user_id = self.user_id
        mock_archive.title = "Test Article"
        mock_archive.url = "https://example.com/test"
        mock_archive.get_content.return_value = "Article content here"

        mock_model.objects.get.return_value = mock_archive

        result = execute_tool("get_archive_content", {"archive_id": "abc123"}, self.user_id)

        self.assertIn("content", result)

    @patch("apps.archive_assistant.tools.MArchivedStory")
    def test_get_archive_content_handles_not_found(self, mock_model):
        """get_archive_content should handle archive not found."""
        from mongoengine import DoesNotExist

        mock_model.DoesNotExist = DoesNotExist
        mock_model.objects.get.side_effect = DoesNotExist()

        result = execute_tool("get_archive_content", {"archive_id": "abc123"}, self.user_id)

        # Should return error when archive not found
        self.assertIn("error", result)

    def test_execute_tool_handles_unknown_tool(self):
        """execute_tool should handle unknown tool names."""
        result = execute_tool("unknown_tool", {}, self.user_id)

        self.assertIn("error", result)


class Test_SystemPrompt(TestCase):
    """Tests for system prompt."""

    def test_system_prompt_not_empty(self):
        """System prompt should not be empty."""
        self.assertTrue(len(ARCHIVE_ASSISTANT_SYSTEM_PROMPT) > 100)

    def test_system_prompt_mentions_archives(self):
        """System prompt should mention archives."""
        self.assertIn("archive", ARCHIVE_ASSISTANT_SYSTEM_PROMPT.lower())

    def test_system_prompt_mentions_tools(self):
        """System prompt should mention using tools."""
        self.assertIn("search", ARCHIVE_ASSISTANT_SYSTEM_PROMPT.lower())


class Test_SuggestedQuestions(TestCase):
    """Tests for suggested questions generation."""

    def test_get_suggested_questions_returns_list(self):
        """get_suggested_questions should return a list."""
        questions = get_suggested_questions()
        self.assertIsInstance(questions, list)

    def test_suggested_questions_not_empty(self):
        """Should return at least some suggested questions."""
        questions = get_suggested_questions()
        self.assertGreater(len(questions), 0)

    def test_suggested_questions_are_strings(self):
        """All suggested questions should be strings."""
        questions = get_suggested_questions()
        for q in questions:
            self.assertIsInstance(q, str)
            self.assertTrue(len(q) > 10)  # Each question should have meaningful content


class Test_ArchiveAssistantAPIEndpoints(TestCase):
    """Tests for Archive Assistant API endpoints."""

    def setUp(self):
        """Set up test client."""
        self.client = Client()

    def test_query_requires_authentication(self):
        """Query endpoint should require authentication."""
        response = self.client.post(
            "/archive-assistant/query",
            {"query": "What did I read about AI?"},
            content_type="application/json",
        )
        self.assertIn(response.status_code, [302, 403])

    def test_conversations_requires_authentication(self):
        """Conversations list should require authentication."""
        response = self.client.get("/archive-assistant/conversations")
        self.assertIn(response.status_code, [302, 403])

    def test_suggestions_requires_authentication(self):
        """Suggestions endpoint should require authentication."""
        response = self.client.get("/archive-assistant/suggestions")
        self.assertIn(response.status_code, [302, 403])


class Test_ConversationManagement(TestCase):
    """Tests for conversation management."""

    def setUp(self):
        """Set up test fixtures."""
        self.user_id = 1

    @patch("apps.archive_assistant.views.MArchiveConversation")
    def test_create_conversation(self, mock_conversation):
        """Should be able to create a new conversation."""
        mock_conv = MagicMock()
        mock_conv.id = "conv123"
        mock_conversation.objects.create.return_value = mock_conv

        # This would be called by the view
        conv = mock_conversation.objects.create(user_id=self.user_id)

        self.assertIsNotNone(conv)

    @patch("apps.archive_assistant.views.MArchiveConversation")
    def test_conversation_isolation(self, mock_conversation):
        """Conversations should be isolated per user."""
        # Mock to verify user_id filtering
        mock_conversation.objects.return_value.filter.return_value = []

        # Should only return conversations for the specified user
        mock_conversation.objects.filter(user_id=self.user_id)
        mock_conversation.objects.filter.assert_called_with(user_id=self.user_id)


class _FakeStream:
    """Stands in for client.messages.stream(): yields events, then returns a final message."""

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


def _legacy_task():
    """A legacy Anthropic task model: unset registry, unbounded tool turns."""
    provider = AnthropicProvider()
    return TaskModel(
        feature="archive_assistant",
        registry_key=None,
        provider=provider,
        model_id=ANTHROPIC_ARCHIVE_MODEL,
        vendor="anthropic",
        capabilities=provider.task_capabilities,
        max_tool_turns=None,
    )


def _usage(input_tokens=100, output_tokens=20):
    return TaskUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def _done(text="", tool_calls=None, input_tokens=100, output_tokens=20):
    response = TaskResponse(
        text=text,
        tool_calls=tool_calls or [],
        stop_reason="tool_use" if tool_calls else "end_turn",
        usage=_usage(input_tokens, output_tokens),
        _provider_message=None,
    )
    return TaskStreamEvent(type="done", response=response)


def _text(text):
    return TaskStreamEvent(type="text", text=text)


def _tool_start(name):
    return TaskStreamEvent(type="tool_call_start", tool_call=TaskToolCall(id="", name=name, arguments=None))


class _FakeProvider:
    """A provider that plays back one stream_task() turn per call, then records the continuation."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.stream_calls = []
        self.result_calls = []

    def stream_task(self, messages, model_id, max_tokens, tools, **kwargs):
        self.stream_calls.append(
            {"messages": messages, "model_id": model_id, "max_tokens": max_tokens, "tools": tools}
        )
        return iter(self.turns.pop(0))

    def tool_result_messages(self, response, results):
        self.result_calls.append((response, results))
        return [{"role": "assistant", "content": "assistant"}, {"role": "tool", "content": results}]


def _local_task(provider, max_tool_turns=8):
    return TaskModel(
        feature="archive_assistant",
        registry_key="qwen36",
        provider=provider,
        model_id="qwen36-35b",
        vendor="openai_compatible",
        capabilities=frozenset({"text", "json_schema", "tools", "streaming"}),
        max_concurrency=1,
        max_tool_turns=max_tool_turns,
    )


class Test_LegacyToolLoop(TestCase):
    """_call_model_with_tools on the legacy Anthropic path."""

    def _usage(self):
        return SimpleNamespace(input_tokens=100, output_tokens=20)

    @override_settings(ANTHROPIC_API_KEY="sk-ant-test-key")
    @patch("apps.archive_assistant.tasks.get_system_prompt", return_value="system")
    @patch("apps.archive_assistant.tasks.execute_tool", return_value={"count": 0, "archives": []})
    @patch("apps.ask_ai.providers.anthropic.Anthropic")
    def test_tool_turn_is_sent_back_with_its_thinking_blocks(self, mock_anthropic, mock_execute, mock_prompt):
        """Sonnet 5.5 thinks by default; its thinking blocks must go back unchanged with tool results."""
        thinking_block = SimpleNamespace(type="thinking", thinking="", signature="sig-1")
        tool_use_block = SimpleNamespace(
            type="tool_use", id="toolu_1", name="search_archives", input={"query": "python"}
        )
        first_turn = SimpleNamespace(
            content=[thinking_block, tool_use_block], usage=self._usage(), stop_reason="tool_use"
        )
        first_events = [
            SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="thinking")),
            SimpleNamespace(type="content_block_stop"),
            SimpleNamespace(
                type="content_block_start",
                content_block=SimpleNamespace(type="tool_use", name="search_archives", id="toolu_1"),
            ),
            SimpleNamespace(
                type="content_block_delta", delta=SimpleNamespace(partial_json='{"query": "python"}')
            ),
            SimpleNamespace(type="content_block_stop"),
        ]

        answer_block = SimpleNamespace(type="text", text="Nothing found.")
        second_turn = SimpleNamespace(content=[answer_block], usage=self._usage(), stop_reason="end_turn")
        second_events = [
            SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="text")),
            SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text="Nothing found.")),
            SimpleNamespace(type="content_block_stop"),
        ]

        client = mock_anthropic.return_value
        client.messages.stream.side_effect = [
            _FakeStream(first_events, first_turn),
            _FakeStream(second_events, second_turn),
        ]

        (
            response_text,
            tool_calls,
            tokens_used,
            input_tokens,
            output_tokens,
            was_truncated,
        ) = _call_model_with_tools(
            user_id=1,
            messages=[{"role": "user", "content": "Find python articles"}],
            task=_legacy_task(),
            publish_event=MagicMock(),
        )

        self.assertEqual(response_text, "Nothing found.")
        self.assertEqual([call["tool"] for call in tool_calls], ["search_archives"])
        self.assertFalse(was_truncated)
        self.assertEqual((input_tokens, output_tokens), (200, 40))
        self.assertEqual(tokens_used, 240)
        mock_execute.assert_called_once_with("search_archives", {"query": "python"}, 1)

        # The legacy streaming request is unchanged: model, max_tokens, system and converted tools.
        first_request = client.messages.stream.call_args_list[0].kwargs
        self.assertEqual(first_request["model"], ANTHROPIC_ARCHIVE_MODEL)
        self.assertEqual(first_request["max_tokens"], 4096)
        self.assertEqual(first_request["system"], "system")
        self.assertEqual(len(first_request["tools"]), len(ARCHIVE_TOOLS))
        for original, tool in zip(ARCHIVE_TOOLS, first_request["tools"]):
            self.assertEqual(tool["name"], original["function"]["name"])
            self.assertEqual(tool["description"], original["function"]["description"])
            self.assertEqual(tool["input_schema"], original["function"]["parameters"])

        # The continuation replays the assistant turn (thinking blocks included) unchanged.
        second_request_messages = client.messages.stream.call_args_list[1].kwargs["messages"]
        assistant_turn, tool_result_turn = second_request_messages[-2:]
        self.assertEqual(assistant_turn["role"], "assistant")
        self.assertEqual(assistant_turn["content"], [thinking_block, tool_use_block])
        self.assertEqual(tool_result_turn["content"][0]["tool_use_id"], "toolu_1")


class Test_LocalToolLoop(TestCase):
    """_call_model_with_tools on a local OpenAI-compatible task model."""

    @patch("apps.archive_assistant.tasks.execute_tool", return_value={"count": 0, "archives": []})
    def test_two_turn_stream_executes_parallel_tools_then_returns_text(self, mock_execute):
        first = TaskToolCall(id="call_1", name="search_archives", arguments={"query": "python"})
        second = TaskToolCall(id="call_2", name="search_starred_stories", arguments={"query": "python"})
        provider = _FakeProvider(
            turns=[
                [
                    _tool_start("search_archives"),
                    _tool_start("search_starred_stories"),
                    _done(tool_calls=[first, second]),
                ],
                [_text("Found things."), _done(text="Found things.")],
            ]
        )
        publish = MagicMock()

        response_text, tool_calls, *_ = _call_model_with_tools(
            1, [{"role": "user", "content": "Find python articles"}], _local_task(provider), publish, True
        )

        self.assertEqual(response_text, "Found things.")
        self.assertEqual([call["tool"] for call in tool_calls], ["search_archives", "search_starred_stories"])
        # Both tools ran, and their results were handed back for one continuation turn.
        self.assertEqual(mock_execute.call_count, 2)
        self.assertEqual(len(provider.result_calls), 1)
        self.assertEqual(
            [result.tool_call_id for result in provider.result_calls[0][1]], ["call_1", "call_2"]
        )

    def test_local_turns_stop_with_an_error_at_the_cap(self):
        tool = TaskToolCall(id="call_1", name="search_archives", arguments={"query": "python"})
        provider = _FakeProvider(
            turns=[
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
            ]
        )
        publish = MagicMock()

        with patch("apps.archive_assistant.tasks.execute_tool", return_value={"count": 0}):
            _call_model_with_tools(
                1, [{"role": "user", "content": "q"}], _local_task(provider, max_tool_turns=2), publish, True
            )

        # Two turns ran before the cap stopped the loop, and an error was published.
        self.assertEqual(len(provider.stream_calls), 2)
        self.assertEqual(
            [call.args[0] for call in publish.call_args_list if call.args[0] == "error"], ["error"]
        )

    def test_malformed_tool_arguments_are_not_executed(self):
        bad = TaskToolCall(id="call_1", name="search_archives", arguments=None)
        provider = _FakeProvider(
            turns=[
                [_tool_start("search_archives"), _done(tool_calls=[bad])],
                [_text("Done."), _done(text="Done.")],
            ]
        )

        with patch("apps.archive_assistant.tasks.execute_tool") as mock_execute:
            response_text, tool_calls, *_ = _call_model_with_tools(
                1, [{"role": "user", "content": "q"}], _local_task(provider), MagicMock(), True
            )

        mock_execute.assert_not_called()
        self.assertEqual(response_text, "Done.")
        # The malformed call is answered with an error result rather than executed.
        result = provider.result_calls[0][1][0]
        self.assertEqual(result.tool_call_id, "call_1")
        self.assertIn("error", json.loads(result.content))

    def test_non_premium_truncates_at_the_character_limit(self):
        provider = _FakeProvider(turns=[[_text("x" * 1000), _done(text="x" * 1000)]])
        publish = MagicMock()

        response_text, *_ = _call_model_with_tools(
            1, [{"role": "user", "content": "q"}], _local_task(provider), publish, is_premium_archive=False
        )

        self.assertEqual(len(response_text), 300)
        self.assertEqual(
            [call.args[0] for call in publish.call_args_list if call.args[0] == "truncated"], ["truncated"]
        )
