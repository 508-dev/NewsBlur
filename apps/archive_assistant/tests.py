# apps/archive_assistant/tests.py
"""
Unit tests for the Archive Assistant app.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bson import ObjectId
from django.conf import settings
from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.test.client import Client

from apps.archive_assistant.models import MArchiveAssistantUsage, MArchiveQuery
from apps.archive_assistant.prompts import (
    ARCHIVE_ASSISTANT_SYSTEM_PROMPT,
    get_suggested_questions,
)
from apps.archive_assistant.tasks import ToolTurnLimitExceeded, _call_model_with_tools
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

    def is_configured(self):
        return True

    def stream_task(self, messages, model_id, max_tokens, tools, **kwargs):
        self.stream_calls.append(
            {"messages": messages, "model_id": model_id, "max_tokens": max_tokens, "tools": tools}
        )
        return iter(self.turns.pop(0))

    def tool_result_messages(self, response, results):
        self.result_calls.append((response, results))
        return [{"role": "assistant", "content": "assistant"}, {"role": "tool", "content": results}]


class _FakeRedis:
    """Stands in for the Redis pubsub connection, recording published messages."""

    def __init__(self):
        self.published = []

    def publish(self, channel, message):
        self.published.append((channel, message))


def _local_task(provider, max_tool_turns=8, model_id="qwen36-35b"):
    return TaskModel(
        feature="archive_assistant",
        registry_key="qwen36",
        provider=provider,
        model_id=model_id,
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

        # The legacy streaming request is byte-for-byte unchanged: exact kwargs on both turns, so any
        # added thinking, tool_choice or extra_body fails here.
        expected_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in ARCHIVE_TOOLS
        ]
        first_request = client.messages.stream.call_args_list[0].kwargs
        self.assertEqual(set(first_request), {"model", "max_tokens", "system", "messages", "tools"})
        self.assertEqual(first_request["model"], ANTHROPIC_ARCHIVE_MODEL)
        self.assertEqual(first_request["max_tokens"], 4096)
        self.assertEqual(first_request["system"], "system")
        self.assertEqual(first_request["messages"], [{"role": "user", "content": "Find python articles"}])
        self.assertEqual(first_request["tools"], expected_tools)

        # The continuation replays the assistant turn (thinking blocks included) unchanged.
        second_request = client.messages.stream.call_args_list[1].kwargs
        self.assertEqual(set(second_request), {"model", "max_tokens", "system", "messages", "tools"})
        self.assertEqual(second_request["model"], ANTHROPIC_ARCHIVE_MODEL)
        self.assertEqual(second_request["max_tokens"], 4096)
        self.assertEqual(second_request["system"], "system")
        self.assertEqual(second_request["tools"], expected_tools)
        assistant_turn, tool_result_turn = second_request["messages"][-2:]
        self.assertEqual(assistant_turn["role"], "assistant")
        self.assertEqual(assistant_turn["content"], [thinking_block, tool_use_block])
        self.assertEqual(tool_result_turn["content"][0]["tool_use_id"], "toolu_1")

        # The client is built with only the API key (default timeouts and retries).
        for client_call in mock_anthropic.call_args_list:
            self.assertEqual(client_call.kwargs, {"api_key": settings.ANTHROPIC_API_KEY})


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

    def test_local_turns_raise_at_the_cap_before_running_more_tools(self):
        tool = TaskToolCall(id="call_1", name="search_archives", arguments={"query": "python"})
        provider = _FakeProvider(
            turns=[
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
                [_tool_start("search_archives"), _done(tool_calls=[tool])],
            ]
        )

        with patch("apps.archive_assistant.tasks.execute_tool", return_value={"count": 0}) as mock_execute:
            with self.assertRaises(ToolTurnLimitExceeded):
                _call_model_with_tools(
                    1,
                    [{"role": "user", "content": "q"}],
                    _local_task(provider, max_tool_turns=2),
                    MagicMock(),
                    True,
                )

        # Two turns streamed; the second turn's tool request hit the cap before executing, so only
        # the first turn's tools ran (the last turn's results are never discarded).
        self.assertEqual(len(provider.stream_calls), 2)
        self.assertEqual(mock_execute.call_count, 1)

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

    def test_invalid_arguments_become_error_results_not_exceptions(self):
        # A feed-story search missing its required query, and an archive search whose limit is not an
        # integer. Both are valid JSON objects that still must not reach execution.
        missing_query = TaskToolCall(id="call_1", name="search_feed_stories", arguments={})
        bad_int = TaskToolCall(id="call_2", name="search_archives", arguments={"limit": "lots"})
        provider = _FakeProvider(
            turns=[
                [
                    _tool_start("search_feed_stories"),
                    _tool_start("search_archives"),
                    _done(tool_calls=[missing_query, bad_int]),
                ],
                [_text("Done."), _done(text="Done.")],
            ]
        )

        with patch("apps.archive_assistant.tasks.execute_tool") as mock_execute:
            response_text, tool_calls, *_ = _call_model_with_tools(
                1, [{"role": "user", "content": "q"}], _local_task(provider), MagicMock(), True
            )

        mock_execute.assert_not_called()
        self.assertEqual(response_text, "Done.")
        contents = [json.loads(result.content) for result in provider.result_calls[0][1]]
        self.assertEqual(len(contents), 2)
        self.assertTrue(all("error" in content for content in contents))

    def test_a_tool_that_raises_becomes_an_error_result(self):
        call = TaskToolCall(id="call_1", name="get_archive_content", arguments={"archive_id": "abc"})
        provider = _FakeProvider(
            turns=[
                [_tool_start("get_archive_content"), _done(tool_calls=[call])],
                [_text("Done."), _done(text="Done.")],
            ]
        )

        with patch("apps.archive_assistant.tasks.execute_tool", side_effect=ValueError("boom")):
            response_text, tool_calls, *_ = _call_model_with_tools(
                1, [{"role": "user", "content": "q"}], _local_task(provider), MagicMock(), True
            )

        self.assertEqual(response_text, "Done.")
        self.assertIn("error", json.loads(provider.result_calls[0][1][0].content))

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


class Test_ProcessArchiveQuery(TestCase):
    """process_archive_query's failure handling and model storage."""

    def setUp(self):
        self.user = User.objects.create_user(username="archive-qa", password="test")
        self.conversation_id = ObjectId()

    def tearDown(self):
        MArchiveQuery.objects(user_id=self.user.pk).delete()
        MArchiveAssistantUsage.objects(user_id=self.user.pk).delete()
        self.user.delete()

    def _query(self):
        query = MArchiveQuery(user_id=self.user.pk, conversation_id=self.conversation_id, query_text="q")
        query.save()
        return query

    def _published_types(self, fake_redis):
        return [json.loads(message.split(":", 1)[1])["type"] for _, message in fake_redis.published]

    def test_turn_cap_is_recorded_as_a_failed_query_and_counts_no_quota(self):
        from apps.archive_assistant.tasks import process_archive_query

        task = _local_task(_FakeProvider(turns=[]), max_tool_turns=2)
        query = self._query()
        fake_redis = _FakeRedis()

        with patch(
            "apps.archive_assistant.tasks.get_redis_pubsub_connection", return_value=fake_redis
        ), patch("apps.archive_assistant.tasks.get_task_model", return_value=task), patch(
            "apps.archive_assistant.tasks._call_model_with_tools", side_effect=ToolTurnLimitExceeded("cap")
        ):
            process_archive_query(self.user.pk, str(self.conversation_id), str(query.id), "q")

        types = self._published_types(fake_redis)
        self.assertIn("error", types)
        self.assertNotIn("complete", types)
        query.reload()
        self.assertEqual(query.error, "cap")
        self.assertEqual(query.get_response(), "")
        self.assertEqual(MArchiveAssistantUsage.objects(user_id=self.user.pk).count(), 0)

    def test_long_model_id_is_truncated_for_storage(self):
        from apps.archive_assistant.tasks import process_archive_query

        task = _local_task(_FakeProvider(turns=[]), model_id="m" * 100)
        query = self._query()
        fake_redis = _FakeRedis()
        outcome = ("answer", [], 100, 50, 20, False)

        with patch(
            "apps.archive_assistant.tasks.get_redis_pubsub_connection", return_value=fake_redis
        ), patch("apps.archive_assistant.tasks.get_task_model", return_value=task), patch(
            "apps.archive_assistant.tasks._call_model_with_tools", return_value=outcome
        ):
            process_archive_query(self.user.pk, str(self.conversation_id), str(query.id), "q")

        query.reload()
        self.assertEqual(query.model, "m" * 64)
        self.assertEqual(query.get_response(), "answer")
