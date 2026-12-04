"""
Celery tasks for the Archive Assistant.

Handles async processing of AI queries with streaming responses via Redis PubSub.
Runs the multi-turn tool loop through the task-model API, streaming each turn and
executing tool calls in a six-way thread pool.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import redis
from celery import shared_task
from django.conf import settings
from django.contrib.auth.models import User
from django.core.exceptions import ImproperlyConfigured
from django.utils.translation import gettext

from apps.archive_assistant.models import (
    MArchiveAssistantUsage,
    MArchiveConversation,
    MArchiveQuery,
)
from apps.archive_assistant.prompts import get_system_prompt
from apps.archive_assistant.tools import ARCHIVE_TOOLS, execute_tool
from apps.ask_ai.providers import TaskToolResult, get_task_model
from utils import log as logging
from utils.llm_costs import LLMCostTracker
from utils.llm_models import ANTHROPIC_ARCHIVE_MODEL

# Character limit for non-premium users before truncation
FREE_RESPONSE_CHAR_LIMIT = 300


def get_redis_pubsub_connection():
    """Get Redis connection for pubsub."""
    return redis.Redis(connection_pool=settings.REDIS_PUBSUB_POOL)


@shared_task(name="archive-assistant-query")
def process_archive_query(
    user_id, conversation_id, query_id, query_text, model=ANTHROPIC_ARCHIVE_MODEL, is_premium_archive=True
):
    """
    Process an Archive Assistant query through the task-model tool loop.

    This task:
    1. Resolves the archive_assistant task model
    2. Loads conversation history
    3. Runs the multi-turn tool loop, streaming each turn
    4. Streams the response via Redis PubSub
    5. Saves the final response

    Args:
        user_id: User ID
        conversation_id: Conversation ID (ObjectId as string)
        query_id: Query ID (ObjectId as string)
        query_text: The user's question
        model: Model to use (the legacy raw model ID, honored when no task mapping is set)
        is_premium_archive: Whether user has premium archive subscription (full responses)
    """
    r = get_redis_pubsub_connection()

    # Get username for Redis channel (Socket.IO subscribes to username channel)
    try:
        user = User.objects.get(pk=user_id)
        channel = user.username
    except User.DoesNotExist:
        logging.error(f"Archive Assistant: User {user_id} not found")
        return

    def publish_event(event_type, extra=None):
        """Publish event with archive_assistant: prefix for Node.js routing."""
        payload = {
            "type": event_type,
            "query_id": query_id,
            "conversation_id": conversation_id,
        }
        if extra:
            payload.update(extra)
        r.publish(channel, f"archive_assistant:{json.dumps(payload, ensure_ascii=False)}")

    start_time = time.time()

    try:
        # Publish start event
        publish_event("start")

        # Resolve the task model. An unknown registry key or feature is a configuration error,
        # logged and surfaced as "AI model misconfigured" rather than a crash (apps/ask_ai/providers.py).
        try:
            task = get_task_model("archive_assistant", requested_model_id=model)
        except ImproperlyConfigured as error:
            logging.error("Archive Assistant model is misconfigured: %s" % error)
            publish_event("error", {"error": gettext("AI model misconfigured")})
            return

        if not task.provider.is_configured():
            publish_event("error", {"error": gettext("AI model misconfigured")})
            return

        # Get the query object
        try:
            query = MArchiveQuery.objects.get(id=query_id)
        except MArchiveQuery.DoesNotExist:
            publish_event("error", {"error": "Query not found"})
            return

        # Get conversation history for context
        history_messages = _get_conversation_history(conversation_id, limit=10)

        # Build messages for the model
        messages = history_messages + [{"role": "user", "content": query_text}]

        # Run the tool loop (truncates response for non-premium users)
        (
            response_text,
            tool_calls,
            tokens_used,
            input_tokens,
            output_tokens,
            was_truncated,
        ) = _call_model_with_tools(user_id, messages, task, publish_event, is_premium_archive)

        # Calculate duration
        duration_ms = int((time.time() - start_time) * 1000)

        # Record LLM cost with the resolved vendor/model
        LLMCostTracker.record_usage(
            provider=task.vendor,
            model=task.model_id,
            feature="archive_assistant",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            user_id=user_id,
            request_id=query_id,
            metadata={"tool_calls": len(tool_calls), "was_truncated": was_truncated},
        )

        # Save the response
        query.set_response(response_text)
        query.model = task.model_id
        query.duration_ms = duration_ms
        query.tokens_used = tokens_used
        query.tool_calls = tool_calls
        query.save()

        # Update conversation
        try:
            conversation = MArchiveConversation.objects.get(id=conversation_id)
            conversation.last_activity = datetime.now()
            if not conversation.title and response_text:
                # Generate title from first response
                conversation.title = _generate_conversation_title(query_text)
            conversation.save()
        except MArchiveConversation.DoesNotExist:
            pass

        # Record usage
        MArchiveAssistantUsage.record_usage(user_id, task.model_id, tokens_used, source="live")

        # Publish complete event (only if not truncated - truncated event acts as completion)
        if not was_truncated:
            publish_event("complete", {"duration_ms": duration_ms, "tokens_used": tokens_used})

    except Exception as e:
        logging.error(f"Archive Assistant query error: {e}")
        publish_event("error", {"error": str(e)})

        # Save error to query
        try:
            query = MArchiveQuery.objects.get(id=query_id)
            query.error = str(e)
            query.save()
        except Exception:
            pass


def _get_conversation_history(conversation_id, limit=10):
    """Get previous messages in the conversation for context."""
    messages = []

    queries = MArchiveQuery.objects(conversation_id=conversation_id).order_by("-query_date").limit(limit)

    # Reverse to get chronological order
    for query in reversed(list(queries)):
        messages.append({"role": "user", "content": query.query_text})
        response = query.get_response()
        if response:
            messages.append({"role": "assistant", "content": response})

    return messages


def _call_model_with_tools(user_id, messages, task, publish_event, is_premium_archive=True):
    """
    Run the Archive Assistant tool loop through the task-model API.

    Streams each model turn with stream_task(), executes any tool calls in a six-way thread pool,
    and hands the results back with tool_result_messages() so the wire-specific continuation is
    preserved: Anthropic thinking blocks go back unchanged, and OpenAI-compatible turns replay
    their assistant tool_calls. A local model stops with an error after task.max_tool_turns turns;
    the legacy Anthropic path is unbounded.

    Args:
        user_id: User ID for tool execution
        messages: Conversation messages (history plus the user's query, no system message)
        task: The resolved TaskModel
        publish_event: Callback to publish events (type, extra_dict)
        is_premium_archive: Whether user has premium archive (no truncation)

    Returns tuple: (response_text, tool_calls, tokens_used, input_tokens, output_tokens, was_truncated)
    """
    tool_calls = []
    tokens_used = 0
    input_tokens_total = 0
    output_tokens_total = 0
    full_response = ""
    was_truncated = False
    total_chars = 0

    # The system prompt goes into the message list; the Anthropic adapter lifts it back out.
    conversation = [{"role": "system", "content": get_system_prompt()}] + messages
    max_tool_turns = task.max_tool_turns

    turns = 0
    while True:
        if max_tool_turns is not None and turns >= max_tool_turns:
            # The model would need another turn, which a local model is not allowed.
            publish_event(
                "error", {"error": gettext("The AI model made too many tool calls. Please try again.")}
            )
            break
        turns += 1

        response = None
        stream = task.provider.stream_task(
            messages=conversation,
            model_id=task.model_id,
            max_tokens=4096,
            tools=ARCHIVE_TOOLS,
        )
        for event in stream:
            if event.type == "done":
                response = event.response
                break
            if was_truncated:
                # The response is already cut off; keep draining so the done event carries usage.
                continue
            if event.type == "text":
                chunk = event.text
                # Handle truncation for non-premium users.
                if not is_premium_archive:
                    remaining = FREE_RESPONSE_CHAR_LIMIT - total_chars
                    if remaining <= 0:
                        publish_event("truncated", {"reason": "premium_required"})
                        was_truncated = True
                        continue
                    if len(chunk) > remaining:
                        truncated = chunk[:remaining]
                        last_space = truncated.rfind(" ")
                        if last_space > remaining // 2:
                            truncated = truncated[:last_space]
                        full_response += truncated
                        total_chars += len(truncated)
                        publish_event("chunk", {"content": truncated})
                        publish_event("truncated", {"reason": "premium_required"})
                        was_truncated = True
                        continue
                full_response += chunk
                total_chars += len(chunk)
                publish_event("chunk", {"content": chunk})
            elif event.type == "tool_call_start":
                publish_event("tool_call", {"tool": event.tool_call.name, "input": {}})

        if response is None:
            # The stream ended without a done event; nothing more to do.
            break

        if response.usage:
            input_tokens_total += response.usage.input_tokens
            output_tokens_total += response.usage.output_tokens
            tokens_used += response.usage.input_tokens + response.usage.output_tokens

        if was_truncated:
            break

        turn_tool_calls = response.tool_calls
        if not turn_tool_calls:
            # The model answered with no more tools, so the loop is done.
            break

        # Execute the valid tool calls in parallel; a malformed one is answered with an error
        # rather than executed (TaskToolCall.arguments is None for invalid argument JSON).
        def execute_single_tool(call):
            return call, execute_tool(call.name, call.arguments, user_id)

        execution = {}
        valid_calls = [call for call in turn_tool_calls if call.arguments is not None]
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(execute_single_tool, call): call for call in valid_calls}
            for future in as_completed(futures):
                call, result = future.result()
                execution[call.id] = result

        results = []
        for call in turn_tool_calls:
            if call.arguments is None:
                result = {"error": "Invalid tool arguments"}
                result_summary, preview = "Invalid tool arguments", None
            else:
                result = execution[call.id]
                result_summary, preview = _build_tool_summary(call.name, result)

            event_data = {"tool": call.name, "summary": result_summary}
            if preview:
                event_data["preview"] = preview
            publish_event("tool_result", event_data)

            tool_call_data = {
                "tool": call.name,
                "input": call.arguments or {},
                "result_summary": result_summary,
            }
            if preview:
                tool_call_data["preview"] = preview
            tool_calls.append(tool_call_data)

            results.append(TaskToolResult(tool_call_id=call.id, content=json.dumps(result)))

        conversation = conversation + task.provider.tool_result_messages(response, results)

    return full_response, tool_calls, tokens_used, input_tokens_total, output_tokens_total, was_truncated


def _build_tool_summary(tool_name, result):
    """
    Build a human-readable summary and preview from tool result.

    Returns tuple: (summary_string, preview_list_or_none)
    """
    preview = None

    if tool_name == "search_archives":
        count = result.get("count", 0)
        summary = f"Found {count} matching {'article' if count == 1 else 'articles'}"
        archives = result.get("archives", [])[:3]
        if archives:
            preview = [a.get("title", "Untitled")[:60] for a in archives]
    elif tool_name == "get_archive_content":
        title = result.get("title", "article")
        summary = f"Reading: {title[:50]}"
    elif tool_name == "get_archive_summary":
        archive_count = result.get("total_archives", 0)
        summary = f"Archive: {archive_count} {'page' if archive_count == 1 else 'pages'}"
    elif tool_name == "get_recent_archives":
        count = len(result.get("archives", []))
        summary = f"Found {count} recent {'page' if count == 1 else 'pages'}"
        archives = result.get("archives", [])[:3]
        if archives:
            preview = [a.get("title", "Untitled")[:60] for a in archives]
    elif tool_name == "search_starred_stories":
        count = result.get("count", 0)
        summary = f"Found {count} saved {'story' if count == 1 else 'stories'}"
        stories = result.get("stories", [])[:3]
        if stories:
            preview = [s.get("title", "Untitled")[:60] for s in stories]
    elif tool_name == "get_starred_story_content":
        title = result.get("title", "story")
        summary = f"Reading: {title[:50]}"
    elif tool_name == "get_starred_summary":
        saved_count = result.get("total_starred", 0)
        summary = f"Saved: {saved_count} {'story' if saved_count == 1 else 'stories'}"
    elif tool_name == "search_feed_stories":
        count = result.get("count", 0)
        summary = f"Found {count} feed {'story' if count == 1 else 'stories'}"
        stories = result.get("stories", [])[:3]
        if stories:
            preview = [s.get("title", "Untitled")[:60] for s in stories]
    elif tool_name == "get_feed_story_content":
        title = result.get("title", "story")
        summary = f"Reading: {title[:50]}"
    elif tool_name == "search_shared_stories":
        count = result.get("count", 0)
        summary = f"Found {count} shared {'story' if count == 1 else 'stories'}"
        stories = result.get("stories", [])[:3]
        if stories:
            preview = []
            for s in stories:
                title = s.get("title", "Untitled")[:50]
                sharer = s.get("sharer", "")
                if sharer:
                    preview.append(f"{title} (via {sharer})")
                else:
                    preview.append(title)
    else:
        summary = "Retrieved content"

    return summary, preview


def _generate_conversation_title(query_text):
    """Generate a short title from the first query."""
    # Simple truncation for now
    title = query_text[:50]
    if len(query_text) > 50:
        title += "..."
    return title
