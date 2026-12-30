import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generator, Optional

import anthropic
import httpx
import openai
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from utils import log as logging
from utils.llm_models import (
    ANTHROPIC_ARCHIVE_MODEL,
    ANTHROPIC_CHAT_MODEL,
    ANTHROPIC_CHAT_MODEL_DISPLAY,
    ANTHROPIC_MODEL,
    GOOGLE_MODEL,
    GOOGLE_MODEL_DISPLAY,
    OPENAI_MODEL,
    OPENAI_MODEL_DISPLAY,
    XAI_MODEL,
    XAI_MODEL_DISPLAY,
)

# providers.py: Claude and Gemini count their thinking toward the output limit, and their newest
# models think on every request, so a limit sized for the answer alone cuts it off. Only the tokens
# a model uses are billed.
MIN_OUTPUT_LIMIT = 16384


def _is_placeholder(key):
    """Check if a key is a placeholder (e.g. 'sk-ant-XXXXXXXX...' from settings template)."""
    return bool(re.match(r"^[\w-]*X{8,}$", key))


class TaskModelError(RuntimeError):
    """A task-model request or response cannot be used."""


class UnsupportedTaskCapability(TaskModelError):
    """The selected provider cannot serve a requested task-model capability."""


class TaskResponseError(TaskModelError):
    """The provider returned a malformed task response."""


@dataclass(frozen=True)
class TaskModel:
    feature: str
    registry_key: Optional[str]
    provider: "LLMProvider"
    model_id: str
    vendor: str
    capabilities: frozenset
    max_concurrency: Optional[int] = None
    max_tool_turns: Optional[int] = None


@dataclass(frozen=True)
class TaskUsage:
    input_tokens: int
    output_tokens: int
    web_search_requests: int = 0


@dataclass(frozen=True)
class TaskToolCall:
    id: str
    name: str
    arguments: Optional[dict]


@dataclass(frozen=True)
class TaskToolResult:
    tool_call_id: str
    content: str


@dataclass
class TaskResponse:
    text: str
    tool_calls: list
    stop_reason: Optional[str]
    usage: Optional[TaskUsage]
    _provider_message: object

    def tool_call(self, name):
        return next((call for call in self.tool_calls if call.name == name), None)


@dataclass(frozen=True)
class TaskStreamEvent:
    type: str
    text: Optional[str] = None
    tool_call: Optional[TaskToolCall] = None
    response: Optional[TaskResponse] = None


TASK_MODEL_ERRORS = (TaskModelError, anthropic.AnthropicError, openai.OpenAIError, genai_errors.APIError)


def _token_count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _parse_tool_arguments(raw_arguments):
    if not raw_arguments:
        return {}
    try:
        arguments = json.loads(raw_arguments)
    except (TypeError, ValueError):
        return None
    return arguments if isinstance(arguments, dict) else None


def _extend_tool_name(current, name):
    if not current:
        return name
    if current.startswith(name):
        return current
    if name.startswith(current):
        return name
    return current + name


def _normalized_stop_reason(reason):
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "content_filter": "refusal",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
    }.get(reason, reason)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model_config: Optional[dict] = None):
        self.model_config = model_config or {}
        # Task methods store cache-inclusive input usage; legacy methods store the provider's raw count.
        self._last_input_tokens = 0
        self._last_output_tokens = 0

    @abstractmethod
    def is_configured(self) -> bool:
        """Check if the provider's API key is configured."""
        pass

    @abstractmethod
    def stream_response(
        self, messages: list, model_id: str, thinking_config: Optional[dict] = None
    ) -> Generator[str, None, None]:
        """Stream response chunks from the LLM."""
        pass

    @abstractmethod
    def generate(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        thinking_config: Optional[dict] = None,
    ) -> str:
        """Generate a complete (non-streaming) response from the LLM.

        Returns the full response text. Updates self._last_input_tokens
        and self._last_output_tokens for cost tracking.
        """
        pass

    @property
    @abstractmethod
    def error_types(self) -> tuple:
        """Return tuple of exception types this provider can raise."""
        pass

    @abstractmethod
    def format_error(self, error: Exception) -> str:
        """Format an error message for this provider."""
        pass

    def get_last_usage(self) -> tuple[int, int]:
        """
        Get token usage from the last API call.

        Returns:
            Tuple of (input_tokens, output_tokens)
        """
        return (self._last_input_tokens, self._last_output_tokens)

    task_capabilities = frozenset()

    def _unsupported_task(self, capability):
        raise UnsupportedTaskCapability(f"{type(self).__name__} does not support {capability}")

    def complete_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> TaskResponse:
        self._unsupported_task("task completion")

    def stream_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> Generator[TaskStreamEvent, None, None]:
        self._unsupported_task("task streaming")
        yield  # pragma: no cover

    def tool_result_messages(self, response: TaskResponse, results: list) -> list:
        self._unsupported_task("tool-result continuation")


def _anthropic_task_tool(tool):
    function = tool["function"]
    converted = {
        "name": function["name"],
        "description": function.get("description", ""),
        "input_schema": function.get("parameters", {}),
    }
    return converted


def _anthropic_task_tool_choice(tool_choice):
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return {
            "auto": {"type": "auto"},
            "required": {"type": "any"},
            "none": {"type": "none"},
        }.get(tool_choice, tool_choice)
    if tool_choice.get("type") == "function":
        return {"type": "tool", "name": tool_choice["function"]["name"]}
    return tool_choice


def _openai_task_messages(messages):
    normalized = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "system" and isinstance(content, list):
            message = dict(message)
            message["content"] = "".join(block["text"] for block in content if block.get("type") == "text")
        normalized.append(message)
    return normalized


def _openai_tool_call_dicts(tool_calls):
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in tool_calls or []
    ]


def _openai_assistant_message(message):
    if isinstance(message, dict):
        return dict(message)
    assistant = {"role": "assistant", "content": message.content}
    tool_calls = _openai_tool_call_dicts(getattr(message, "tool_calls", None))
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    return assistant


def _openai_task_response(response):
    if not response.choices:
        raise TaskResponseError("OpenAI-compatible provider returned no choices")
    choice = response.choices[0]
    message = choice.message
    tool_calls = [
        TaskToolCall(
            id=call.id,
            name=call.function.name,
            arguments=_parse_tool_arguments(call.function.arguments),
        )
        for call in getattr(message, "tool_calls", None) or []
    ]
    usage = None
    if response.usage:
        usage = TaskUsage(
            input_tokens=_token_count(response.usage.prompt_tokens),
            output_tokens=_token_count(response.usage.completion_tokens),
        )
    return TaskResponse(
        text=message.content or "",
        tool_calls=tool_calls,
        stop_reason=_normalized_stop_reason(choice.finish_reason),
        usage=usage,
        _provider_message=message,
    )


def _anthropic_task_response(response):
    text = "".join(
        block.text
        for block in response.content
        if getattr(block, "type", "") == "text" and hasattr(block, "text")
    )
    tool_calls = [
        TaskToolCall(
            id=block.id,
            name=block.name,
            arguments=block.input if isinstance(block.input, dict) else None,
        )
        for block in response.content
        if getattr(block, "type", "") == "tool_use"
    ]
    usage = None
    if response.usage:
        server_tool_use = getattr(response.usage, "server_tool_use", None)
        usage = TaskUsage(
            input_tokens=sum(
                _token_count(getattr(response.usage, field, None))
                for field in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            ),
            output_tokens=_token_count(response.usage.output_tokens),
            web_search_requests=_token_count(getattr(server_tool_use, "web_search_requests", None)),
        )
    return TaskResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=response.stop_reason,
        usage=usage,
        _provider_message=response,
    )


class AnthropicProvider(LLMProvider):
    """Anthropic/Claude provider implementation."""

    task_capabilities = frozenset({"text", "json_schema", "tools", "streaming", "server_web_search"})

    def is_configured(self) -> bool:
        key = getattr(settings, "ANTHROPIC_API_KEY", None)
        return bool(key) and key.startswith("sk-ant-") and not _is_placeholder(key)

    def _thinking_kwargs(self, thinking_config: Optional[dict]) -> dict:
        if not thinking_config:
            return {}
        kwargs = {"thinking": thinking_config["thinking"]}
        if "max_tokens" in thinking_config:
            kwargs["max_tokens"] = thinking_config["max_tokens"]
        if "output_config" in thinking_config:
            # providers.py: anthropic 0.75 has no output_config parameter, so it goes in the body.
            kwargs["extra_body"] = {"output_config": thinking_config["output_config"]}
        return kwargs

    def stream_response(
        self, messages: list, model_id: str, thinking_config: Optional[dict] = None
    ) -> Generator[str, None, None]:
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

        # Extract system message and convert to Anthropic format
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        user_messages = [m for m in messages if m["role"] != "system"]

        kwargs = {
            "model": model_id,
            "max_tokens": MIN_OUTPUT_LIMIT,
            "system": system_msg,
            "messages": user_messages,
            **self._thinking_kwargs(thinking_config),
        }

        with client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
            # Get usage after stream completes
            final_message = stream.get_final_message()
            if final_message and final_message.usage:
                self._last_input_tokens = final_message.usage.input_tokens
                self._last_output_tokens = final_message.usage.output_tokens

    def generate(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        thinking_config: Optional[dict] = None,
    ) -> str:
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        user_messages = [m for m in messages if m["role"] != "system"]

        kwargs = {
            "model": model_id,
            "max_tokens": max(max_tokens, MIN_OUTPUT_LIMIT),
            "system": system_msg,
            "messages": user_messages,
            **self._thinking_kwargs(thinking_config),
        }

        response = client.messages.create(**kwargs)

        if response.usage:
            self._last_input_tokens = response.usage.input_tokens
            self._last_output_tokens = response.usage.output_tokens

        return "".join(block.text for block in response.content if hasattr(block, "text"))

    @property
    def error_types(self) -> tuple:
        return (anthropic.APIConnectionError, anthropic.APIStatusError)

    def format_error(self, error: Exception) -> str:
        if isinstance(error, anthropic.APIConnectionError):
            return "Anthropic API connection error"
        if isinstance(error, anthropic.APIStatusError):
            # Check for common error types
            if error.status_code == 401:
                return "Anthropic API key is invalid. Please check your ANTHROPIC_API_KEY setting."
            if error.status_code == 403:
                return "Anthropic API access denied. Your API key may be invalid, expired, or lack permissions. Please check your ANTHROPIC_API_KEY setting."
            if error.status_code == 429:
                return "Anthropic API rate limit exceeded. Please try again later."
        return f"Anthropic API error: {str(error)}"

    def _task_client(self, timeout=None, connect_timeout=None, max_retries=None):
        kwargs = {"api_key": settings.ANTHROPIC_API_KEY}
        if connect_timeout is not None:
            if timeout is None:
                raise ValueError("connect_timeout requires timeout")
            kwargs["timeout"] = anthropic.Timeout(timeout, connect=connect_timeout)
        elif timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return anthropic.Anthropic(**kwargs)

    def _task_request(
        self,
        messages,
        model_id,
        max_tokens,
        tools,
        tool_choice,
        json_schema,
        schema_name,
        effort,
        server_tools,
        timeout,
        connect_timeout,
        max_retries,
    ):
        client = self._task_client(timeout, connect_timeout, max_retries)
        system_message = next((message for message in messages if message["role"] == "system"), None)
        kwargs = {
            "model": model_id,
            "max_tokens": max_tokens,
            "messages": [message for message in messages if message["role"] != "system"],
        }
        if system_message is not None:
            kwargs["system"] = system_message["content"]
        converted_tools = [_anthropic_task_tool(tool) for tool in tools or []]
        converted_tools.extend(server_tools or [])
        if converted_tools:
            kwargs["tools"] = converted_tools
        converted_choice = _anthropic_task_tool_choice(tool_choice)
        if converted_choice is not None:
            kwargs["tool_choice"] = converted_choice
        output_config = {}
        if effort is not None:
            output_config["effort"] = effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["extra_body"] = {"output_config": output_config}
        return client, kwargs

    def complete_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> TaskResponse:
        client, kwargs = self._task_request(
            messages,
            model_id,
            max_tokens,
            tools,
            tool_choice,
            json_schema,
            schema_name,
            effort,
            server_tools,
            timeout,
            connect_timeout,
            max_retries,
        )
        response = _anthropic_task_response(client.messages.create(**kwargs))
        if response.usage:
            self._last_input_tokens = response.usage.input_tokens
            self._last_output_tokens = response.usage.output_tokens
        return response

    def stream_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> Generator[TaskStreamEvent, None, None]:
        client, kwargs = self._task_request(
            messages,
            model_id,
            max_tokens,
            tools,
            tool_choice,
            json_schema,
            schema_name,
            effort,
            server_tools,
            timeout,
            connect_timeout,
            max_retries,
        )
        with client.messages.stream(**kwargs) as stream:
            tool_calls = []
            current_tool_id = None
            current_tool_name = None
            current_tool_input = ""
            for event in stream:
                if event.type == "content_block_delta":
                    if hasattr(event.delta, "text"):
                        yield TaskStreamEvent(type="text", text=event.delta.text)
                    elif hasattr(event.delta, "partial_json"):
                        current_tool_input += event.delta.partial_json
                elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                    current_tool_id = event.content_block.id
                    current_tool_name = event.content_block.name
                    current_tool_input = ""
                    yield TaskStreamEvent(
                        type="tool_call_start",
                        tool_call=TaskToolCall(id=current_tool_id, name=current_tool_name, arguments=None),
                    )
                elif event.type == "content_block_stop" and current_tool_id:
                    tool_call = TaskToolCall(
                        id=current_tool_id,
                        name=current_tool_name,
                        arguments=_parse_tool_arguments(current_tool_input),
                    )
                    tool_calls.append(tool_call)
                    yield TaskStreamEvent(type="tool_call", tool_call=tool_call)
                    current_tool_id = None
                    current_tool_name = None
                    current_tool_input = ""
            final_message = stream.get_final_message()
        response = _anthropic_task_response(final_message)
        response.tool_calls = tool_calls or response.tool_calls
        if response.usage:
            self._last_input_tokens = response.usage.input_tokens
            self._last_output_tokens = response.usage.output_tokens
        yield TaskStreamEvent(type="done", response=response)

    def tool_result_messages(self, response: TaskResponse, results: list) -> list:
        assistant_content = response._provider_message.content
        tool_results = [
            {
                "type": "tool_result",
                "tool_use_id": result.tool_call_id,
                "content": result.content,
            }
            for result in results
        ]
        return [
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": tool_results},
        ]


class OpenAIProvider(LLMProvider):
    """OpenAI provider implementation."""

    task_capabilities = frozenset({"text", "json_schema", "tools", "streaming"})

    def is_configured(self) -> bool:
        key = getattr(settings, "OPENAI_API_KEY", None)
        return bool(key) and key.startswith("sk-") and not _is_placeholder(key)

    def _client(self, timeout=None, connect_timeout=None, max_retries=None):
        kwargs = {"api_key": settings.OPENAI_API_KEY}
        if connect_timeout is not None:
            if timeout is None:
                raise ValueError("connect_timeout requires timeout")
            kwargs["timeout"] = httpx.Timeout(timeout, connect=connect_timeout)
        elif timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return openai.OpenAI(**kwargs)

    def _token_limit(self, max_tokens: int) -> dict:
        # providers.py: OpenAI reasoning models (gpt-5-*) include internal reasoning
        # tokens in max_completion_tokens, so we need a much higher limit to leave
        # room for actual content output after reasoning.
        return {"max_completion_tokens": max(max_tokens * 5, 16384)}

    def _merged_extra_body(self, thinking_config: Optional[dict] = None) -> dict:
        if thinking_config and "reasoning_effort" in thinking_config:
            return {"reasoning_effort": thinking_config["reasoning_effort"]}
        return {}

    def stream_response(
        self, messages: list, model_id: str, thinking_config: Optional[dict] = None
    ) -> Generator[str, None, None]:
        client = self._client()
        kwargs = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        extra_body = self._merged_extra_body(thinking_config)
        if extra_body:
            kwargs["extra_body"] = extra_body

        response = client.chat.completions.create(**kwargs)

        for chunk in response:
            # The final chunk contains usage info
            if chunk.usage:
                self._last_input_tokens = chunk.usage.prompt_tokens
                self._last_output_tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def generate(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        thinking_config: Optional[dict] = None,
    ) -> str:
        client = self._client()
        kwargs = {
            "model": model_id,
            "messages": messages,
            **self._token_limit(max_tokens),
        }
        extra_body = self._merged_extra_body(thinking_config)
        if extra_body:
            kwargs["extra_body"] = extra_body

        response = client.chat.completions.create(**kwargs)

        if response.usage:
            self._last_input_tokens = response.usage.prompt_tokens
            self._last_output_tokens = response.usage.completion_tokens

        return response.choices[0].message.content or ""

    @property
    def error_types(self) -> tuple:
        return (openai.APITimeoutError, openai.APIError)

    def format_error(self, error: Exception) -> str:
        if isinstance(error, openai.APITimeoutError):
            return "OpenAI API timeout"
        if isinstance(error, openai.APIStatusError):
            if error.status_code == 401:
                return "OpenAI API key is invalid. Please check your OPENAI_API_KEY setting."
            if error.status_code == 403:
                return "OpenAI API access denied. Your API key may be invalid or lack permissions. Please check your OPENAI_API_KEY setting."
            if error.status_code == 429:
                return "OpenAI API rate limit exceeded. Please try again later."
        return f"OpenAI API error: {str(error)}"

    def _task_request(
        self,
        messages,
        model_id,
        max_tokens,
        tools,
        tool_choice,
        json_schema,
        schema_name,
        effort,
        server_tools,
        timeout,
        connect_timeout,
        max_retries,
    ):
        if server_tools:
            self._unsupported_task("server tools")
        client = self._client(timeout, connect_timeout, max_retries)
        kwargs = {
            "model": model_id,
            "messages": _openai_task_messages(messages),
            **self._token_limit(max_tokens),
        }
        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name or "task_response",
                    "strict": self.model_config.get("task_json_schema_strict", True),
                    "schema": json_schema,
                },
            }
        extra_body = self._merged_extra_body()
        if extra_body:
            kwargs["extra_body"] = extra_body
        return client, kwargs

    def complete_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> TaskResponse:
        client, kwargs = self._task_request(
            messages,
            model_id,
            max_tokens,
            tools,
            tool_choice,
            json_schema,
            schema_name,
            effort,
            server_tools,
            timeout,
            connect_timeout,
            max_retries,
        )
        response = _openai_task_response(client.chat.completions.create(**kwargs))
        if response.usage:
            self._last_input_tokens = response.usage.input_tokens
            self._last_output_tokens = response.usage.output_tokens
        return response

    def stream_task(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        *,
        tools: Optional[list] = None,
        tool_choice: Optional[object] = None,
        json_schema: Optional[dict] = None,
        schema_name: Optional[str] = None,
        effort: Optional[str] = None,
        server_tools: Optional[list] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> Generator[TaskStreamEvent, None, None]:
        client, kwargs = self._task_request(
            messages,
            model_id,
            max_tokens,
            tools,
            tool_choice,
            json_schema,
            schema_name,
            effort,
            server_tools,
            timeout,
            connect_timeout,
            max_retries,
        )
        kwargs.update({"stream": True, "stream_options": {"include_usage": True}})
        chunks = client.chat.completions.create(**kwargs)
        text_parts = []
        tool_parts = {}
        finish_reason = None
        usage = None
        for chunk in chunks:
            if chunk.usage:
                usage = TaskUsage(
                    input_tokens=_token_count(chunk.usage.prompt_tokens),
                    output_tokens=_token_count(chunk.usage.completion_tokens),
                )
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            delta = choice.delta
            if delta.content:
                text_parts.append(delta.content)
                yield TaskStreamEvent(type="text", text=delta.content)
            for delta_call in delta.tool_calls or []:
                index = delta_call.index
                part = tool_parts.setdefault(index, {"id": "", "name": "", "arguments": "", "started": False})
                part["id"] = delta_call.id or part["id"]
                function = getattr(delta_call, "function", None)
                name = getattr(function, "name", None)
                arguments = getattr(function, "arguments", None)
                if name:
                    part["name"] = _extend_tool_name(part["name"], name)
                if arguments:
                    part["arguments"] += arguments
                if not part["started"] and part["id"] and part["name"]:
                    part["started"] = True
                    yield TaskStreamEvent(
                        type="tool_call_start",
                        tool_call=TaskToolCall(id=part["id"], name=part["name"], arguments=None),
                    )
        tool_calls = []
        raw_tool_calls = []
        for index, part in sorted(tool_parts.items()):
            tool_call = TaskToolCall(
                id=part["id"],
                name=part["name"],
                arguments=_parse_tool_arguments(part["arguments"]),
            )
            tool_calls.append(tool_call)
            raw_tool_calls.append(
                {
                    "id": part["id"],
                    "type": "function",
                    "function": {"name": part["name"], "arguments": part["arguments"]},
                }
            )
            yield TaskStreamEvent(type="tool_call", tool_call=tool_call)
        text = "".join(text_parts)
        assistant_message = {"role": "assistant", "content": text or None}
        if raw_tool_calls:
            assistant_message["tool_calls"] = raw_tool_calls
        response = TaskResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=_normalized_stop_reason(finish_reason),
            usage=usage,
            _provider_message=assistant_message,
        )
        if usage:
            self._last_input_tokens = usage.input_tokens
            self._last_output_tokens = usage.output_tokens
        yield TaskStreamEvent(type="done", response=response)

    def tool_result_messages(self, response: TaskResponse, results: list) -> list:
        messages = [_openai_assistant_message(response._provider_message)]
        messages.extend(
            {
                "role": "tool",
                "tool_call_id": result.tool_call_id,
                "content": result.content,
            }
            for result in results
        )
        return messages


class OpenAICompatibleProvider(OpenAIProvider):
    """A server that speaks OpenAI's Chat Completions API, such as Ollama, vLLM, llama.cpp,
    LM Studio or OpenRouter. Each ASK_AI_MODELS or BRIEFING_MODELS entry with
    "provider": "openai_compatible" names its server with "base_url" and, when the server
    checks one, its key with "api_key". apps/ask_ai/providers.py

    Optional "extra_body" adds request fields to both streaming and non-streaming
    calls, for example {"top_k": 40}. Explicit thinking_config.reasoning_effort
    overrides the same field in extra_body; other fields pass through unchanged.

    Non-streaming calls accept "max_tokens_parameter" (default "max_tokens") and
    "max_tokens_multiplier" (default 1) to name and scale the caller's token limit.
    Most local & hosted providers include reasoning in the token budget; the
    multiplier works around this (see "OpenAIProvider._token_limit()").
    """

    # providers.py: The OpenAI SDK won't build a client without a key, and servers without
    # authentication ignore it. Never fall back to OPENAI_API_KEY, which would hand the
    # hosted key to a server it wasn't issued for.
    UNAUTHENTICATED_API_KEY = "unused"
    task_capabilities = frozenset({"text", "json_schema", "tools", "streaming"})

    def is_configured(self) -> bool:
        return bool(self.model_config.get("base_url"))

    def _client(self, timeout=None, connect_timeout=None, max_retries=None):
        kwargs = {
            "base_url": self.model_config["base_url"],
            "api_key": self.model_config.get("api_key") or self.UNAUTHENTICATED_API_KEY,
        }
        if connect_timeout is not None:
            if timeout is None:
                raise ValueError("connect_timeout requires timeout")
            kwargs["timeout"] = httpx.Timeout(timeout, connect=connect_timeout)
        elif timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return openai.OpenAI(**kwargs)

    def format_error(self, error: Exception) -> str:
        # providers.py: OpenAIProvider's messages point at OPENAI_API_KEY, which this server never sees.
        name = self.model_config.get("vendor_display") or "OpenAI-compatible"
        if isinstance(error, openai.APITimeoutError):
            return f"{name} API timeout"
        status_code = getattr(error, "status_code", None)
        if status_code in (401, 403):
            return f"{name} rejected the API key. Please check this model's api_key setting."
        if status_code == 429:
            return f"{name} API rate limit exceeded. Please try again later."
        return f"{name} API error: {str(error)}"

    def _token_limit(self, max_tokens: int) -> dict:
        parameter = self.model_config.get("max_tokens_parameter", "max_tokens")
        multiplier = self.model_config.get("max_tokens_multiplier", 1)
        return {parameter: int(max_tokens * multiplier)}

    def _merged_extra_body(self, thinking_config: Optional[dict] = None) -> dict:
        extra_body = dict(self.model_config.get("extra_body") or {})
        extra_body.update(super()._merged_extra_body(thinking_config))
        return extra_body


class XAIProvider(LLMProvider):
    """SpaceXSI (formerly xAI) Grok provider implementation (OpenAI-compatible API)."""

    def is_configured(self) -> bool:
        key = getattr(settings, "XAI_GROK_API_KEY", None)
        return bool(key) and key.startswith("xai-") and not _is_placeholder(key)

    def stream_response(
        self, messages: list, model_id: str, thinking_config: Optional[dict] = None
    ) -> Generator[str, None, None]:
        client = openai.OpenAI(
            api_key=settings.XAI_GROK_API_KEY,
            base_url="https://api.x.ai/v1",
        )
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
        )

        for chunk in response:
            # The final chunk contains usage info
            if chunk.usage:
                self._last_input_tokens = chunk.usage.prompt_tokens
                self._last_output_tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def generate(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        thinking_config: Optional[dict] = None,
    ) -> str:
        client = openai.OpenAI(
            api_key=settings.XAI_GROK_API_KEY,
            base_url="https://api.x.ai/v1",
        )
        # providers.py: Use higher limit like OpenAI to handle potential reasoning models
        effective_max = max(max_tokens * 5, 16384)
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_completion_tokens=effective_max,
        )

        if response.usage:
            self._last_input_tokens = response.usage.prompt_tokens
            self._last_output_tokens = response.usage.completion_tokens

        return response.choices[0].message.content or ""

    @property
    def error_types(self) -> tuple:
        return (openai.APITimeoutError, openai.APIError)

    def format_error(self, error: Exception) -> str:
        if isinstance(error, openai.APITimeoutError):
            return "SpaceXSI API timeout"
        if isinstance(error, openai.APIStatusError):
            if error.status_code == 401:
                return "SpaceXSI API key is invalid. Please check your XAI_GROK_API_KEY setting."
            if error.status_code == 403:
                return "SpaceXSI API access denied. The account may be out of credits, or your API key may be invalid or lack permissions. Please check your XAI_GROK_API_KEY setting."
            if error.status_code == 429:
                return "SpaceXSI API rate limit exceeded. Please try again later."
        return f"SpaceXSI API error: {str(error)}"


class GeminiProvider(LLMProvider):
    """Google Gemini provider implementation."""

    def is_configured(self) -> bool:
        key = getattr(settings, "GOOGLE_GEMINI_API_KEY", None)
        return bool(key) and len(key) > 20 and not _is_placeholder(key)

    def _save_usage(self, response):
        """Google bills thinking as output but reports it apart from the answer's tokens."""
        usage = getattr(response, "usage_metadata", None)
        if usage:
            self._last_input_tokens = usage.prompt_token_count or 0
            self._last_output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

    def stream_response(
        self, messages: list, model_id: str, thinking_config: Optional[dict] = None
    ) -> Generator[str, None, None]:
        client = genai.Client(api_key=settings.GOOGLE_GEMINI_API_KEY)

        # Extract system message for config
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        config_kwargs = {}
        if system_msg:
            config_kwargs["system_instruction"] = system_msg
        if thinking_config:
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_budget=thinking_config.get("thinking_budget", -1)
            )
        config = genai_types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        # Convert messages to Gemini format (user/model roles, not assistant)
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else m["role"]
            contents.append(
                genai_types.Content(role=role, parts=[genai_types.Part.from_text(text=m["content"])])
            )

        response = client.models.generate_content_stream(model=model_id, contents=contents, config=config)

        last_chunk = None
        for chunk in response:
            last_chunk = chunk
            if chunk.text:
                yield chunk.text

        # Get usage from the last chunk's usage_metadata
        if last_chunk:
            self._save_usage(last_chunk)

    def generate(
        self,
        messages: list,
        model_id: str,
        max_tokens: int = 4096,
        thinking_config: Optional[dict] = None,
    ) -> str:
        client = genai.Client(api_key=settings.GOOGLE_GEMINI_API_KEY)

        system_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        config_kwargs = {}
        if system_msg:
            config_kwargs["system_instruction"] = system_msg
        config_kwargs["max_output_tokens"] = max(max_tokens, MIN_OUTPUT_LIMIT)
        if thinking_config:
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_budget=thinking_config.get("thinking_budget", -1)
            )
        config = genai_types.GenerateContentConfig(**config_kwargs)

        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else m["role"]
            contents.append(
                genai_types.Content(role=role, parts=[genai_types.Part.from_text(text=m["content"])])
            )

        response = client.models.generate_content(model=model_id, contents=contents, config=config)

        self._save_usage(response)

        return response.text or ""

    @property
    def error_types(self) -> tuple:
        return (genai_errors.APIError,)

    def format_error(self, error: Exception) -> str:
        if isinstance(error, genai_errors.ServerError):
            return "Google API server error"
        if isinstance(error, genai_errors.ClientError):
            return f"Google API client error: {str(error)}"
        return f"Google API error: {str(error)}"


# All LLM provider exception types for catching in task code
LLM_EXCEPTIONS = (
    anthropic.APIConnectionError,
    anthropic.APIStatusError,
    openai.APITimeoutError,
    openai.APIError,
    genai_errors.APIError,
)


def is_refused_llm_error(error):
    """
    Did the provider refuse to serve the account: a bad key, no credits left, a spending
    limit, or a rate limit? Retrying the same provider won't help, but another one can.
    SpaceXSI (formerly xAI) answers 403 once its credits run out. apps/ask_ai/providers.py
    """
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        # providers.py: google-genai reports the HTTP status as `code` instead
        status_code = getattr(error, "code", None)
    return status_code in (401, 402, 403, 429)


# Provider classes by vendor slug, used for settings override resolution
PROVIDER_CLASSES = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "google": GeminiProvider,
    "xai": XAIProvider,
}

# providers.py: Optional per-model settings copied from ASK_AI_MODELS and BRIEFING_MODELS.
# Everything from base_url on is read only by OpenAICompatibleProvider. get_models_for_frontend
# and get_briefing_models_for_frontend leave them out, so they never reach a browser.
OPTIONAL_MODEL_SETTINGS = (
    "thinking_config",
    "thinking_model_id",
    "base_url",
    "api_key",
    "extra_body",
    "max_tokens_parameter",
    "max_tokens_multiplier",
    "task_max_concurrency",
    "task_max_tool_turns",
    "task_json_schema_strict",
    "warmup",
)


# Model registry: single source of truth for all model configuration.
# Registry keys are stable vendor slugs so model upgrades never rename keys —
# to upgrade a model, only change the IDs/display names in utils/llm_models.py.
# Frontend dropdowns are populated from this dict.
_DEFAULT_MODELS = {
    "anthropic": {
        "provider_class": AnthropicProvider,
        "model_id": ANTHROPIC_CHAT_MODEL,
        "display_name": ANTHROPIC_CHAT_MODEL_DISPLAY,
        "vendor": "anthropic",
        "vendor_display": "Anthropic",
        "order": 1,
        # Claude 5 models reject the old {"type": "enabled", "budget_tokens": N}
        # shape with a 400 — adaptive is the only on-mode, with depth controlled
        # by output_config.effort. Sonnet 5.6 thinks at "medium" when it is omitted,
        # which is what a reader who didn't ask for more thinking gets.
        "thinking_config": {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "max_tokens": 16384,
        },
    },
    "openai": {
        "provider_class": OpenAIProvider,
        "model_id": OPENAI_MODEL,
        "display_name": OPENAI_MODEL_DISPLAY,
        "vendor": "openai",
        "vendor_display": "OpenAI",
        "order": 2,
        "thinking_config": {
            "reasoning_effort": "high",
        },
    },
    "google": {
        "provider_class": GeminiProvider,
        "model_id": GOOGLE_MODEL,
        "display_name": GOOGLE_MODEL_DISPLAY,
        "vendor": "google",
        "vendor_display": "Google",
        "order": 3,
        "thinking_config": {
            "thinking_budget": -1,
        },
    },
    "xai": {
        "provider_class": XAIProvider,
        "model_id": XAI_MODEL,
        "display_name": XAI_MODEL_DISPLAY,
        "vendor": "xai",
        "vendor_display": "SpaceXSI",
        "order": 4,
    },
}

# Legacy registry keys from before keys became vendor slugs (Aug 2026). Old
# mobile clients and stored user preferences still send these — resolve them
# instead of falling back to the default model. Never reuse these as new keys.
MODEL_ALIASES = {
    # Legacy Ask AI keys
    "opus": "anthropic",
    "gpt-5.2": "openai",
    "gemini-3": "google",
    "grok-4.1": "xai",
    # Legacy briefing keys
    # providers.py: "haiku" users picked the cheap Anthropic tier back when the
    # briefing's Claude option was Haiku. The "anthropic" registry entry is now
    # Sonnet-class (chat tier), so route them to the cheap default (Luna)
    # instead of silently upgrading them to a ~20x more expensive model.
    "haiku": "openai",
    "gpt-5-mini": "openai",
    "gemini-flash-lite": "google",
    "grok-4.1-fast": "xai",
}


def _resolve_key(model_name, registry):
    """Resolve a model key against a registry, mapping legacy keys via MODEL_ALIASES."""
    if model_name in registry:
        return model_name
    return MODEL_ALIASES.get(model_name, model_name)


def _valid_registry_default(model_name, registry, fallback="openai"):
    model_name = _resolve_key(model_name, registry)
    if model_name in registry:
        return model_name
    if fallback in registry:
        return fallback
    return next(iter(registry))


def _load_models():
    """Load models, applying settings override if ASK_AI_MODELS is defined.

    Self-hosters can define ASK_AI_MODELS in settings as a dict of model configs:
        ASK_AI_MODELS = {
            "my-model": {
                "provider": "openai",  # one of: anthropic, openai, google, xai, openai_compatible
                "model_id": "gpt-4o-mini",
                "display_name": "GPT-4o Mini",
                "order": 1,
            },
        }
    """
    custom = getattr(settings, "ASK_AI_MODELS", None)
    if not custom:
        return _DEFAULT_MODELS

    models = {}
    for key, cfg in custom.items():
        provider_slug = cfg.get("provider", cfg.get("vendor", ""))
        provider_class = PROVIDER_CLASSES.get(provider_slug)
        if not provider_class:
            continue
        entry = {
            "provider_class": provider_class,
            "model_id": cfg["model_id"],
            "display_name": cfg.get("display_name", key),
            "vendor": provider_slug,
            "vendor_display": cfg.get("vendor_display", provider_slug.title()),
            "order": cfg.get("order", 99),
        }
        for name in OPTIONAL_MODEL_SETTINGS:
            if name in cfg:
                entry[name] = cfg[name]
        models[key] = entry
    return models if models else _DEFAULT_MODELS


MODELS = _load_models()
VALID_MODELS = list(MODELS.keys())
DEFAULT_MODEL = _valid_registry_default(
    getattr(settings, "ASK_AI_MODEL", "anthropic"), MODELS, fallback="anthropic"
)

# MODEL_VENDORS includes both current and historical models for metrics tracking.
# When retiring a model, remove it from MODELS above but keep it here.
MODEL_VENDORS = {
    **{key: m["vendor"] for key, m in MODELS.items()},
    # Historical models (kept for metrics)
    "opus": "anthropic",
    "haiku": "anthropic",
    "gpt-5.2": "openai",
    "gpt-5-mini": "openai",
    "gpt-5.1": "openai",
    "gpt-4.1": "openai",
    "gemini-3": "google",
    "gemini-flash-lite": "google",
    "grok-4.1": "xai",
    "grok-4.1-fast": "xai",
    "grok-4": "xai",
}


def get_models_for_frontend() -> list:
    """Get model list for frontend JavaScript consumption.

    Returns a sorted list of dicts with key, display_name, vendor, vendor_display and is_default,
    which marks the ASK_AI_MODEL a user starts on before choosing one.
    Passed to the frontend via the template tag pipeline as NEWSBLUR.Globals.ask_ai_models.
    """
    return sorted(
        [
            {
                "key": key,
                "display_name": m["display_name"],
                "vendor": m["vendor"],
                "vendor_display": m["vendor_display"],
                "is_default": key == DEFAULT_MODEL,
            }
            for key, m in MODELS.items()
        ],
        key=lambda x: MODELS[x["key"]].get("order", 99),
    )


def get_available_models() -> list:
    """Return public model details only for providers configured on this server."""
    return [
        {
            **entry,
            "warmup": MODELS[entry["key"]].get("warmup") is True
            and MODELS[entry["key"]]["provider_class"] is OpenAICompatibleProvider,
        }
        for entry in get_models_for_frontend()
        if MODELS[entry["key"]]["provider_class"](MODELS[entry["key"]]).is_configured()
    ]


def resolve_available_model(model_name: str) -> Optional[str]:
    """Choose an available model or the configured default, without probing the backend."""
    key = _resolve_key(model_name, MODELS) if model_name else DEFAULT_MODEL
    if key not in MODELS or not MODELS[key]["provider_class"](MODELS[key]).is_configured():
        key = DEFAULT_MODEL
    if key not in MODELS or not MODELS[key]["provider_class"](MODELS[key]).is_configured():
        return None
    return key


def get_provider(model_name: str, thinking: bool = False) -> tuple[LLMProvider, str, Optional[dict]]:
    """
    Get a provider instance, model ID, and optional thinking config for the given model name.

    Returns:
        Tuple of (provider_instance, model_id, thinking_config)
    """
    model_name = _resolve_key(model_name, MODELS)
    if model_name not in MODELS:
        model_name = DEFAULT_MODEL

    model = MODELS[model_name]
    if thinking:
        model_id = model.get("thinking_model_id", model["model_id"])
        thinking_config = model.get("thinking_config")
    else:
        model_id = model["model_id"]
        thinking_config = None
    return model["provider_class"](model), model_id, thinking_config


# Briefing model registry: keys are the same stable vendor slugs as the Ask AI
# registry. Anthropic uses the chat tier (Sonnet-class) from utils/llm_models.py
# to match Ask AI; the other vendors stay on their cheap models.
_DEFAULT_BRIEFING_MODELS = {
    "anthropic": {
        "provider_class": AnthropicProvider,
        "model_id": ANTHROPIC_CHAT_MODEL,
        "display_name": ANTHROPIC_CHAT_MODEL_DISPLAY,
        "vendor": "anthropic",
        "vendor_display": "Anthropic",
        "order": 1,
    },
    "openai": {
        "provider_class": OpenAIProvider,
        "model_id": OPENAI_MODEL,
        "display_name": OPENAI_MODEL_DISPLAY,
        "vendor": "openai",
        "vendor_display": "OpenAI",
        "order": 2,
        "thinking_config": {
            "reasoning_effort": "medium",
        },
    },
    "google": {
        "provider_class": GeminiProvider,
        "model_id": GOOGLE_MODEL,
        "display_name": GOOGLE_MODEL_DISPLAY,
        "vendor": "google",
        "vendor_display": "Google",
        "order": 3,
    },
    "xai": {
        "provider_class": XAIProvider,
        "model_id": XAI_MODEL,
        "display_name": XAI_MODEL_DISPLAY,
        "vendor": "xai",
        "vendor_display": "SpaceXSI",
        "order": 4,
    },
}


def _load_briefing_models():
    """Load briefing models, applying settings override if BRIEFING_MODELS is defined.

    Self-hosters can define BRIEFING_MODELS in settings as a dict of model configs:
        BRIEFING_MODELS = {
            "my-model": {
                "provider": "openai",
                "model_id": "gpt-4o-mini",
                "display_name": "GPT-4o Mini",
                "order": 1,
            },
        }
    """
    custom = getattr(settings, "BRIEFING_MODELS", None)
    if not custom:
        return _DEFAULT_BRIEFING_MODELS

    models = {}
    for key, cfg in custom.items():
        provider_slug = cfg.get("provider", cfg.get("vendor", ""))
        provider_class = PROVIDER_CLASSES.get(provider_slug)
        if not provider_class:
            continue
        entry = {
            "provider_class": provider_class,
            "model_id": cfg["model_id"],
            "display_name": cfg.get("display_name", key),
            "vendor": provider_slug,
            "vendor_display": cfg.get("vendor_display", provider_slug.title()),
            "order": cfg.get("order", 99),
        }
        for name in OPTIONAL_MODEL_SETTINGS:
            if name in cfg:
                entry[name] = cfg[name]
        models[key] = entry
    return models if models else _DEFAULT_BRIEFING_MODELS


BRIEFING_MODELS = _load_briefing_models()
VALID_BRIEFING_MODELS = list(BRIEFING_MODELS.keys())


DEFAULT_BRIEFING_MODEL = _valid_registry_default(
    getattr(settings, "BRIEFING_MODEL", "openai"), BRIEFING_MODELS
)
DEFAULT_WEBFEED_MODEL = _valid_registry_default(getattr(settings, "WEBFEED_MODEL", "openai"), BRIEFING_MODELS)


def resolve_briefing_model_key(model_name: Optional[str]) -> Optional[str]:
    """Resolve a stored/POSTed briefing model key to a current registry key.

    Maps legacy keys via MODEL_ALIASES (e.g. "haiku" -> "openai", the cheap
    tier its users originally chose; "gpt-5-mini" -> "openai"). Returns None
    when the key isn't recognized so callers can fall back to the server default.
    """
    if not model_name:
        return None
    model_name = _resolve_key(model_name, BRIEFING_MODELS)
    return model_name if model_name in BRIEFING_MODELS else None


def get_briefing_models_for_frontend() -> list:
    """Get briefing model list for frontend JavaScript consumption.

    Returns a sorted list of dicts with key, display_name, vendor, vendor_display.
    """
    return sorted(
        [
            {
                "key": key,
                "display_name": m["display_name"],
                "vendor": m["vendor"],
                "vendor_display": m["vendor_display"],
            }
            for key, m in BRIEFING_MODELS.items()
        ],
        key=lambda x: BRIEFING_MODELS[x["key"]].get("order", 99),
    )


def get_briefing_model_config(model_name: Optional[str]) -> tuple[str, dict]:
    """Return the resolved briefing model key and config, falling back to the server default."""
    model_name = resolve_briefing_model_key(model_name) or DEFAULT_BRIEFING_MODEL
    if model_name not in BRIEFING_MODELS:
        model_name = _valid_registry_default(model_name, BRIEFING_MODELS)
    return model_name, BRIEFING_MODELS[model_name]


def get_briefing_provider(model_name: str) -> tuple[LLMProvider, str]:
    """Get a provider instance and model ID for the given briefing model name."""
    _, model = get_briefing_model_config(model_name)
    return model["provider_class"](model), model["model_id"]


_TASK_MODEL_DEFAULTS = {
    "describe": ANTHROPIC_MODEL,
    "reorganize": ANTHROPIC_MODEL,
    "archive_assistant": ANTHROPIC_ARCHIVE_MODEL,
    "archive_categorize": ANTHROPIC_MODEL,
    "filter_describe": ANTHROPIC_MODEL,
    "global_shared": None,
}


def _make_task_model(feature, registry_key, provider, model_id, vendor, model_config):
    local = vendor == "openai_compatible"
    max_concurrency = model_config.get("task_max_concurrency")
    max_tool_turns = model_config.get("task_max_tool_turns")
    if local:
        if max_concurrency is None:
            max_concurrency = 1
        if max_tool_turns is None:
            max_tool_turns = 8
    return TaskModel(
        feature=feature,
        registry_key=registry_key,
        provider=provider,
        model_id=model_id,
        vendor=vendor,
        capabilities=provider.task_capabilities,
        max_concurrency=max_concurrency,
        max_tool_turns=max_tool_turns,
    )


def get_task_model(feature: str, *, requested_model_id: Optional[str] = None) -> TaskModel:
    """Resolve a feature's registry override, or its exact legacy model when unset."""
    if feature not in _TASK_MODEL_DEFAULTS:
        raise ImproperlyConfigured(f"Unknown AI feature: {feature}")
    overrides = getattr(settings, "AI_FEATURE_MODELS", {}) or {}
    if not isinstance(overrides, dict):
        raise ImproperlyConfigured("AI_FEATURE_MODELS must be a dict")
    unknown_features = set(overrides) - set(_TASK_MODEL_DEFAULTS)
    if unknown_features:
        raise ImproperlyConfigured(f"Unknown AI feature(s) in AI_FEATURE_MODELS: {sorted(unknown_features)}")
    registry_key = overrides.get(feature)
    if registry_key is not None:
        if not isinstance(registry_key, str) or not registry_key:
            raise ImproperlyConfigured(f"AI_FEATURE_MODELS[{feature!r}] must be a registry key")
        if registry_key in MODELS:
            model = MODELS[registry_key]
        elif registry_key in BRIEFING_MODELS:
            model = BRIEFING_MODELS[registry_key]
        else:
            raise ImproperlyConfigured(f"Unknown model registry key for {feature}: {registry_key}")
        provider = model["provider_class"](model)
        return _make_task_model(
            feature,
            registry_key,
            provider,
            model["model_id"],
            model["vendor"],
            model,
        )

    if feature == "global_shared":
        provider, model_id = get_briefing_provider("anthropic")
        return _make_task_model(
            feature,
            None,
            provider,
            model_id,
            provider.model_config.get("vendor", "anthropic"),
            provider.model_config,
        )

    model_id = _TASK_MODEL_DEFAULTS[feature]
    if feature == "archive_assistant" and requested_model_id:
        model_id = requested_model_id
    return _make_task_model(feature, None, AnthropicProvider(), model_id, "anthropic", {})
