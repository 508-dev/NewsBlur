"""Embedding requests shared by search and Describe in apps/describe/pipeline.py."""

import math

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from openai import OpenAI

from utils.llm_costs import LLMCostTracker


def embed_text(text, *, role, feature, metadata=None, user_id=None, request_id=None, timeout=None):
    backend = getattr(settings, "EMBEDDINGS_BACKEND", "openai")
    model = getattr(settings, "EMBEDDINGS_MODEL", "text-embedding-3-small")
    dims = getattr(settings, "EMBEDDINGS_DIMS", 1536)
    if role not in ("query", "document"):
        raise ImproperlyConfigured("Unknown embedding role")
    options = {}
    if timeout is not None:
        options.update(timeout=timeout, max_retries=1)
    if backend == "openai":
        options["api_key"] = settings.OPENAI_API_KEY
        prefix = ""
    elif backend == "openai_compatible":
        base_url = getattr(settings, "EMBEDDINGS_BASE_URL", None)
        if not base_url:
            raise ImproperlyConfigured("EMBEDDINGS_BASE_URL is required for the configured embedding backend")
        options.update(base_url=base_url, api_key=getattr(settings, "EMBEDDINGS_API_KEY", None) or "local")
        prefix = getattr(
            settings, "EMBEDDINGS_QUERY_PREFIX" if role == "query" else "EMBEDDINGS_DOCUMENT_PREFIX", ""
        )
        # apps/search/embeddings.py: bound UTF-8 bytes conservatively, including the prefix.
        limit = settings.EMBEDDINGS_MAX_INPUT_TOKENS - len(prefix.encode("utf-8")) - 16
        if limit <= 0:
            raise ImproperlyConfigured("Embedding prefix exceeds the configured context limit")
        text = text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    else:
        raise ImproperlyConfigured("Unknown embedding backend")
    response = OpenAI(**options).embeddings.create(model=model, input=prefix + text)
    vector = response.data[0].embedding
    if len(vector) != dims or any(not math.isfinite(value) for value in vector) or not any(vector):
        raise ImproperlyConfigured("Embedding response has invalid dimensions or values")
    usage = getattr(response, "usage", None)
    LLMCostTracker.record_embedding(
        model=model,
        input_tokens=getattr(usage, "total_tokens", 0) or 0,
        feature=feature,
        metadata=metadata or {},
        user_id=user_id,
        request_id=request_id,
        provider=backend,
    )
    return vector
