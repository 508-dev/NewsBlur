"""Embedding requests shared by search and Describe in apps/describe/pipeline.py."""

import hashlib
import json
import math
import time

import elasticsearch
import urllib3
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from openai import OpenAI

from utils import log as logging
from utils.llm_costs import LLMCostTracker


class EmbeddingSpaceMismatch(ImproperlyConfigured):
    """An index cannot safely be used with the configured embedding space."""


def embedding_fingerprint():
    values = [
        getattr(settings, "EMBEDDINGS_BACKEND", "openai"),
        getattr(settings, "EMBEDDINGS_MODEL", "text-embedding-3-small"),
        getattr(settings, "EMBEDDINGS_DIMS", 1536),
        getattr(settings, "EMBEDDINGS_SPACE_ID", "openai-text-embedding-3-small-v1"),
        getattr(settings, "EMBEDDINGS_QUERY_PREFIX", ""),
        getattr(settings, "EMBEDDINGS_DOCUMENT_PREFIX", ""),
        getattr(settings, "EMBEDDINGS_MAX_INPUT_TOKENS", 8191),
    ]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def validate_index(client, index, dims):
    mappings = client.indices.get_mapping(index=index)
    if len(mappings) != 1:
        raise EmbeddingSpaceMismatch("Embedding index must resolve to exactly one index")
    mapping = next(iter(mappings.values()))["mappings"]
    actual_dims = mapping.get("properties", {}).get("content_vector", {}).get("dims")
    fingerprint = mapping.get("_meta", {}).get("embedding_fingerprint")
    legacy = (
        getattr(settings, "EMBEDDINGS_BACKEND", "openai") == "openai"
        and getattr(settings, "EMBEDDINGS_MODEL", "text-embedding-3-small") == "text-embedding-3-small"
        and getattr(settings, "EMBEDDINGS_DIMS", 1536) == 1536
        and getattr(settings, "EMBEDDINGS_SPACE_ID", "openai-text-embedding-3-small-v1")
        == "openai-text-embedding-3-small-v1"
        and not getattr(settings, "EMBEDDINGS_QUERY_PREFIX", "")
        and not getattr(settings, "EMBEDDINGS_DOCUMENT_PREFIX", "")
        and getattr(settings, "EMBEDDINGS_MAX_INPUT_TOKENS", 8191) == 8191
    )
    if actual_dims != dims or (
        fingerprint != embedding_fingerprint() and not (legacy and fingerprint is None)
    ):
        raise EmbeddingSpaceMismatch(
            f"Embedding index {index} has incompatible dimensions or fingerprint; rebuild embeddings offline"
        )


# How long a successful index validation is remembered before the mapping is re-read.
VALIDATE_TTL_SECONDS = 60.0

# Per-process cache of successful validations, keyed on (index name, embedding fingerprint).
# The fingerprint changes with any embedding setting, so a config change revalidates immediately.
_validated_indexes = {}


def clear_validated_indexes():
    """Drop every cached validation; used by tests and after a configuration change."""
    _validated_indexes.clear()


def validate_index_cached(client, index, dims):
    """Validate `index` against the configured embedding space, with a per-process cache.

    Success is cached for VALIDATE_TTL_SECONDS. A connection error means the index cannot be
    checked right now: log and return, so indexing and search degrade the way they did before
    validation existed. A dimensions or fingerprint mismatch evicts the cache and is re-raised,
    so a misconfigured or stale index stays loud instead of degrading silently.
    """
    key = (index, embedding_fingerprint())
    now = time.monotonic()
    expiry = _validated_indexes.get(key)
    if expiry is not None and now < expiry:
        return
    try:
        validate_index(client, index, dims)
    except EmbeddingSpaceMismatch:
        _validated_indexes.pop(key, None)
        raise
    except (
        elasticsearch.exceptions.ConnectionError,
        elasticsearch.exceptions.ConnectionTimeout,
        urllib3.exceptions.NewConnectionError,
        urllib3.exceptions.ConnectTimeoutError,
        urllib3.exceptions.MaxRetryError,
    ) as error:
        logging.debug(
            " ***> ~FRNo search server available for validating embedding index: %s" % type(error).__name__
        )
        return
    except elasticsearch.exceptions.NotFoundError as error:
        logging.debug(" ***> ~FREmbedding index %s not created yet: %s" % (index, type(error).__name__))
        return
    except elasticsearch.exceptions.TransportError as error:
        # A mapping or dimensions problem, not a connection problem: drop any stale positive
        # result so the next call re-reads the mapping, and keep it loud.
        _validated_indexes.pop(key, None)
        raise EmbeddingSpaceMismatch("Embedding index %s failed validation: %s" % (index, error))
    _validated_indexes[key] = now + VALIDATE_TTL_SECONDS


def truncate_text(text, limit):
    """Shorten `text` so its UTF-8 encoding fits within `limit` bytes on a character boundary.

    Truncation never splits a multibyte character: the longest prefix whose UTF-8 encoding fits
    the byte budget is returned. CJK and other non-ASCII text is conservatively over-truncated
    (UTF-8 encodes most such characters as 3-4 bytes), which is safer than sending an overlength
    request the backend would silently clip.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(text[:mid].encode("utf-8")) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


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
        limit = getattr(settings, "EMBEDDINGS_MAX_INPUT_TOKENS", 8191) - len(prefix.encode("utf-8")) - 16
        if limit <= 0:
            raise ImproperlyConfigured("Embedding prefix exceeds the configured context limit")
        text = truncate_text(text, limit)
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
