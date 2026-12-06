"""S3 cache of generated Listen audio (apps/listen/storage.py).

Segments live in the private bucket settings.S3_LISTEN_BUCKET_NAME under listen/, which expires objects after
30 days. Nothing here holds credentials outside Django: the node stream server uploads through a presigned PUT
and players download through presigned GETs. Bucket names contain dots, so URLs must be path-style for TLS.

With LISTEN_STORAGE = "local" (self-hosted, no S3) the node stream server instead writes each segment to
LISTEN_LOCAL_DIR and serves it at /listen/audio/<cache_key>.mp3, protected by an HMAC-signed, expiring URL
signed with LISTEN_URL_SIGNING_KEY (a dedicated key, verified by node with the same value). Local audio is
kept by default; an opt-in LISTEN_LOCAL_TTL_SECONDS is the only cleanup.

Storage only decides where audio lives. The TTS provider decides the wire format and cache-key semantics
(apps/listen/provider.py output_format / is_local).
"""

import hashlib
import hmac
import json
import time

import boto3
import redis
from botocore.config import Config
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from apps.listen import provider

BYTES_PER_SECOND = 64000 / 8
URL_EXPIRATION_SECONDS = 6 * 60 * 60
CACHED_MARKER_SECONDS = 29 * 24 * 60 * 60

_client = None


def is_local():
    """Whether generated audio is cached on the node server's filesystem instead of S3."""
    return getattr(settings, "LISTEN_STORAGE", "s3") == "local"


def storage_mode():
    return "local" if is_local() else "s3"


def local_dir():
    return getattr(settings, "LISTEN_LOCAL_DIR", "listen_audio")


def ttl_seconds():
    value = getattr(settings, "LISTEN_LOCAL_TTL_SECONDS", None)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def s3_client():
    global _client
    if _client is None:
        _client = boto3.client(
            "s3",
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET,
            region_name="us-east-1",
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
    return _client


def _redis():
    return redis.Redis(connection_pool=settings.REDIS_PUBSUB_POOL)


def cache_key(model, voice_id, voice_settings, language_code, text, previous_text="", next_text=""):
    """Identical requests produce interchangeable audio, so they share one cache entry.

    ElevenLabs' stability/similarity/style knobs change its output, so they stay in the key. The local
    OpenAI-compatible backends have no such knobs, so local keys drop voice_settings and share more cache
    entries (DESIGN-REVIEW T4). The provider decides this, independent of where audio is stored.
    """
    fields = [model, voice_id, language_code, provider.output_format(), text, previous_text, next_text]
    if not provider.is_local():
        fields.insert(2, voice_settings)
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def object_key(key):
    """One S3 object per cache key. The key alone decides identity, so the same text in two feeds (a publisher's
    main and category feeds) shares one cached object, matching the shared listen:cached marker."""
    return f"listen/segments/{key}.mp3"


def cached_segment(key):
    """{"duration", "bytes"} for a segment node already uploaded, else None."""
    marker = _redis().get(f"listen:cached:{key}")
    if not marker:
        return None
    try:
        return json.loads(marker)
    except ValueError:
        return None


def presigned_get(s3_key):
    return s3_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": settings.S3_LISTEN_BUCKET_NAME, "Key": s3_key},
        ExpiresIn=URL_EXPIRATION_SECONDS,
    )


def presigned_put(s3_key):
    return s3_client().generate_presigned_url(
        "put_object",
        Params={"Bucket": settings.S3_LISTEN_BUCKET_NAME, "Key": s3_key, "ContentType": "audio/mpeg"},
        ExpiresIn=URL_EXPIRATION_SECONDS,
    )


def _signature(key, expires):
    """HMAC-SHA256 over the cache key and expiry, so a local URL can't be forged or extended. Signed with
    LISTEN_URL_SIGNING_KEY (a dedicated key, not SECRET_KEY); node verifies with the same value from node/.env.
    """
    secret = signing_key()
    return hmac.new(secret.encode("utf-8"), f"{key}:{expires}".encode("utf-8"), hashlib.sha256).hexdigest()


def signing_key():
    """The key that signs local audio URLs. Local storage is unsafe without it, so it fails loudly."""
    key = getattr(settings, "LISTEN_URL_SIGNING_KEY", None)
    if not key:
        raise ImproperlyConfigured(
            "LISTEN_STORAGE is 'local' but LISTEN_URL_SIGNING_KEY is not set. Generate one with "
            'python -c "import secrets; print(secrets.token_hex(32))" and set it in both Django '
            "settings and node/.env."
        )
    return key


def segment_url(key, s3_key):
    """Where a player fetches one cached segment: a signed, expiring node-served URL, or a presigned S3 GET."""
    if is_local():
        expires = int(time.time()) + URL_EXPIRATION_SECONDS
        return f"/listen/audio/{key}.mp3?expires={expires}&sig={_signature(key, expires)}"
    return presigned_get(s3_key)


def put_url(key, s3_key):
    """Where the node stream server uploads one freshly generated segment. Local storage needs no URL:
    node writes to LISTEN_LOCAL_DIR directly."""
    if is_local():
        return None
    return presigned_put(s3_key)


def duration_from_bytes(size):
    return round(size / BYTES_PER_SECOND, 2)
