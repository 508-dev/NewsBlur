"""The Listen TTS backend: ElevenLabs by default, or an OpenAI-compatible /v1/audio/speech server
(apps/listen/provider.py).

Unset settings reproduce upstream behaviour exactly: ElevenLabs speech, audio cached in S3. When
LISTEN_TTS_PROVIDER is "openai_compatible" the voice catalog, manifests and stream jobs switch to a
local server and a fixed local voice list, and the node stream server (node/listen.coffee) posts
/v1/audio/speech instead of ElevenLabs' text-to-speech endpoint.

The provider decides the wire format and cache-key semantics; where audio is stored (S3 or a local
directory) is storage's concern and is independent of the provider.
"""

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from apps.listen import elevenlabs

ELEVENLABS = "elevenlabs"
OPENAI_COMPATIBLE = "openai_compatible"

ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_64"
LOCAL_OUTPUT_FORMAT = "mp3"


def tts_provider():
    """The configured TTS backend. Unset means ElevenLabs; an unexpected value is a configuration
    error, never a silent fall back to ElevenLabs (X4: no implicit data transfer)."""
    value = getattr(settings, "LISTEN_TTS_PROVIDER", None)
    if value in (None, "", ELEVENLABS):
        return ELEVENLABS
    if value == OPENAI_COMPATIBLE:
        return OPENAI_COMPATIBLE
    raise ImproperlyConfigured(
        f"LISTEN_TTS_PROVIDER must be 'elevenlabs' or 'openai_compatible', not {value!r}"
    )


def is_local():
    return tts_provider() == OPENAI_COMPATIBLE


def output_format():
    """The synthesis format: ElevenLabs' id, or plain mp3 for the OpenAI-compatible backend."""
    return LOCAL_OUTPUT_FORMAT if is_local() else ELEVENLABS_OUTPUT_FORMAT


def is_configured():
    """Whether Listen can synthesize speech. The local backend needs both a base URL and a model id,
    so a half-configured instance reports itself unavailable rather than falling back silently.
    """
    if is_local():
        return bool(
            getattr(settings, "LISTEN_TTS_BASE_URL", None) and getattr(settings, "LISTEN_TTS_MODEL", None)
        )
    return elevenlabs.is_configured()


def llm_provider():
    """The provider name passed to utils/llm_costs.py so local usage records $0 (T3a's rule)."""
    return OPENAI_COMPATIBLE if is_local() else ELEVENLABS
