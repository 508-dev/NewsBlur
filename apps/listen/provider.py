"""The Listen TTS backend: ElevenLabs by default, or an OpenAI-compatible /v1/audio/speech server
(apps/listen/provider.py).

Unset settings reproduce upstream behaviour exactly: ElevenLabs speech, audio cached in S3. When
LISTEN_TTS_PROVIDER is "openai_compatible" the voice catalog, manifests and stream jobs switch to a
local server and a fixed local voice list, and the node stream server (node/listen.coffee) posts
/v1/audio/speech instead of ElevenLabs' text-to-speech endpoint.
"""

from django.conf import settings

from apps.listen import elevenlabs

ELEVENLABS = "elevenlabs"
OPENAI_COMPATIBLE = "openai_compatible"


def tts_provider():
    """The configured TTS backend, defaulting to ElevenLabs for anything unexpected."""
    value = getattr(settings, "LISTEN_TTS_PROVIDER", ELEVENLABS) or ELEVENLABS
    return value if value in (ELEVENLABS, OPENAI_COMPATIBLE) else ELEVENLABS


def is_local():
    return tts_provider() == OPENAI_COMPATIBLE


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
