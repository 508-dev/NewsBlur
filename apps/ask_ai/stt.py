"""OpenAI-compatible speech-to-text config for voice questions (apps/ask_ai/stt.py).

Unset settings reproduce upstream behaviour exactly: transcription uses OPENAI_API_KEY with model
"whisper-1". Setting TRANSCRIPTION_BASE_URL points transcription at an OpenAI-compatible local server
(e.g. speaches' /v1/audio/transcriptions) instead.
"""

import openai
from django.conf import settings

UNAUTHENTICATED_API_KEY = "unused"  # servers without auth ignore it, and the SDK requires a non-empty key


def is_configured():
    if getattr(settings, "TRANSCRIPTION_BASE_URL", None):
        return True
    from apps.ask_ai.providers import OpenAIProvider

    return OpenAIProvider().is_configured()


def client():
    if getattr(settings, "TRANSCRIPTION_BASE_URL", None):
        return openai.OpenAI(
            base_url=settings.TRANSCRIPTION_BASE_URL,
            api_key=getattr(settings, "TRANSCRIPTION_API_KEY", None) or UNAUTHENTICATED_API_KEY,
        )
    return openai.OpenAI(api_key=settings.OPENAI_API_KEY)


def model():
    return getattr(settings, "TRANSCRIPTION_MODEL", "whisper-1")


def language():
    """The language hint sent to the STT endpoint: "en" by default (OpenAI today), "" to auto-detect."""
    return getattr(settings, "TRANSCRIPTION_LANGUAGE", "en")


def provider():
    return "openai_compatible" if getattr(settings, "TRANSCRIPTION_BASE_URL", None) else "openai"
