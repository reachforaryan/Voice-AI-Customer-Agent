"""
Text-to-speech provider. Behind an interface so ElevenLabs/Azure/etc. can be swapped
in without touching callers — implement TTSProvider.synthesize() and point
get_tts_provider() at the new class.
"""
import logging
from abc import ABC, abstractmethod

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger("voice_agent.tts")


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, audio_format: str = "mp3") -> bytes:
        """Return synthesized audio bytes for the given text."""


class OpenAITTS(TTSProvider):
    def __init__(self):
        settings = get_settings()
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.tts_model
        self._voice = settings.tts_voice

    def synthesize(self, text: str, audio_format: str = "mp3") -> bytes:
        if not text.strip():
            return b""
        try:
            response = self._client.audio.speech.create(
                model=self._model,
                voice=self._voice,
                input=text,
                response_format=audio_format,
            )
            return response.read()
        except Exception:
            logger.exception("TTS synthesis failed")
            return b""


_provider: TTSProvider | None = None


def get_tts_provider() -> TTSProvider:
    global _provider
    if _provider is None:
        _provider = OpenAITTS()
    return _provider
