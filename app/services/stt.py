"""
Speech-to-text provider. Kept behind a small interface so you can swap in a different
STT engine (e.g. a local faster-whisper model, Deepgram, Azure Speech) without touching
callers.
"""
import io
import logging
from abc import ABC, abstractmethod

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger("voice_agent.stt")


class STTProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        """Return the transcribed text for the given audio bytes."""


class OpenAIWhisperSTT(STTProvider):
    def __init__(self):
        settings = get_settings()
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.stt_model

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        if not audio_bytes:
            return ""
        buf = io.BytesIO(audio_bytes)
        buf.name = filename  # OpenAI SDK reads the extension from this
        try:
            result = self._client.audio.transcriptions.create(
                model=self._model,
                file=buf,
            )
            return result.text.strip()
        except Exception:
            logger.exception("STT transcription failed")
            return ""


_provider: STTProvider | None = None


def get_stt_provider() -> STTProvider:
    global _provider
    if _provider is None:
        _provider = OpenAIWhisperSTT()
    return _provider
