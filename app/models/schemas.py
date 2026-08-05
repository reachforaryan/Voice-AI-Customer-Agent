"""
Pydantic request/response models shared across routes.
"""
from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Stable id for a conversation (call id, user id, etc.)")
    message: str = Field(..., description="User's text message")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls: list[str] = Field(default_factory=list, description="Names of tools invoked this turn")


class VoiceChatResponse(BaseModel):
    """Metadata returned alongside the synthesized audio (audio itself is streamed as bytes)."""
    session_id: str
    transcript: str
    reply: str
    tool_calls: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    agent_model: str
    stt_model: str
    tts_model: str
