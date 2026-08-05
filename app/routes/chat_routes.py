"""
Plain text chat endpoint — lets you exercise the LangGraph agent (memory + tool
calling) over simple HTTP without any audio infrastructure. Handy for quick testing
and for demoing the agent logic in isolation.
"""
import logging

from fastapi import APIRouter, HTTPException

from app.agent.graph import run_turn
from app.models.schemas import ChatRequest, ChatResponse

logger = logging.getLogger("voice_agent.chat_routes")
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    result = run_turn(session_id=payload.session_id, user_text=payload.message)
    return ChatResponse(
        session_id=payload.session_id,
        reply=result["reply"],
        tool_calls=result["tool_calls"],
    )
