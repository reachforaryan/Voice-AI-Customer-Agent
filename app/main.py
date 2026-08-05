"""
FastAPI application entrypoint.

Run with:
    uvicorn app.main:app --reload --port 8000
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models.schemas import HealthResponse
from app.routes import chat_routes, voice_routes
from app.telephony import twilio_routes

settings = get_settings()
logging.basicConfig(level=settings.log_level)

app = FastAPI(
    title="Voice AI Customer Agent",
    description=(
        "AI-powered voice assistant for customer support: STT, TTS, conversational "
        "memory, tool calling, and Twilio telephony, orchestrated with LangGraph."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Transcript", "X-Reply", "X-Tool-Calls"],
)

app.include_router(chat_routes.router)
app.include_router(voice_routes.router)
app.include_router(twilio_routes.router)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_model=HealthResponse)
def root() -> HealthResponse:
    return HealthResponse(
        status="ok",
        agent_model=settings.agent_model,
        stt_model=settings.stt_model,
        tts_model=settings.tts_model,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return root()
