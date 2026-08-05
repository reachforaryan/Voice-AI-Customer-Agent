"""
Audio-in / audio-out endpoint used by the browser test client (static/index.html).
Accepts a recorded audio clip, transcribes it, runs it through the LangGraph agent,
synthesizes the reply, and streams the audio back. Transcript/reply/tool-calls are
returned as response headers so the client doesn't need a second round trip.
"""
import base64
import logging

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response

from app.agent.graph import run_turn
from app.services.stt import get_stt_provider
from app.services.tts import get_tts_provider

logger = logging.getLogger("voice_agent.voice_routes")
router = APIRouter(prefix="/voice", tags=["voice"])


@router.post("/chat")
async def voice_chat(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
) -> Response:
    audio_bytes = await audio.read()

    transcript = get_stt_provider().transcribe(audio_bytes, filename=audio.filename or "audio.webm")
    if not transcript:
        transcript = "(couldn't hear anything — please try again)"
        reply = "Sorry, I didn't catch that. Could you say that again?"
        tool_calls: list[str] = []
    else:
        result = run_turn(session_id=session_id, user_text=transcript)
        reply = result["reply"]
        tool_calls = result["tool_calls"]

    reply_audio = get_tts_provider().synthesize(reply, audio_format="mp3")

    headers = {
        "X-Transcript": base64.b64encode(transcript.encode()).decode(),
        "X-Reply": base64.b64encode(reply.encode()).decode(),
        "X-Tool-Calls": ",".join(tool_calls),
    }
    return Response(content=reply_audio, media_type="audio/mpeg", headers=headers)
