"""
Real-time telephony integration.

1. `POST /telephony/incoming-call` — Twilio hits this when a call comes in. We respond
   with TwiML that opens a bidirectional Media Stream WebSocket back to this server.
2. `WS /telephony/media-stream` — Twilio streams the caller's audio to us here in real
   time (base64 mu-law frames). We buffer frames, detect end-of-turn via a simple VAD,
   run STT -> LangGraph agent -> TTS, and stream the reply back over the same socket.
"""
import audioop
import asyncio
import base64
import json
import logging

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from app.agent.graph import run_turn
from app.config import get_settings
from app.services.stt import get_stt_provider
from app.services.tts import get_tts_provider
from app.telephony.audio_utils import (
    TurnBuffer,
    mp3_reply_to_twilio_ulaw_frames,
    pcm16_to_wav_bytes,
    ulaw_b64_to_pcm16,
)

logger = logging.getLogger("voice_agent.telephony")
router = APIRouter(prefix="/telephony", tags=["telephony"])

OPENAI_TTS_SAMPLE_RATE = 24000  # OpenAI TTS "pcm" format sample rate
TWILIO_SAMPLE_RATE = 8000


@router.post("/incoming-call")
async def incoming_call(request: Request) -> PlainTextResponse:
    """Twilio webhook: returns TwiML instructing Twilio to open a Media Stream to us."""
    settings = get_settings()
    host = settings.public_base_url.replace("https://", "").replace("http://", "").rstrip("/")
    ws_url = f"wss://{host}/telephony/media-stream"

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">Hi, thanks for calling. Connecting you now.</Say>
    <Connect>
        <Stream url="{ws_url}" />
    </Connect>
</Response>"""
    return PlainTextResponse(content=twiml, media_type="text/xml")


async def _synthesize_for_telephony(text: str) -> bytes:
    """TTS -> 8kHz mono PCM16, ready to be mu-law encoded for Twilio."""
    tts = get_tts_provider()
    pcm_24k = tts.synthesize(text, audio_format="pcm")  # raw PCM16 mono @ 24kHz
    if not pcm_24k:
        return b""
    pcm_8k, _ = audioop.ratecv(pcm_24k, 2, 1, OPENAI_TTS_SAMPLE_RATE, TWILIO_SAMPLE_RATE, None)
    return pcm_8k


async def _handle_turn(websocket: WebSocket, stream_sid: str, session_id: str, pcm_audio: bytes):
    """Run STT -> agent -> TTS for one caller turn and stream the reply back."""
    wav_bytes = pcm16_to_wav_bytes(pcm_audio, sample_rate=TWILIO_SAMPLE_RATE)
    transcript = get_stt_provider().transcribe(wav_bytes, filename="turn.wav")
    if not transcript:
        return

    logger.info("[%s] caller: %s", session_id, transcript)
    result = run_turn(session_id=session_id, user_text=transcript)
    reply_text = result["reply"]
    logger.info("[%s] agent: %s (tools=%s)", session_id, reply_text, result["tool_calls"])

    pcm_8k = await _synthesize_for_telephony(reply_text)
    if not pcm_8k:
        return

    for frame_b64 in mp3_reply_to_twilio_ulaw_frames(pcm_8k):
        await websocket.send_text(
            json.dumps({"event": "media", "streamSid": stream_sid, "media": {"payload": frame_b64}})
        )
        await asyncio.sleep(0.02)  # pace frames roughly in real time (20ms/frame)


@router.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    turn_buffer = TurnBuffer()
    stream_sid: str | None = None
    call_sid: str | None = None

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                stream_sid = msg["start"]["streamSid"]
                call_sid = msg["start"].get("callSid", stream_sid)
                logger.info("Media stream started: call=%s stream=%s", call_sid, stream_sid)

            elif event == "media":
                pcm_frame = ulaw_b64_to_pcm16(msg["media"]["payload"].encode())
                turn_ready = turn_buffer.add_frame(pcm_frame)
                if turn_ready:
                    pcm_audio = turn_buffer.pop_audio()
                    await _handle_turn(websocket, stream_sid, call_sid, pcm_audio)

            elif event == "stop":
                logger.info("Media stream stopped: call=%s", call_sid)
                break

    except WebSocketDisconnect:
        logger.info("Twilio media stream disconnected: call=%s", call_sid)
    except Exception:
        logger.exception("Error in media stream handler")
