"""
Audio helpers for Twilio Media Streams.

Twilio sends/expects raw 8kHz mono mu-law (G.711) audio, base64-encoded, in ~20ms
frames over a WebSocket. Our STT/TTS providers work with standard audio files (WAV/MP3
at higher sample rates), so we convert:

    Twilio -> mu-law 8kHz  --(ulaw2lin)-->  PCM16 8kHz  --(wrap in WAV)-->  Whisper
    TTS mp3  --(decode)-->  PCM  --(lin2ulaw + resample)-->  mu-law 8kHz  -> Twilio

We use a simple energy-threshold VAD (voice activity detector) to decide when the
caller has stopped talking and it's time to run STT + the agent. This is intentionally
simple — for production, swap in `webrtcvad` or Silero VAD for much more robust
endpointing.
"""
import audioop
import io
import struct
import wave

# Twilio media streams are 8kHz, 8-bit mu-law, mono.
TWILIO_SAMPLE_RATE = 8000
SAMPLE_WIDTH = 2  # after converting mu-law -> 16-bit PCM

# VAD tuning
SILENCE_RMS_THRESHOLD = 500       # below this RMS (16-bit PCM) counts as silence
SILENCE_MS_TO_END_TURN = 900      # ms of continuous silence that ends a caller turn
MIN_TURN_MS = 300                 # ignore turns shorter than this (noise/breath)
FRAME_MS = 20                     # Twilio sends 20ms frames


def ulaw_b64_to_pcm16(payload_b64_bytes: bytes) -> bytes:
    """Decode a base64 mu-law payload (as received from Twilio) into 16-bit PCM."""
    import base64

    ulaw_bytes = base64.b64decode(payload_b64_bytes)
    return audioop.ulaw2lin(ulaw_bytes, 2)


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = TWILIO_SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit PCM samples in a minimal WAV container for Whisper."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def mp3_reply_to_twilio_ulaw_frames(pcm16_mono_8k: bytes, frame_bytes: int = 160):
    """Split 16-bit PCM (mono, 8kHz) into mu-law-encoded, base64'd frames sized for
    Twilio's Media Streams `media` messages (20ms @ 8kHz = 160 samples)."""
    import base64

    ulaw = audioop.lin2ulaw(pcm16_mono_8k, 2)
    for i in range(0, len(ulaw), frame_bytes):
        chunk = ulaw[i : i + frame_bytes]
        if chunk:
            yield base64.b64encode(chunk).decode("ascii")


def rms(pcm16_bytes: bytes) -> int:
    if not pcm16_bytes:
        return 0
    return audioop.rms(pcm16_bytes, 2)


class TurnBuffer:
    """Accumulates incoming PCM16 frames and flags when the caller has finished a
    turn (silence detected after speech), using simple energy-threshold VAD."""

    def __init__(self):
        self._frames: list[bytes] = []
        self._silence_ms = 0
        self._speech_ms = 0

    def add_frame(self, pcm16_frame: bytes) -> bool:
        """Add one ~20ms PCM16 frame. Returns True if a complete turn is ready."""
        level = rms(pcm16_frame)
        self._frames.append(pcm16_frame)

        if level >= SILENCE_RMS_THRESHOLD:
            self._speech_ms += FRAME_MS
            self._silence_ms = 0
        else:
            self._silence_ms += FRAME_MS

        turn_ready = (
            self._speech_ms >= MIN_TURN_MS
            and self._silence_ms >= SILENCE_MS_TO_END_TURN
        )
        return turn_ready

    def pop_audio(self) -> bytes:
        """Return the buffered PCM audio for the completed turn and reset state."""
        audio = b"".join(self._frames)
        self._frames = []
        self._silence_ms = 0
        self._speech_ms = 0
        return audio

    def has_speech(self) -> bool:
        return self._speech_ms >= MIN_TURN_MS
