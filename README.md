# Voice AI Customer Agent

An AI-powered voice assistant for customer support that handles real phone calls via Twilio as well as browser voice and text chat, combining speech-to-text, text-to-speech, conversational memory, and tool calling.

![Screenshot 1](images/va1.png)
![Screenshot 2](images/va2.png)
![Screenshot 3](images/va3.png)

## About & How It Works

The agent handles customer support tasks such as order lookups, FAQ/policy queries, callback scheduling, and human escalation.

```
Caller / Browser ──> FastAPI ──> Whisper (STT) ──> LangGraph Agent (LLM + Tools + Memory) ──> OpenAI TTS ──> Audio Reply
```

- **Agent orchestration**: LangGraph manages a stateful loop (`agent -> tool -> agent`) with per-session memory (`MemorySaver`) and OpenAI tool calling.
- **Voice & Telephony**: Streams bidirectional audio over Twilio Media Streams WebSockets (`/telephony/media-stream`), alongside a browser mic endpoint (`/voice/chat`) and text API (`/chat`).

## Tech Stack

- **Backend**: FastAPI, Uvicorn, Pydantic
- **AI / Agent**: LangGraph, LangChain, OpenAI (`gpt-4o-mini`)
- **Voice**: OpenAI Whisper (STT), OpenAI TTS
- **Telephony**: Twilio Voice & Media Streams (WebSockets)
- **Deployment**: Docker

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add `OPENAI_API_KEY` to `.env` (all that's needed for text and browser voice testing). For live phone calls, also configure `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `PUBLIC_BASE_URL` (e.g. via `ngrok http 8000`), and set your Twilio number's voice webhook to `https://<PUBLIC_BASE_URL>/telephony/incoming-call`.

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

- **Browser voice client**: `http://localhost:8000/static/index.html`
- **Text API**: `POST http://localhost:8000/chat`
- **CLI demo**: `python scripts/demo_cli.py`
