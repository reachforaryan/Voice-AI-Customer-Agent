"""
Basic sanity tests. Tests marked with `requires_openai_key` need OPENAI_API_KEY set
and will make real API calls; the rest test pure logic (tools, VAD buffer, memory
store) with no external dependencies.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app.services.memory_store import lookup_order, search_faq  # noqa: E402
from app.telephony.audio_utils import TurnBuffer, rms  # noqa: E402


def test_lookup_order_known():
    order = lookup_order("1001")
    assert order is not None
    assert order["status"] == "Shipped"


def test_lookup_order_unknown():
    assert lookup_order("nope") is None


def test_search_faq_returns_match():
    hits = search_faq("what is your return policy")
    assert any("return" in topic for topic, _ in hits)


def test_search_faq_no_match():
    hits = search_faq("xyzzy nonsense query")
    assert hits == []


def test_rms_silence_vs_speech():
    silence = b"\x00\x00" * 160
    loud = (b"\xff\x7f") * 160  # near max amplitude 16-bit samples
    assert rms(silence) < rms(loud)


def test_turn_buffer_detects_turn_after_silence():
    buf = TurnBuffer()
    loud_frame = (b"\xff\x7f") * 160
    silent_frame = b"\x00\x00" * 160

    # ~400ms of speech
    turn_ready = False
    for _ in range(20):
        turn_ready = buf.add_frame(loud_frame)
    assert not turn_ready  # still talking, no turn yet

    # ~1s of silence should trigger a turn
    for _ in range(50):
        turn_ready = buf.add_frame(silent_frame)
        if turn_ready:
            break
    assert turn_ready


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY")
def test_agent_answers_order_question():
    from app.agent.graph import run_turn

    result = run_turn(session_id="test-session", user_text="Where is my order 1001?")
    assert "get_order_status" in result["tool_calls"]
    assert result["reply"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
