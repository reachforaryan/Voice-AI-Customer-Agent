"""
Quick terminal chat loop against the agent — no audio infra needed. Good for fast
iteration on prompts/tools.

Usage:
    python scripts/demo_cli.py
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.graph import run_turn  # noqa: E402


def main():
    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    print("Voice AI Customer Agent — text demo (Ctrl+C to quit)")
    print(f"session_id = {session_id}")
    print("Try: 'Where is my order 1001?' or 'What's your return policy?'\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not user_input:
            continue

        result = run_turn(session_id=session_id, user_text=user_input)
        print(f"Ava: {result['reply']}")
        if result["tool_calls"]:
            print(f"      (tools used: {', '.join(result['tool_calls'])})")
        print()


if __name__ == "__main__":
    main()
