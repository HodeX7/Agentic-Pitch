"""
main.py
-------
Interactive CLI runner for the LangGraph agent.

Usage
-----
# Interactive chat loop:
    python main.py

# One-shot question:
    python main.py "What is the market size for vertical SaaS in 2024?"

# Feed in a pitch deck and ask a question:
    python main.py "Read pitch_deck.txt and tell me the biggest risk in this pitch."
"""

import sys
from langchain_core.messages import HumanMessage
from agent import app


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------
SEPARATOR = "─" * 60


def _print_step(step: dict) -> None:
    """Print a single graph step in a readable format."""
    for node_name, output in step.items():
        print(f"\n{'═' * 60}")
        print(f"  NODE: {node_name.upper()}")
        print(f"{'═' * 60}")

        messages = output.get("messages", [])
        for msg in messages:
            role = type(msg).__name__.replace("Message", "")
            # Tool result messages have a 'name' attribute
            label = getattr(msg, "name", None) or role
            print(f"\n[{label}]")
            print(SEPARATOR)

            # AIMessage may have tool_calls instead of plain content
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  → Calling tool : {tc['name']}")
                    print(f"    Arguments    : {tc['args']}")
            else:
                # Gemini often returns content as a list of dicts. 
                # We want to extract just the 'text' part if it's a list.
                content = msg.content
                if isinstance(content, list):
                    text_parts = [item.get("text", "") for item in content if isinstance(item, dict)]
                    print("".join(text_parts))
                else:
                    print(content)


# ---------------------------------------------------------------------------
# Single-turn runner (used for one-shot CLI arg)
# ---------------------------------------------------------------------------
def run_once(user_input: str) -> str:
    """Run the agent for a single user message and return the final answer."""
    print(f"\n[User] {user_input}\n")

    final_answer = ""
    for step in app.stream(
        {"messages": [HumanMessage(content=user_input)]},
        stream_mode="updates",
    ):
        _print_step(step)

        # Capture the last assistant message as the final answer
        for node_output in step.values():
            for msg in node_output.get("messages", []):
                if type(msg).__name__ == "AIMessage" and msg.content:
                    final_answer = msg.content

    # Pretty-print the final answer
    if isinstance(final_answer, list):
        final_answer = "".join([item.get("text", "") for item in final_answer if isinstance(item, dict)])

    print(f"\n{'═' * 60}")
    print("  FINAL ANSWER")
    print(f"{'═' * 60}")
    print(final_answer)
    return final_answer


# ---------------------------------------------------------------------------
# Multi-turn interactive loop
# ---------------------------------------------------------------------------
def interactive_loop() -> None:
    """Run an interactive REPL-style chat with the agent."""
    print("\n" + "═" * 60)
    print("  LangGraph Agent — Pitch Analyst (type 'quit' to exit)")
    print("═" * 60)

    conversation_history: list = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        # Append the new user message to history
        conversation_history.append(HumanMessage(content=user_input))

        final_answer = ""
        for step in app.stream(
            {"messages": conversation_history},
            stream_mode="updates",
        ):
            _print_step(step)
            for node_output in step.values():
                for msg in node_output.get("messages", []):
                    if type(msg).__name__ == "AIMessage" and msg.content:
                        final_answer = msg.content
                        # Keep history in sync — add the AI reply
                        conversation_history.append(msg)

        # Cleanup Gemini format for the final display
        if isinstance(final_answer, list):
            final_answer = "".join([item.get("text", "") for item in final_answer if isinstance(item, dict)])

        print(f"\nAgent: {final_answer}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # One-shot: treat all CLI args as the user message
        query = " ".join(sys.argv[1:])
        run_once(query)
    else:
        interactive_loop()
