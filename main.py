import sys
import uuid
from langchain_core.messages import HumanMessage
from agent import app


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------
SEPARATOR = "─" * 60

def _print_step(step: dict) -> None:
    """Print a single graph step in a readable format."""
    for node_name, output in step.items():
        if node_name == "__end__":
            continue
            
        print(f"\n{'═' * 60}")
        print(f"  NODE: {node_name.upper()}")
        print(f"{'═' * 60}")

        messages = output.get("messages", [])
        for msg in messages:
            role = type(msg).__name__.replace("Message", "")
            label = getattr(msg, "name", None) or role
            print(f"\n[{label}]")
            print(SEPARATOR)
            print(msg.content)


# ---------------------------------------------------------------------------
# Runner logic
# ---------------------------------------------------------------------------

def run_interaction(user_input: str, thread_id: str):
    """Run a single interaction through the graph with a thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    
    # We pass the input as a dict to update the state
    inputs = {"messages": [HumanMessage(content=user_input)]}
    
    final_answer = ""
    for step in app.stream(inputs, config, stream_mode="updates"):
        _print_step(step)
        
        # In this multi-node graph, the last AIMessage from a specialist 
        # is often the answer.
        for node_output in step.values():
            if isinstance(node_output, dict) and "messages" in node_output:
                for msg in node_output["messages"]:
                    if type(msg).__name__ == "AIMessage":
                        final_answer = msg.content
    
    return final_answer


def interactive_loop():
    """Run an interactive REPL-style chat."""
    # Use a fixed thread_id so history persists even if you restart the script
    session_id = "persistent-session-1"

    print("\n" + "═" * 60)
    print("  LangGraph Orchestrator — (type 'quit' to exit)")
    print(f"  Persistence: checkpoints.sqlite (Session: {session_id})")
    print("═" * 60)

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

        run_interaction(user_input, session_id)


if __name__ == "__main__":
    interactive_loop()
