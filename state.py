"""
state.py
--------
Defines the shared state schema that flows through every node in the graph.

LangGraph's `add_messages` reducer means that when multiple nodes append to
`messages`, the lists are merged (not overwritten), which is exactly what we
want for a conversational agent.
"""

from typing import Annotated
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


def merge_reports(left: dict, right: dict) -> dict:
    """Combines reports from parallel workers. If right is empty list/dict, clear."""
    if right is None:
        return left
    if not right: # Handles {} to clear reports
        return {}
    
    new_reports = left.copy() if left else {}
    new_reports.update(right)
    return new_reports

class AgentState(TypedDict):
    """
    The single source of truth passed between every node in the StateGraph.

    Fields
    ------
    messages:
        The full conversation history as a list of LangChain BaseMessages.
        `add_messages` is a LangGraph reducer that appends new messages
        instead of replacing the existing list — critical for multi-turn chats.
    """

    messages: Annotated[list, add_messages]
    next: str
    active_specialist: str
    specialists_needed: list
    shared_reports: Annotated[dict, merge_reports]
