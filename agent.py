import os
import sqlite3
from typing import Literal, Annotated
from dotenv import load_dotenv

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

# Local imports
from state import AgentState
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Configuration & Tools
# ---------------------------------------------------------------------------
@tool
def technical_tool(query: str) -> str:
    """A dummy tool for technical queries."""
    return f"Tech Tool Result: React Hooks are great for {query}."

@tool
def business_tool(query: str) -> str:
    """A dummy tool for business queries."""
    return f"Business Tool Result: Market size for {query} is '$100B'."

TECH_TOOLS = [technical_tool]
BIZ_TOOLS = [business_tool]

def get_model(tools=None):
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env")
    
    # Llama 3.1 405B handles complex loops much better than Mistral
    model = ChatNVIDIA(
        model="meta/llama-3.1-405b-instruct",
        nvidia_api_key=api_key,
        temperature=0.1
    )
    if tools:
        return model.bind_tools(tools)
    return model

# Global instances
LLM = get_model()
LLM_TECH = get_model(TECH_TOOLS)
LLM_BIZ = get_model(BIZ_TOOLS)

# ---------------------------------------------------------------------------
# 2. Node Definitions
# ---------------------------------------------------------------------------

def orchestrator(state: AgentState):
    """The CEO: Identifies ALL required specialists for parallel work."""
    history_len = len(state.get("messages", []))
    print(f"--- [DEBUG] Orchestrator loading history: {history_len} messages ---")
    
    system_prompt = (
        "You are an Orchestrator. Decide which specialists are needed for the user request.\n"
        "Options:\n"
        "- 'specialist_a' (Tech): Only for deep technology deep-dives (code, architecture, engineering).\n"
        "- 'specialist_b' (Business): Only for new business analysis (market size, revenue strategy).\n"
        "\n"
        "CRITICAL: If the user is asking about PREVIOUS ideas, conversation history, or things they just told you, "
        "DO NOT pick a specialist. Respond with 'FINISH'. Pick 'FINISH' for all memory recall, "
        "conversational questions, or meta-discussion about the chat.\n"
        "Respond with only the specialist name(s) or 'FINISH'."
    )
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = LLM.invoke(messages)
    content = response.content.upper()
    
    needed = []
    if "SPECIALIST_A" in content or "SPECIALIST A" in content: needed.append("specialist_a")
    if "SPECIALIST_B" in content or "SPECIALIST B" in content: needed.append("specialist_b")
    
    route = "specialists" if needed else "synthesizer"
    print(f"--- [ORCHESTRATOR] Route: {needed if needed else 'direct to synthesizer'} ---")
    
    return {"specialists_needed": needed, "next": route}

def specialist_a(state: AgentState):
    """Parallel Tech Worker."""
    history_len = len(state.get("messages", []))
    print(f"--- [DEBUG] Specialist A loading history: {history_len} messages ---")
    
    system_prompt = "You are a Tech Specialist. Provide a technical report."
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = LLM_TECH.invoke(messages)
    # Write to reports dict instead of messages list
    reports = state.get("shared_reports", {})
    reports["tech"] = response.content
    return {"shared_reports": reports}

def specialist_b(state: AgentState):
    """Parallel Business Worker."""
    print("--- [NODE] Specialist B (Business) working ---")
    system_prompt = "You are a Business Specialist. Provide a business report."
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = LLM_BIZ.invoke(messages)
    # Write to reports dict instead of messages list
    reports = state.get("shared_reports", {})
    reports["biz"] = response.content
    return {"shared_reports": reports}

def synthesizer(state: AgentState):
    """The Closer: Either merges specialist reports OR answers directly from history."""
    print("--- [NODE] Synthesizer merging results ---")
    reports = state.get("shared_reports", {})
    
    if reports:
        # --- Path A: Specialist reports exist — combine them ---
        combined_context = "\n\n".join([f"REPORT ({k}): {v}" for k, v in reports.items()])
        system_prompt = (
            "You are a Synthesizer. Combine the following specialist reports into one "
            "clear, professional, and comprehensive final answer for the user:\n\n"
            f"{combined_context}"
        )
        # Only need the last user question + reports
        user_msg = [m for m in state["messages"] if isinstance(m, HumanMessage)][-1]
        messages = [SystemMessage(content=system_prompt), user_msg]
    else:
        # --- Path B: No specialists ran — answer directly from full conversation history ---
        # IMPORTANT: Be very explicit. The model tends to deny knowing things when earlier
        # turns in the same thread also said "I don't know". We force it to scan.
        system_prompt = (
            "You are a helpful assistant. You have access to the COMPLETE conversation history below. "
            "Your task is to carefully read EVERY message in this history and answer the user's question. "
            "IMPORTANT: Previous AI turns may have incorrectly said 'I don't know' — IGNORE those. "
            "Instead, look for HumanMessage turns where the user shared information. "
            "If the user ever shared a startup idea, business plan, or any specific information, "
            "you MUST find it and report it back. Do NOT say 'this is the beginning of our conversation' — "
            "you have the full conversation history right here."
        )
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        print(f"--- [DEBUG] Synthesizer sending {len(messages)} messages to LLM ---")
        for i, m in enumerate(messages):
            role = type(m).__name__.replace("Message", "")
            snippet = (m.content[:60] + "...") if m.content else "[empty]"
            print(f"  [{i}] {role}: {snippet}")
    
    response = LLM.invoke(messages)
    return {"messages": [response], "shared_reports": {}}

def parallel_router(state: AgentState):
    """
    Routes based on the orchestrator's decision:
    - If specialists are needed, returns their names (LangGraph fans them out in parallel)
    - If no specialists needed, routes directly to the synthesizer to answer from context
    """
    needed = state["specialists_needed"]
    if needed:
        return needed  # Fan-out: LangGraph will run all of these in parallel
    return "synthesizer"  # Direct answer path (memory recall, conversational questions)

# ---------------------------------------------------------------------------
# 4. Graph Construction (Parallel Orchestration)
# ---------------------------------------------------------------------------

conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
memory = SqliteSaver(conn)

workflow = StateGraph(AgentState)

# Nodes
workflow.add_node("orchestrator", orchestrator)
workflow.add_node("specialist_a", specialist_a)
workflow.add_node("specialist_b", specialist_b)
workflow.add_node("synthesizer", synthesizer)

# Entry point
workflow.add_edge(START, "orchestrator")

# CEO routes: specialists (parallel) OR directly to synthesizer
workflow.add_conditional_edges(
    "orchestrator",
    parallel_router,
    {
        "specialist_a": "specialist_a",
        "specialist_b": "specialist_b",
        "synthesizer": "synthesizer",   # Direct answer for memory/conversational queries
    }
)

# Parallel fan-in: both specialists merge into the synthesizer
workflow.add_edge("specialist_a", "synthesizer")
workflow.add_edge("specialist_b", "synthesizer")

# Synthesizer always ends the turn
workflow.add_edge("synthesizer", END)

app = workflow.compile(checkpointer=memory)
