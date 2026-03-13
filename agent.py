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
        "You are an Orchestrator. Decide which specialists are needed for the user request. "
        "Options: 'specialist_a' (Tech), 'specialist_b' (Business). "
        "You can pick one, both, or neither (FINISH). Respond with the specialist name(s)."
    )
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = LLM.invoke(messages)
    content = response.content.upper()
    
    needed = []
    if "SPECIALIST_A" in content or "SPECIALIST A" in content: needed.append("specialist_a")
    if "SPECIALIST_B" in content or "SPECIALIST B" in content: needed.append("specialist_b")
    
    print(f"--- [ORCHESTRATOR] Parallel Task List: {needed if needed else 'FINISH'} ---")
    
    return {"specialists_needed": needed, "next": "parallel_work" if needed else END}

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
    """The Closer: Merges the shared_reports into a final answer."""
    print("--- [NODE] Synthesizer merging results ---")
    reports = state.get("shared_reports", {})
    combined_context = "\n\n".join([f"REPORT ({k}): {v}" for k, v in reports.items()])
    
    system_prompt = (
        "Combine the following specialist reports into one unified final answer for the user:\n\n"
        f"{combined_context}"
    )
    # The synthesizer only needs to see the original question + the reports
    user_msg = [m for m in state["messages"] if isinstance(m, HumanMessage)][-1]
    messages = [SystemMessage(content=system_prompt), user_msg]
    response = LLM.invoke(messages)
    return {"messages": [response], "shared_reports": {}} # Clear reports for next turn

def parallel_router(state: AgentState):
    """Returns a list of nodes to run in parallel."""
    return state["specialists_needed"]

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

# Parallel Fan-out
workflow.add_edge(START, "orchestrator")

workflow.add_conditional_edges(
    "orchestrator",
    parallel_router,
    {
        "specialist_a": "specialist_a",
        "specialist_b": "specialist_b",
        END: END
    }
)

# Parallel Fan-in (Wait for all to finish, then Synthesize)
workflow.add_edge("specialist_a", "synthesizer")
workflow.add_edge("specialist_b", "synthesizer")
workflow.add_edge("synthesizer", END)

app = workflow.compile(checkpointer=memory)
