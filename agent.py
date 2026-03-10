"""
agent.py
--------
Single-agent LangGraph system with 3 tools:
1. web_search (DuckDuckGo via ddgs)
2. calculator (Math evaluator)
3. read_file (Text file reader)

Powered by: Mistral Large 3 (675B) via NVIDIA NIM.
"""

import os
from typing import Literal
from dotenv import load_dotenv

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

# Local imports
from state import AgentState
from tools import ALL_TOOLS

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Configuration & LLM Setup
# ---------------------------------------------------------------------------
def get_model():
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env")
    
    # Using Mistral Large 3 (675B) - One of the largest available models!
    return ChatNVIDIA(
        model="mistralai/mistral-large-3-675b-instruct-2512",
        nvidia_api_key=api_key,
        temperature=0.15,
        max_tokens=2048
    ).bind_tools(ALL_TOOLS)

LLM_WITH_TOOLS = get_model()

# ---------------------------------------------------------------------------
# 2. Node Definitions
# ---------------------------------------------------------------------------

def assistant_node(state: AgentState):
    """
    The Brain: Analyzes the conversation and decides whether to use a tool 
    or answer directly.
    """
    system_prompt = (
        "You are a helpful AI assistant with access to tools. "
        "Use 'web_search' for news/market data, 'calculator' for math, "
        "and 'read_file' to examine documents like pitch decks. "
        "If you use a tool, wait for the result before giving your final answer."
    )
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = LLM_WITH_TOOLS.invoke(messages)
    
    # We return the new message as a list because AgentState's 'messages' 
    # key uses the add_messages reducer.
    return {"messages": [response]}

# ---------------------------------------------------------------------------
# 3. Routing Logic
# ---------------------------------------------------------------------------

def router(state: AgentState) -> Literal["tools", "__end__"]:
    """
    Decision Point: If the last message contains tool_calls, go to the tools node.
    Otherwise, we are finished.
    """
    last_message = state["messages"][-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    return "__end__"

# ---------------------------------------------------------------------------
# 4. Graph Construction
# ---------------------------------------------------------------------------

# Initialize the graph with our shared state schema
workflow = StateGraph(AgentState)

# Add our two primary nodes
workflow.add_node("assistant", assistant_node)
workflow.add_node("tools", ToolNode(ALL_TOOLS))

# Define the flow
workflow.add_edge(START, "assistant")

# After the assistant speaks, ask the router where to go next
workflow.add_conditional_edges("assistant", router)

# After tools run, we MUST go back to the assistant so it can read the tool 
# output and give a final response.
workflow.add_edge("tools", "assistant")

# Compile the graph into a runnable application
app = workflow.compile()
