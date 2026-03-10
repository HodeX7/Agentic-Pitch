"""
tools.py
--------
Defines the three tools available to the LangGraph agent:
  1. web_search   — Direct DuckDuckGo search (stable)
  2. calculator   — Safe math expression evaluator
  3. read_file    — Text file reader (for ingesting pitch decks)

Each tool is decorated with @tool so LangChain can auto-generate
the JSON schema that gets sent to the LLM's tool-calling API.
"""

import math
from pathlib import Path
from ddgs import DDGS
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# 1. Web Search (Direct DDGS - Robust to ddgs/LangChain version conflicts)
# ---------------------------------------------------------------------------
@tool
def web_search(query: str) -> str:
    """
    Search the internet for current information using DuckDuckGo.
    This tool is free and does not require an API key.

    Use this when you need facts, market data, competitor info,
    or anything that may have changed recently.

    Args:
        query: The search query string.
    """
    try:
        with DDGS() as ddgs:
            results = [r for r in ddgs.text(query, max_results=5)]
            if not results:
                return "No search results found."
            
            # Format the results into a readable string
            formatted_results = []
            for r in results:
                formatted_results.append(f"Title: {r['title']}\nLink: {r['href']}\nSnippet: {r['body']}\n")
            
            return "\n---\n".join(formatted_results)
    except Exception as e:
        return f"Search error: {e}"


# ---------------------------------------------------------------------------
# 2. Calculator
# ---------------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the numeric result.

    Supports standard arithmetic (+, -, *, /), exponentiation (**),
    and functions from Python's math module (sqrt, log, sin, cos, etc.).

    Args:
        expression: A valid Python math expression, e.g. "2 ** 10" or "math.sqrt(144)".

    Returns:
        The result as a string, or an error message if evaluation fails.

    Examples:
        calculator("2 + 2")           → "4"
        calculator("math.sqrt(144)")  → "12.0"
        calculator("1_000_000 * 0.3") → "300000.0"
    """
    # Build a safe namespace: only expose the math module + builtins we need
    safe_globals = {"__builtins__": {}, "math": math}
    safe_locals: dict = {}

    try:
        result = eval(expression, safe_globals, safe_locals)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Calculator error: {exc}"


# ---------------------------------------------------------------------------
# 3. Text File Reader
# ---------------------------------------------------------------------------
@tool
def read_file(file_path: str) -> str:
    """
    Read a plain-text file from disk and return its contents.

    Use this to ingest a pitch deck, memo, or any document saved as a .txt file.
    The file path can be absolute or relative to the current working directory.

    Args:
        file_path: Path to the text file (e.g. "pitch_deck.txt" or "/tmp/deck.txt").

    Returns:
        The full text contents of the file, or an error message if it cannot be read.
    """
    path = Path(file_path).expanduser()

    if not path.exists():
        return f"Error: File not found at '{path.resolve()}'"

    if not path.is_file():
        return f"Error: '{path.resolve()}' is not a file."

    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error reading file: {exc}"


# ---------------------------------------------------------------------------
# Convenience list — imported by the agent
# ---------------------------------------------------------------------------
ALL_TOOLS = [web_search, calculator, read_file]
