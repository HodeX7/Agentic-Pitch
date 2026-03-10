"""
test_tools.py
-------------
Lightweight smoke tests to verify each tool works in isolation
BEFORE connecting them to a live LLM (saves API credits during dev).

Run with:
    python test_tools.py
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from tools import calculator, read_file


def section(title: str) -> None:
    print(f"\n{'═' * 50}")
    print(f"  {title}")
    print(f"{'═' * 50}")


# ---------------------------------------------------------------------------
# 1. Calculator
# ---------------------------------------------------------------------------
section("TOOL: calculator")

cases = [
    ("2 + 2", "4"),
    ("math.sqrt(144)", "12.0"),
    ("1_000_000 * 0.18", "180000.0"),
    ("576_000 / 48_000", "12.0"),           # → 12 customers (sanity check)
    ("4_500_000 * 0.45", "2025000.0"),      # → engineering budget
]

all_passed = True
for expr, expected in cases:
    result = calculator.invoke({"expression": expr})
    status = "✅" if result == expected else "❌"
    if result != expected:
        all_passed = False
    print(f"  {status}  calculator({expr!r}) → {result!r}  (expected {expected!r})")

print(f"\n  {'All calculator tests passed!' if all_passed else 'Some tests FAILED.'}")


# ---------------------------------------------------------------------------
# 2. File Reader — success case
# ---------------------------------------------------------------------------
section("TOOL: read_file (success)")

content = read_file.invoke({"file_path": "pitch_deck.txt"})
if "CLEARPATH AI" in content:
    print("  ✅  read_file loaded pitch_deck.txt and found 'CLEARPATH AI'")
    print(f"  📄  File length: {len(content)} characters")
else:
    print("  ❌  read_file did NOT return expected content")
    print(f"  Raw output: {content[:200]}")


# ---------------------------------------------------------------------------
# 3. File Reader — error handling
# ---------------------------------------------------------------------------
section("TOOL: read_file (error handling)")

result = read_file.invoke({"file_path": "does_not_exist.txt"})
if result.startswith("Error: File not found"):
    print(f"  ✅  Graceful error returned: {result!r}")
else:
    print(f"  ❌  Unexpected output: {result!r}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "═" * 50)
print("  ℹ️   web_search requires a live TAVILY_API_KEY.")
print("  ℹ️   Full graph test: run  python main.py  after setting .env")
print("═" * 50 + "\n")
