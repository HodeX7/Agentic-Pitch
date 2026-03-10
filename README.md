# 🤖 Agentic-Pitch

A powerful **LangGraph** single-agent skeleton designed to analyze startup pitches, perform market research, and execute complex financial calculations.

## 🚀 Features
- **Intelligent Reasoning:** Powered by **Mistral Large 3 (675B)** via NVIDIA NIM.
- **Multimodal State:** Tracks conversation history and tool outputs using LangGraph's persistent state management.
- **Tool Suite:**
  - 🔍 **Web Search:** Real-time information retrieval using DuckDuckGo (`ddgs`).
  - 🧮 **Calculator:** Safe Python-based mathematical expression evaluator.
  - 📄 **File Reader:** Ingests local `.txt` documents (e.g., pitch decks) for context-aware analysis.

## 🛠️ Tech Stack
- **LangGraph:** For stateful, cyclic AI workflows.
- **LangChain:** Core LLM orchestration.
- **NVIDIA NIM:** High-performance model hosting.
- **Python 3.12+**

## 🚦 Quick Start

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration
Create a `.env` file and add your credentials:
```text
NVIDIA_API_KEY=your_nvapi_key
```

### 3. Run the Agent
```bash
python main.py
```

## 📂 Project Structure
- `agent.py`: Graph definition and node logic.
- `tools.py`: Custom tool implementations.
- `state.py`: Shared state schema.
- `main.py`: Interactive CLI runner.
- `pitch_deck.txt`: Sample analysis data.
