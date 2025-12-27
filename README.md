# Stateful RAG via Local LLM & Vector DB

A lightweight FastAPI backend that exposes a conversational LLM model with stateful memory. It runs entirely against your local LLM stack via **Ollama** and stores/retrieves memories using **ChromaDB** (cloud or local).

**Current Status:** *Experimental / Work in Progress (Memory statefulness is currently being worked on).*

## About the app
- Provides an HTTP API for chatting with a model that (tries to) remember previous interactions.
- Uses a vector database (ChromaDB) to store conversation snippets and retrieve relevant context.
- Wraps a local LLM (Ollama) so you can experiment without sending data to external APIs.

## Purpose & utility
- Build a **local-first personal assistant** that can recall prior conversations and notes.
- Prototype **memory-augmented model** without wiring up cloud infrastructure (ChromaDB can be run locally too).
- Serve as a **backend building block** for frontends that need stateful chat.

## Core Idea and Philosophy:
Most local RAG applications suffer from "amnesia" or context fragmentation they retrieve *similar* text but lack a true understanding of the conversation's flow or state. This project helps me to understand more about memory context issue in small local RAG Models and how I can work around it by using a **Hybrid Memory System** designed to mimic human recall to build a "close to" stateful, completly private, RAG system using bumb local model and vector db.

Current Fixes/Integrations/Approaches:
* **Narrative Continuity (Episodic Memory):** Instead of just retrieving disconnected snippets, the agent periodically summarizes past conversations. This preserves the "story" of your life without overflowing the context window.

* **Critical vs. Trivial (Relevance Scoring):** Not all memories are created equal. The system learns to distinguish between casual chatter (low priority) and critical facts like names, allergies, or preferences (high priority), ensuring vital info is always accessible.

* **Structured Thinking (Knowledge Graph):** Vector search is "fuzzy" and bad at specific questions like *"What are all my deadlines?"*. We solve this by mapping entities and relationships (e.g., `Task` → `Deadline`) into a graph for precise retrieval.

* **Active State:** A chatbot remembers what you *said*; an assistant knows what you need to *do*. We maintain a separate "State Database" for active objects like Todo lists and Project statuses, keeping them distinct from historical chat logs.

## Tech stack
- **Language:** Python
- **Web framework:** FastAPI + Uvicorn
- **LLM runtime:** Ollama (default `llama3.2`)
- **Embeddings:** Ollama `nomic-embed-text`
- **Vector DB / memory:** ChromaDB (cloud or local persistent client)
- **Config & env:** `python-dotenv`, `.env` file for model/server/db settings

# SETUP GUIDE

## test running the app
### **1) run app:**
```bash
python main.py
```

### **2) health check:**

Visit http://localhost:8000/  you should see

```json
{"status": "active", "system": "Local Memory LLM_Model"}
```

### **3) test chat:**

Go to http://localhost:8000/docs → POST /chat → Try it out → Send

```json
{"message": "Hello, my name is Bond, James Bond."}
```

### **4) test via terminal:**

```bash
curl -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d '{"message": "Hello agent, are you working?"}'
```

## good to know ollama commands (mac os focused)

### **1) run ollama:**

```bash
# auto-start service
brew services start ollama

# run manually (foreground)
ollama serve
```

### **2) check if ollama is running:**

```bash
# Check service status
brew services list | grep ollama

# Check running processes
ps aux | grep ollama

# Check if port is listening
lsof -i :11434
```

### **3) check what port ollama is running on:**

```bash
# Default port check
lsof -i :11434

# Check all ports ollama might use
netstat -an | grep 11434

# Alternative port check
lsof -i | grep ollama
```

### **4) kill/stop ollama service:**

```bash
# Stop service (recommended)
brew services stop ollama

# Kill specific process
kill <PID>

# Kill all ollama processes
pkill ollama

# Force kill if needed
pkill -9 ollama
```

**Default port:** 11434

<!-- ## TODOs

### 1. Episodic Memory (Summarization)

Instead of deleting old messages, summarize them to keep a "running narrative" of the user's life.

* [ ] **Create Summarizer Function:** Write a function in `llm.py` that takes a list of 10 messages and returns a single paragraph summary.
* [ ] **Trigger on Buffer Full:** In `agent.py`, detect when `chat_history` exceeds 10 items.
* [ ] **Save Summary:** Before clearing the history, send the summary to `memory.add()` (Vector DB) with metadata `{"type": "episodic_summary"}`.

### 2. Relevance Scoring

Ask the model to assign an Importance Score (1-10) to each fact. Stop treating "I like blue" the same as "I have a peanut allergy."

* [ ] **Update Extraction Prompt:** Modify `extract_facts` in `llm.py` to output JSON like `{"fact": "...", "score": 9}`.
* [ ] **Update Storage:** Save this score in the ChromaDB metadata: `metadata={"score": 9}`.
* [ ] **Modify Retrieval:** Update `agent.py` to perform a "Hybrid Search":
* *Always* fetch facts with `score >= 9` (Critical info).
* Fetch other facts based on vector similarity (Contextual info).

### 3. Build the Knowledge Graph

Instead of just text, store Entities and Relationships. Move from "fuzzy" search to "structured" connections for things like deadlines and projects.

* [ ] **Install NetworkX:** Run `pip install networkx`.
* [ ] **Create Graph Engine:** Create `src/graph_memory.py` to handle adding nodes/edges and saving to `knowledge_graph.json`.
* [ ] **Update LLM:** Add `extract_triplets` to `llm.py` to convert text into `(Subject, Relation, Object)`.
* [ ] **Integrate:** In `agent.py`, call `extract_triplets` on every user message and feed the results into the graph.

### 4. Create "State" Database

Add a Database of State (SQL/JSON) alongside the Vector DB to track current Todo status, active projects, etc., separately from the "fuzzy" chat memory.

* [ ] **Create Storage File:** Initialize an empty `data/todo_list.json`.
* [ ] **Create Tool Functions:** Write Python functions for `add_todo(task)`, `list_todos()`, and `complete_todo(index)`.
* [ ] **Enable Tool Use:** Update `agent.py` to allow the LLM to decide when to call these functions (e.g., if user says "Add to my list", call `add_todo`). -->