 # Stateful RAG via Local LLM & Vector DB

 A lightweight FastAPI backend that exposes a conversational LLM model with stateful memory (broken as of now).
 It runs entirely against your local LLM stack via Ollama and stores/retrieves memories from ChromaDB (cloud or local).

 ## About the app
 - Provides an HTTP API for chatting with an model that (tries to) remember previous interactions.
 - Uses a vector database (ChromaDB) to store conversation snippets and retrieve relevant context.
 - Wraps a local LLM (via Ollama) so you can experiment without sending data to external APIs.

 ## Purpose & utility
 - Build a **local-first personal assistant** that can recall prior conversations and notes.
 - Prototype **memory-augmented model** without wiring up cloud infrastructure.
 - Serve as a **backend building block** for frontends (CLI, desktop, web UI, etc.) that need stateful chat.

 ## Tech stack
 - **Language:** Python
 - **Web framework:** FastAPI + Uvicorn
 - **LLM runtime:** Ollama (default `llama3.2`)
 - **Embeddings:** Ollama `nomic-embed-text` (or value from `EMBEDDING_MODEL`)
 - **Vector DB / memory:** ChromaDB (cloud or local persistent client)
 - **Config & env:** `python-dotenv`, `.env` file for model/server/db settings

 # SETUP GUIDE

## for test running the app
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
