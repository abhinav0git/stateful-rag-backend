import re
import queue
import threading
from src.memory import Memory
from src.graph_memory import GraphMemory
from src.tools import TodoEngine
from src.llm import infer_turn, summarize_messages

class LLM_Model:
    def __init__(self):
        self.memory = Memory()
        self.graph = GraphMemory()
        self.todos = TodoEngine()
        self.chat_history = [] 
        self.history_limit = 10 
        self.system_prompt = "You are a smart personal assistant. Use the provided Context to answer."
        self._history_lock = threading.Lock()
        self._persistence_queue = queue.Queue()
        self._worker = threading.Thread(target=self._persistence_worker, daemon=True)
        self._worker.start()

    def clean_response(self, text):
        
        # if the model repeats the prompt structure like "AI: ...", we only want what comes after.
        if "AI:" in text:
            text = text.split("AI:")[-1]
            
        # regex to remove lines that look like headers (e.g., "**LONG TERM MEMORY**")
        text = re.sub(r'\*\*.*?(MEMORY|HISTORY).*?\*\*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'---.*?(MEMORY|HISTORY).*?---', '', text, flags=re.IGNORECASE)
        
        return text.strip()

    def process_message(self, user_message: str):
        print(f"processing: {user_message}")

        # 1. retrieval (Vector + Critical + Graph)
        vector_docs = self.memory.query(user_message, n_results=8, top_k=4)
        critical_docs = self.memory.get_critical_memories(limit=5)
        graph_docs = self.graph.get_context(user_message, max_results=6)

        # 2. single-call structured inference
        with self._history_lock:
            chat_snapshot = list(self.chat_history)

        inference = infer_turn(
            user_input=user_message,
            chat_history=chat_snapshot,
            context={
                "critical_docs": critical_docs,
                "graph_docs": graph_docs,
                "vector_docs": vector_docs,
            },
            system_prompt=self.system_prompt,
        )

        # 3. tool execution
        tool_res = ""
        tool = inference.get("tool", {})
        tool_name = tool.get("name", "none")
        tool_args = tool.get("args", "")
        if tool_name != "none":
            print(f"tool: {tool_name}")
            if tool_name == "add_todo":
                tool_res = self.todos.add_todo(tool_args)
            elif tool_name == "list_todos":
                tool_res = self.todos.list_todos()
            elif tool_name == "complete_todo":
                try:
                    task_num = int(re.search(r"\d+", str(tool_args)).group())
                    tool_res = self.todos.complete_todo(task_num)
                except Exception:
                    tool_res = "invalid task number."

        response = self.clean_response(inference.get("response", ""))
        if tool_res and tool_res.lower() not in response.lower():
            response = f"{response}\n\n{tool_res}".strip()

        # 4. async persistence queue
        self._persistence_queue.put(
            {
                "user_message": user_message,
                "response": response,
                "fact": inference.get("fact"),
                "triplets": inference.get("triplets", []),
            }
        )

        return {
            "response": response,
            "context_used": critical_docs + graph_docs + vector_docs + ([tool_res] if tool_res else [])
        }

    def get_all_memories(self):
        return self.memory.get_all()

    def _persistence_worker(self):
        while True:
            payload = self._persistence_queue.get()

            if payload is None:
                self._persistence_queue.task_done()
                break

            try:
                self._persist_turn(payload)
            except Exception as e:
                print(f"error persisting turn: {e}")
            finally:
                self._persistence_queue.task_done()

    def _persist_turn(self, payload: dict):
        user_message = payload.get("user_message", "")
        response = payload.get("response", "")
        fact = payload.get("fact")
        triplets = payload.get("triplets", [])

        summary_target = None
        with self._history_lock:
            self.chat_history.append(f"User: {user_message}")
            self.chat_history.append(f"AI: {response}")

            if len(self.chat_history) >= self.history_limit:
                summary_target = list(self.chat_history)
                self.chat_history = []

        if summary_target:
            summary = summarize_messages(summary_target)
            if summary and summary.strip():
                self.memory.add(summary.strip(), metadata={"type": "episodic", "score": 5})

        if isinstance(fact, dict) and fact.get("text"):
            self.memory.add(
                fact["text"],
                metadata={"score": int(fact.get("score", 5)), "type": "fact"}
            )

        if isinstance(triplets, list):
            for triplet in triplets:
                if not isinstance(triplet, dict):
                    continue
                self.graph.add_relation(
                    triplet.get("source"),
                    triplet.get("relation"),
                    triplet.get("target")
                )

    def shutdown(self):
        self._persistence_queue.put(None)
        self._worker.join(timeout=3)
