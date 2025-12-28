import re
from src.memory import Memory
from src.graph_memory import GraphMemory
from src.tools import TodoEngine
from src.llm import generate_response, extract_facts, summarize_messages, extract_triplets, detect_intent

class LLM_Model:
    def __init__(self):
        self.memory = Memory()
        self.graph = GraphMemory()
        self.todos = TodoEngine()
        self.chat_history = [] 
        self.history_limit = 10 
        self.system_prompt = "You are a smart personal assistant. Use the provided Context to answer."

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

        # 1. tool execution
        tool_res = ""
        intent = detect_intent(user_message)
        if intent["tool"] != "none":
            print(f"tool: {intent['tool']}")
            if intent["tool"] == "add_todo": tool_res = self.todos.add_todo(intent["args"])
            elif intent["tool"] == "list_todos": tool_res = self.todos.list_todos()
            elif intent["tool"] == "complete_todo":
                try: tool_res = self.todos.complete_todo(int(re.search(r'\d+', str(intent["args"])).group()))
                except: tool_res = "invalid task number."

        # 2. retrieval (Vector + Critical + Graph)
        vector_docs = self.memory.query(user_message)
        critical_docs = self.memory.get_critical_memories()
        graph_docs = self.graph.get_context(user_message)
        
        context_str = f"""
        [TOOLS] {tool_res}
        [CRITICAL] {chr(10).join([f"★ {d}" for d in critical_docs])}
        [GRAPH] {chr(10).join([f"🕸 {d}" for d in graph_docs])}
        [VECTOR] {chr(10).join([f"- {d}" for d in vector_docs])}
        """

        # 3. generate
        full_prompt = f"{self.system_prompt}\nCONTEXT:\n{context_str}\nCHAT:\n{chr(10).join(self.chat_history)}\nUser: {user_message}"
        response = self.clean_response(generate_response(full_prompt))

        # 4. memory storage
        self.chat_history.append(f"User: {user_message}")
        self.chat_history.append(f"AI: {response}")
        
        if len(self.chat_history) >= self.history_limit:
            self.memory.add(summarize_messages(self.chat_history), metadata={"type": "episodic", "score": 5})
            self.chat_history = []

        # smartt storage
        fact = extract_facts(user_message, response)
        if fact:
            self.memory.add(fact['fact'], metadata={"score": fact['score'], "type": "fact"})

        triplets = extract_triplets(user_message)
        for t in triplets: self.graph.add_relation(t['source'], t['relation'], t['target'])

        return {
            "response": response,
            "context_used": vector_docs + graph_docs + ([tool_res] if tool_res else [])
        }

    def get_all_memories(self):
        return self.memory.get_all()