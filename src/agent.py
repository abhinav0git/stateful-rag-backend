import re
from src.memory import Memory
from src.llm import generate_response, extract_facts

class LLM_Model:
    def __init__(self):
        self.memory = Memory()
        self.chat_history = [] 
        self.history_limit = 10 

        # strict about output format
        self.system_prompt = """
        You are a helpful personalized assistant. 
        
        INSTRUCTIONS:
        1. Answer the user's new message directly.
        2. Use the provided "Long Term Memory" and "Short Term History" to personalize your answer.
        3. DO NOT repeat the memory, history, or context in your response. 
        4. Output ONLY your response text.
        """

    def clean_response(self, text):
        
        # if the model repeats the prompt structure like "AI: ...", we only want what comes after.
        if "AI:" in text:
            text = text.split("AI:")[-1]
            
        # regex to remove lines that look like headers (e.g., "**LONG TERM MEMORY**")
        text = re.sub(r'\*\*.*?(MEMORY|HISTORY).*?\*\*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'---.*?(MEMORY|HISTORY).*?---', '', text, flags=re.IGNORECASE)
        
        return text.strip()

    def process_message(self, user_message: str):
        # retrival
        relevant_docs = self.memory.query(user_message)
        long_term_context = "\n".join([f"- {doc}" for doc in relevant_docs]) if relevant_docs else "No relevant past facts."

        # context construction
        short_term_context = "\n".join(self.chat_history)

        # format the prompt to clearly separate "Thinking Context" from "Task"
        full_prompt = f"""
        {self.system_prompt}

        ================ CONTEXT (DO NOT OUTPUT THIS) ================
        [LONG TERM MEMORY]
        {long_term_context}

        [SHORT TERM HISTORY]
        {short_term_context}
        ==============================================================

        User: {user_message}
        """

        # generation
        print(f"Processing: {user_message}")
        raw_response = generate_response(full_prompt)
        
        # cleaning
        cleaned_response = self.clean_response(raw_response)

        # update short-term memory
        self.chat_history.append(f"User: {user_message}")
        self.chat_history.append(f"AI: {cleaned_response}")
        
        if len(self.chat_history) > self.history_limit:
            self.chat_history = self.chat_history[-self.history_limit:]

        # smart storage
        print("Analyzing for facts...")
        fact = extract_facts(user_message, cleaned_response)
        
        if fact:
            print(f"saving new fact: {fact}")
            self.memory.add(fact, metadata={"type": "user_fact"})

        return {
            "response": cleaned_response,
            "context_used": relevant_docs
        }

    def get_all_memories(self):
        return self.memory.get_all()