from src.memory import Memory
from src.llm import generate_response, extract_facts

class LLM_Model:
    def __init__(self):
        self.memory = Memory()
        self.chat_history = []
        self.chat_history_limit = 10

        self.system_prompt = """
        You are a personalized assistant with access to memory.
        1. Use the 'Short Term History' to maintain conversation flow.
        2. Use the 'Long Term Memory' to recall facts about the user.
        """

    def process_message(self, user_message:str):
        # retrieval (long term memory)
        relevant_docs = self.memory.query(user_message)
        long_term_context = "\n".join([f"- {doc}" for doc in relevant_docs]) if relevant_docs else "No relevant past facts."
        
        # Format short-term history
        short_term_context = "\n".join(self.chat_history)
        
        # construct prompt
        full_prompt = f"""
        {self.system_prompt}

        --- LONG TERM MEMORY (Facts about User) ---
        {long_term_context}

        --- SHORT TERM HISTORY (Current Conversation) ---
        {short_term_context}

        --- NEW MESSAGE ---
        User: {user_message}
        """
        
        # generate response
        print(f"processing message: {user_message}")
        response = generate_response(full_prompt)

        print("-----------beginning of response-----------")
        print(f"LLM response: {response}")
        print("-----------end of response-----------")
        
        # update short term history
        self.chat_history.append(f"User: {user_message}")
        self.chat_history.append(f"AI: {response}")

        if len(self.chat_history) > self.chat_history_limit:
            self.chat_history = self.chat_history[-self.chat_history_limit:]
        
        # instead of saving the raw chat, we ask the model to extract facts
        print("Analyzing for facts...")
        fact = extract_facts(user_message, response)
        
        if fact:
            print(f"saving new fact: {fact}")
            self.memory.add(fact, metadata={"type": "user_fact"})
        else:
            print("message was irrelevant, no facts saved")

        return {
            "response": response,
            "context_used": relevant_docs
        }
