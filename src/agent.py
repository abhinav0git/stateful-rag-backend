from src.memory import Memory
from src.llm import generate_response

class LLM_Model:
    def __init__(self):
        self.memory = Memory()
        self.system_prompt = """
        You are a helpful assistant with long term memory. 
        1. Always read the 'Relevant Context' provided below.
        2. Answer the user's question using the context if useful.
        3. If the context is not useful, answer the user's question based on your general knowledge.
        """

    def process_message(self, user_message:str):
        # retrieval
        relevant_docs = self.memory.query(user_message)

        # context formatting
        if relevant_docs:
            context_text = "\n".join([f"- {doc}" for doc in relevant_docs])
        else:
            context_text = "No relevant memories found."
        
        # construct prompt
        full_prompt = f"""
        {context_text}
        {self.system_prompt}
        {user_message}
        """

        # get LLM response
        print(f"processing message: {user_message}")
        response = generate_response(full_prompt)
        print(f"LLM response: {response}")

        # save to memory
        memory_entry = f"user: {user_message}\nLLM_Model: {response}"
        self.memory.add(memory_entry)
        print(f"memory entry updated")

        return {
            "response": response,
            "context_used": relevant_docs
        }
