import ollama
from src.config import LLM_MODEL

def generate_response(prompt: str) -> str:
    """
    sends prompt to local LLM (Ollama) and returns the text response.
    """
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response['message']['content']
    except Exception as e:
        print(f"error calling LLM, {LLM_MODEL}: {e}")
        return "having trouble connecting to my brain, is it running?"

def extract_facts(user_input: str, ai_response: str) -> str:
    prompt = f"""
    Analyze the following interaction between a User and an AI.
    Extract any personal details, preferences, habits, or specific facts about the User.
    
    User: {user_input}
    AI: {ai_response}
    
    Rules:
    - If the user mentions their name, location, job, or likes/dislikes, extract it.
    - Return ONLY the fact as a simple statement (e.g., "User likes python", "User's name is John").
    - If no relevant facts are found, return the word "NONE".
    - Do NOT summarize the conversation. Only extract facts.
    """

    try:
        response = ollama.chat(
            model = LLM_MODEL,
            messages = [{"role": "user", "content": prompt}]
        )
        content = response['message']['content'].strip()
        return None if content.lower() == "none" else content
    except Exception as e:
        print(f"error extracting facts: {e}")
        return None