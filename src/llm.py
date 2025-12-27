import ollama
from src.config import LLM_MODEL

def generate_response(prompt: str) -> str:
    """
    sends prompt to local LLM via Ollama and returns the text response.
    """
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    'role': 'user', 
                    'content': prompt
                }
            ]
        )
        return response['message']['content']
    except Exception as e:
        print(f"error calling LLM, {LLM_MODEL}: {e}")
        return "having trouble connecting to my brain, is it running?"