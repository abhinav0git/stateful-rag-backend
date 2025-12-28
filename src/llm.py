import ollama
import json
import re
from src.config import LLM_MODEL

def generate_response(prompt: str) -> str:
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response['message']['content']
    except Exception as e:
        print(f"error calling LLM, {LLM_MODEL}: {e}")
        return "having trouble connecting to my brain, is it running?"

# extracts fact with Importance Score (1-10)
def extract_facts(user_input: str, ai_response: str) -> str:
    prompt = f"""
    Analyze the chat. Extract ONE core fact about the user.
    Assign a 'score' (1-10):
    - 10: Critical (Allergies, Names, Goals).
    - 5: Moderate (Hobbies).
    - 1: Trivial.
    
    User: {user_input}
    AI: {ai_response}
    
    Return JSON ONLY: {{"fact": "User is allergic to nuts", "score": 10}}
    If no fact, return null.
    """
    try:
        res = generate_response(prompt)
        match = re.search(r'\{.*\}', res, re.DOTALL)
        if match:
            data = json.loads(match.group())
            if data.get("fact"): return data
    except: pass
    return None

# extracts Knowledge Graph triplets
def extract_triplets(text: str):
    prompt = f"""
    Extract knowledge triplets.
    Return JSON list: [{{"source": "Entity", "relation": "Action", "target": "Entity"}}]
    Input: "{text}"
    If none, return []
    """
    try:
        res = generate_response(prompt)
        match = re.search(r'\[.*\]', res, re.DOTALL)
        if match: return json.loads(match.group())
    except: pass
    return []

# detects if a Tool should be used
def detect_intent(text: str):
    prompt = f"""
    Select tool:
    - 'add_todo' (Args: task text)
    - 'list_todos' (Args: "")
    - 'complete_todo' (Args: task index int)
    - 'none'

    User: "{text}"
    Return JSON ONLY: {{"tool": "...", "args": "..."}}
    """
    try:
        res = generate_response(prompt)
        match = re.search(r'\{.*\}', res, re.DOTALL)
        if match: return json.loads(match.group())
    except: pass
    return {"tool": "none"}

def summarize_messages(messages: list) -> str:
    history_text = "\n".join(messages)
    prompt = f"""
    Task: Summarize the following short conversation into a single concise paragraph.
    Focus on retaining key facts, user preferences, and the flow of events.
    
    Conversation History:
    {history_text}
    
    Summary:
    """
    return generate_response(prompt)