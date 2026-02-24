import ollama
import json
import re
from typing import Any, Dict, Optional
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

def _extract_json_block(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return None

def _clamp_score(score: Any) -> int:
    try:
        score_value = int(score)
    except Exception:
        return 5
    return max(1, min(10, score_value))

def _normalize_tool(tool_payload: Any) -> Dict[str, str]:
    allowed_tools = {"add_todo", "list_todos", "complete_todo", "none"}
    fallback = {"name": "none", "args": ""}

    if not isinstance(tool_payload, dict):
        return fallback

    raw_name = str(tool_payload.get("name", "none")).strip().lower()
    if raw_name not in allowed_tools:
        raw_name = "none"

    raw_args = tool_payload.get("args", "")
    if raw_name == "complete_todo":
        match = re.search(r"\d+", str(raw_args))
        raw_args = match.group() if match else ""
    elif raw_name == "list_todos":
        raw_args = ""
    else:
        raw_args = str(raw_args).strip()

    return {"name": raw_name, "args": raw_args}

def _normalize_triplets(triplets_payload: Any):
    if not isinstance(triplets_payload, list):
        return []

    cleaned = []
    for item in triplets_payload:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        relation = str(item.get("relation", "")).strip() or "related_to"
        target = str(item.get("target", "")).strip()
        if source and target:
            cleaned.append(
                {"source": source[:100], "relation": relation[:100], "target": target[:100]}
            )

    return cleaned[:12]

def infer_turn(user_input: str, chat_history: list, context: Dict[str, list], system_prompt: str) -> Dict[str, Any]:
    critical_docs = context.get("critical_docs", [])
    graph_docs = context.get("graph_docs", [])
    vector_docs = context.get("vector_docs", [])

    prompt = f"""
    You are an assistant backend planner.
    System instruction: {system_prompt}

    Available tools:
    - add_todo(args: task text)
    - list_todos(args: "")
    - complete_todo(args: task number)
    - none

    Memory context:
    [CRITICAL]
    {chr(10).join([f"- {d}" for d in critical_docs])}
    [GRAPH]
    {chr(10).join([f"- {d}" for d in graph_docs])}
    [VECTOR]
    {chr(10).join([f"- {d}" for d in vector_docs])}

    Recent chat:
    {chr(10).join(chat_history)}

    User message:
    {user_input}

    Return JSON ONLY with this schema:
    {{
      "response": "final assistant response to user",
      "tool": {{"name": "add_todo|list_todos|complete_todo|none", "args": "string"}},
      "fact": {{"text": "optional user fact", "score": 1-10}} or null,
      "triplets": [{{"source": "entity", "relation": "relation", "target": "entity"}}]
    }}

    Rules:
    - Use "none" tool if no tool is needed.
    - Keep response concise and grounded in context.
    - If no durable user fact exists, set "fact" to null.
    - Score 9-10 only for critical durable facts.
    """

    raw = generate_response(prompt)
    parsed_json = _extract_json_block(raw)

    if not parsed_json:
        return {
            "response": raw.strip() or "I am having trouble generating a response right now.",
            "tool": {"name": "none", "args": ""},
            "fact": None,
            "triplets": []
        }

    try:
        data = json.loads(parsed_json)
    except Exception:
        return {
            "response": raw.strip() or "I am having trouble generating a response right now.",
            "tool": {"name": "none", "args": ""},
            "fact": None,
            "triplets": []
        }

    response_text = str(data.get("response") or data.get("assistant_response") or "").strip()
    if not response_text:
        response_text = "I am not sure yet. Could you rephrase that?"

    fact_data = data.get("fact")
    normalized_fact = None
    if isinstance(fact_data, dict):
        fact_text = str(fact_data.get("text") or fact_data.get("fact") or "").strip()
        if fact_text:
            normalized_fact = {"text": fact_text[:500], "score": _clamp_score(fact_data.get("score", 5))}

    return {
        "response": response_text,
        "tool": _normalize_tool(data.get("tool", {})),
        "fact": normalized_fact,
        "triplets": _normalize_triplets(data.get("triplets", []))
    }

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
