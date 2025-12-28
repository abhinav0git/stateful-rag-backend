import json
import os
from src.config import BASE_DIR

TODO_FILE = os.path.join(BASE_DIR, "data", "todo_list.json")

class TodoEngine:
    def __init__(self):
        self._ensure_file()

    def _ensure_file(self):
        if not os.path.exists(TODO_FILE):
            with open(TODO_FILE, "w") as f:
                json.dump([], f)

    def _load(self):
        try:
            with open(TODO_FILE, "r") as f:
                return json.load(f)
        except:
            return []

    def _save(self, todos):
        with open(TODO_FILE, "w") as f:
            json.dump(todos, f, indent=2)

    def add_todo(self, task: str):
        todos = self._load()
        todos.append({"task": task, "status": "pending"})
        self._save(todos)
        return f"added task: '{task}'"

    def list_todos(self):
        todos = self._load()
        if not todos:
            return "your todo list is empty"
        
        result = "**your To-Do List:**\n"
        for i, item in enumerate(todos):
            icon = "✅" if item["status"] == "done" else "⬜"
            result += f"{i+1}. {icon} {item['task']}\n"
        return result

    def complete_todo(self, index: int):
        idx = index - 1 # User sees 1-based index
        todos = self._load()
        
        if 0 <= idx < len(todos):
            todos[idx]["status"] = "done"
            self._save(todos)
            return f"marked task #{index} as done!"
        return f"task #{index} not found."