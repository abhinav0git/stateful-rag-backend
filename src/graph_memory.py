import networkx as nx
import json
import os
import re
from src.config import BASE_DIR

GRAPH_FILE = os.path.join(BASE_DIR, "data", "knowledge_graph.json")

class GraphMemory:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.load_graph()

    def add_relation(self, source, relation, target):
        if not source or not target: return
        self.graph.add_edge(source, target, relation=relation)
        self.save_graph()

    # finds relationships relevant to entities in the text 
    # returns a list of relationship strings in the format "source --relation--> target"
    def get_context(self, text, max_results: int = 6):
        text_lower = text.lower()
        text_tokens = set(re.findall(r"[a-z0-9_]+", text_lower))
        ranked = []

        for node in self.graph.nodes():
            node_str = str(node).strip()
            node_lower = node_str.lower()
            if not node_lower:
                continue

            node_tokens = set(re.findall(r"[a-z0-9_]+", node_lower))
            token_overlap = len(text_tokens.intersection(node_tokens))
            exact_match = 1 if node_lower in text_lower else 0
            score = (2 * exact_match) + token_overlap
            if score <= 0:
                continue

            # Outgoing: Node -> Target
            for neighbor in self.graph.successors(node):
                rel = self.graph[node][neighbor].get("relation", "related_to")
                ranked.append((score, f"{node} --{rel}--> {neighbor}"))

            # Incoming: Source -> Node
            for predecessor in self.graph.predecessors(node):
                rel = self.graph[predecessor][node].get("relation", "related_to")
                ranked.append((score, f"{predecessor} --{rel}--> {node}"))

        ranked.sort(key=lambda x: x[0], reverse=True)

        deduped = []
        seen = set()
        for _, relation in ranked:
            if relation in seen:
                continue
            seen.add(relation)
            deduped.append(relation)
            if len(deduped) >= max_results:
                break

        return deduped

    # saves the graph to a JSON file
    def save_graph(self):
        data = nx.node_link_data(self.graph)
        with open(GRAPH_FILE, 'w') as f:
            json.dump(data, f)

    def load_graph(self):
        if os.path.exists(GRAPH_FILE):
            try:
                with open(GRAPH_FILE, 'r') as f:
                    data = json.load(f)
                self.graph = nx.node_link_graph(data)
            except:
                self.graph = nx.DiGraph()
