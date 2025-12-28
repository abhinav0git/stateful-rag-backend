import networkx as nx
import json
import os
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
    def get_context(self, text):
        found = []
        text_lower = text.lower()
        
        for node in self.graph.nodes():
            if str(node).lower() in text_lower:
                # Outgoing: Node -> Target
                for neighbor in self.graph.successors(node):
                    rel = self.graph[node][neighbor].get('relation', 'related_to')
                    found.append(f"{node} --{rel}--> {neighbor}")
                
                # Incoming: Source -> Node
                for predecessor in self.graph.predecessors(node):
                    rel = self.graph[predecessor][node].get('relation', 'related_to')
                    found.append(f"{predecessor} --{rel}--> {node}")

        return found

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