import chromadb
from chromadb.utils import embedding_functions
from src.config import (DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, USE_CLOUD_DB, CHROMA_CLOUD_API_KEY, CHROMA_CLOUD_TENANT, CHROMA_CLOUD_DATABASE)
import os, time, uuid

class Memory:
    def __init__(self):
        # define embedding fxn
        self.embedding_fn = embedding_functions.OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name=EMBEDDING_MODEL,
        )
        # init client based on config
        if USE_CLOUD_DB:
            print(f"connecting chroma db cloud ({CHROMA_CLOUD_DATABASE})...")
            try:
                self.client = chromadb.CloudClient(
                    api_key=CHROMA_CLOUD_API_KEY,
                    tenant=CHROMA_CLOUD_TENANT,
                    database=CHROMA_CLOUD_DATABASE
                )
            except Exception as e:
                print(f"error connecting to chroma db cloud: {e}")
                raise e
        else:
            print(f"connecting chroma db local ({DB_PATH})...")
            self.client = chromadb.PersistentClient(path=DB_PATH)
        
        # get or create collection
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME,
            embedding_function=self.embedding_fn
        )

    # save memory (text) with optional metadata
    def add(self, text: str, metadata: dict = None):
        if metadata is None:
            metadata = {}
        
        if "timestamp" not in metadata:
            metadata["timestamp"] = time.time()
        
        self.collection.add(
            documents=[text],
            metadatas=[metadata],
            ids=[str(uuid.uuid4())]
        )

    # query memory for top n most similar memories
    def query(self, text: str, n_results: int = 3):
        try:
            results = self.collection.query(
                query_texts=[text],
                n_results=n_results
            )
            return results['documents'][0] if results['documents'] else []
        except Exception as e:
            print(f"error querying memory: {e}")
            return []
    
    # relevance scoring [retrieve memories with score >= 9 (critical info like names, allergies)]
    def get_critical_memories(self):
        try:
            results = self.collection.get(
                where={"score": {"$gte": 9}}
            )
            return results['documents'] if results['documents'] else []
        except Exception as e:
            print(f"error fetching critical memories: {e}")
            return []
    
    # retrieve all memories
    def get_all(self):
        try:
            results = self.collection.get()
            
            formatted_memories = []
            if results['ids']:
                for i in range(len(results['ids'])):
                    item = {
                        "id": results['ids'][i],
                        "text": results['documents'][i],
                        "metadata": results['metadatas'][i] if results['metadatas'] else {},
                        "timestamp": results['metadatas'][i].get("timestamp") if results['metadatas'] else None
                    }
                    formatted_memories.append(item)
            
            # newest first
            formatted_memories.sort(key=lambda x: x.get("timestamp") or 0, reverse=True)
            return formatted_memories
            
        except Exception as e:
            print(f"error getting all memories: {e}")
            return []