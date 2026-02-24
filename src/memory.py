import chromadb
from chromadb.utils import embedding_functions
from src.config import (DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, USE_CLOUD_DB, CHROMA_CLOUD_API_KEY, CHROMA_CLOUD_TENANT, CHROMA_CLOUD_DATABASE)
import time, uuid, math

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
    def query(self, text: str, n_results: int = 8, top_k: int = 4):
        try:
            results = self.collection.query(
                query_texts=[text],
                n_results=n_results
            )
            documents = results.get("documents", [[]])[0] if results.get("documents") else []
            distances = results.get("distances", [[]])[0] if results.get("distances") else []
            metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []

            now = time.time()
            ranked = []
            for idx, doc in enumerate(documents):
                if not doc:
                    continue

                distance = distances[idx] if idx < len(distances) else 1.0
                metadata = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
                try:
                    distance_value = float(distance)
                except Exception:
                    distance_value = 1.0
                try:
                    timestamp = float(metadata.get("timestamp", now))
                except Exception:
                    timestamp = now

                similarity = 1.0 / (1.0 + max(0.0, distance_value))
                age_seconds = max(0.0, now - timestamp)
                recency = math.exp(-age_seconds / 604800.0)  # 7-day decay
                rank = (0.85 * similarity) + (0.15 * recency)

                ranked.append((rank, similarity, timestamp, str(doc).strip()))

            ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

            deduped = []
            seen = set()
            for _, _, _, doc in ranked:
                if doc not in seen:
                    seen.add(doc)
                    deduped.append(doc)
                if len(deduped) >= top_k:
                    break

            return deduped
        except Exception as e:
            print(f"error querying memory: {e}")
            return []
    
    # relevance scoring [retrieve memories with score >= 9 (critical info like names, allergies)]
    def get_critical_memories(self, limit: int = 5):
        try:
            results = self.collection.get(
                where={"score": {"$gte": 9}}
            )
            documents = results.get("documents", []) or []
            metadatas = results.get("metadatas", []) or []

            ranked = []
            for idx, doc in enumerate(documents):
                if not doc:
                    continue
                metadata = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
                try:
                    score = int(metadata.get("score", 0))
                except Exception:
                    score = 0
                try:
                    timestamp = float(metadata.get("timestamp", 0))
                except Exception:
                    timestamp = 0.0
                ranked.append((score, timestamp, str(doc).strip()))

            ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)

            deduped = []
            seen = set()
            for _, _, doc in ranked:
                if doc not in seen:
                    seen.add(doc)
                    deduped.append(doc)
                if len(deduped) >= limit:
                    break

            return deduped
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
