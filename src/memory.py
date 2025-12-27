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
        