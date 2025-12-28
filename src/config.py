import os
from dotenv import load_dotenv

load_dotenv()

# Model Settings
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")           # you can change this to any other local model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text") 

# Server Settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# Smart DB Switching
# If an API KEY is present, default to Cloud. Otherwise, use Local.
# You can override this by setting USE_CLOUD_DB=False in .env
_has_cloud_key = os.getenv("CHROMA_CLOUD_API_KEY") is not None
USE_CLOUD_DB = os.getenv("USE_CLOUD_DB", str(_has_cloud_key)).lower() == "true"

CHROMA_CLOUD_API_KEY = os.getenv("CHROMA_CLOUD_API_KEY")
CHROMA_CLOUD_TENANT = os.getenv("CHROMA_CLOUD_TENANT", "default_tenant")
CHROMA_CLOUD_DATABASE = os.getenv("CHROMA_CLOUD_DATABASE", "default_database")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "chroma_db")   # local db path
COLLECTION_NAME = "agent_memory"

# ensure data directory exists for local files (Graph/Todos)
if not os.path.exists(os.path.join(BASE_DIR, "data")):
    os.makedirs(os.path.join(BASE_DIR, "data"))

# ensure you have
# 1. ollama installed 
# 2. 'ollama pull llama3.2' 
# 3. 'ollama pull nomic-embed-text'
