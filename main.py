from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.agent import LLM_Model
from src.config import HOST, PORT
import uvicorn

# global agent instance
agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    try:
        print("starting agent system...")
        agent = LLM_Model()
        print("agent initialized successfully")
    except Exception as e:
        print(f"failed to initialize agent: {e}")
    
    yield  # The application runs here
    
    if agent:
        agent.shutdown()
    print("agent system goes byebye")

# initialize app
app = FastAPI(title="Local Memory LLM_Model API", lifespan=lifespan)

# configure cors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# data models
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    context: list

# endpoints
@app.get("/")
def health_check():
    status = "active" if agent else "error"
    return {"status": status, "system": "Local Memory LLM_Model"}

@app.get("/memories")
def get_memories():
    if not agent:
        raise HTTPException(status_code=500, detail="Agent system not initialized")
    
    try:
        memories = agent.get_all_memories()
        return {"memories": memories}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not agent:
        raise HTTPException(status_code=500, detail="LLM_Model system not initialized")
    
    try:
        # Pass the message to the agent logic
        result = agent.process_message(request.message)
        
        return ChatResponse(
            response=result["response"],
            context=result["context_used"]
        )
    except Exception as e:
        print(f"error during chat processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
