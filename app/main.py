import logging, os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .rag import Index, answer

app = FastAPI(title="FinBase Support Assistant")
index = Index()

class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[str] = Field(default_factory=list, max_length=20)

@app.post("/api/chat")
def chat(body: Chat):
    try:
        return answer(index, body.question, body.history)
    except Exception:
        logging.exception("chat failed")
        raise HTTPException(502, "The answer service is unavailable. Please try again.")

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(index.chunks), "dense": bool(index.faiss), "llm_key": bool(os.getenv("GEMINI_API_KEY"))}

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent.parent / "static/index.html")
