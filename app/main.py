from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.rag.orchestrator import answer_question

app = FastAPI(title="RAG Help Center Chatbot")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=5000)


class SourceOut(BaseModel):
    index: int
    url: str
    title: str
    section_heading: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    reason: str
    top_score: float | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return answer_question(req.question)
