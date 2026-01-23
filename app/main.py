import logging

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.core.errors import AppError, app_error_handler, unhandled_exception_handler
from app.core.middleware import RequestLoggingMiddleware
from app.rag.orchestrator import answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

app = FastAPI(title="RAG Help Center Chatbot")

app.add_middleware(RequestLoggingMiddleware)

app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)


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
