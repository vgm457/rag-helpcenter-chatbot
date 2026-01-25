import logging

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.core.errors import AppError, app_error_handler, unhandled_exception_handler
from app.core.logging import RequestLoggingMiddleware
from app.rag.orchestrator import answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

app = FastAPI(title="RAG Help Center Chatbot")

app.add_middleware(RequestLoggingMiddleware)

app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)


class ChatRequest(BaseModel):
    """
    Request body for the chat endpoint.

    Attributes:
        question: User question text (validated to be non-empty and bounded).
    """
    question: str = Field(..., min_length=1, max_length=5000)


class SourceOut(BaseModel):
    """
    A single source citation returned with an answer.

    Attributes:
        index: 1-based index used for inline citations (e.g. [1]).
        url: Source document URL.
        title: Source document title.
        section_heading: Section heading where the chunk was retrieved from.
        score: Similarity score from vector search.
    """
    index: int
    url: str
    title: str
    section_heading: str
    score: float


class ChatResponse(BaseModel):
    """
    Response returned by the chat endpoint.

    Attributes:
        answer: Final answer text with inline citations.
        sources: List of sources used to ground the answer.
        reason: Status indicator (e.g. "ok", "low_confidence").
        top_score: Optional top retrieval score (useful for debugging/UX).
    """
    answer: str
    sources: list[SourceOut]
    reason: str
    top_score: float | None = None


@app.get("/health")
def health():
    """
    Health check endpoint.

    Returns:
        A minimal status payload indicating the service is running.
    """
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Chat endpoint: run the RAG pipeline for a user question.

    Args:
        req: Incoming request payload containing the question.

    Returns:
        The orchestrator response (answer, sources, reason, etc.).
    """
    return answer_question(req.question)
