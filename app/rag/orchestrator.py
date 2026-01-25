import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from app.core.config import settings
from app.core.errors import AppError
from app.rag.adapters.embeddings import embed_texts, get_openai_client
from app.rag.adapters.pinecone_store import query
from app.rag.utils import normalize_citations

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "answer.md"


def load_prompt_template() -> str:
    """Load the system prompt template from disk."""
    return PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class Source:
    """
    A retrieved source document with metadata and relevance score.

    Attributes:
        url: Source article URL.
        title: Article title.
        section_heading: Section heading where the content was found.
        score: Similarity score from vector search (0.0-1.0).
        text: Retrieved text content.
    """

    url: str
    title: str
    section_heading: str
    score: float
    text: str


def _filter_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove low-value sections from retrieval results.

    Filters out navigation sections like "Related articles" that add noise
    without helping answer the question.
    """
    out = []
    for m in matches:
        heading = (m.get("metadata") or {}).get("section_heading", "")
        if heading == "Related articles":
            continue
        out.append(m)
    return out


def retrieve_sources(question: str) -> List[Source]:
    """
    Retrieve relevant chunks from Pinecone for a user question.
    Applies filtering and top-k trimming to return the most relevant sources.

    Args:
        question: User's question text.

    Returns:
        List of Source objects, sorted by relevance (highest score first).

    Raises:
        AppError: If embedding or vector store query fails.
    """
    try:
        q_vec = embed_texts([question])[0]
    except Exception as e:
        raise AppError(
            code="embedding_upstream_error",
            message="Failed to embed the query.",
            status_code=502,
        ) from e

    try:
        matches = query(q_vec, top_k=settings.rag_top_k_retrieve)
    except Exception as e:
        logger.exception("pinecone_query_failed")
        raise AppError(
            code="vector_store_unavailable",
            message="Vector store query failed.",
            status_code=503,
        ) from e

    matches = _filter_matches(matches)
    matches = matches[: settings.rag_top_k_final]

    sources: List[Source] = []
    for m in matches:
        md = m.get("metadata") or {}
        sources.append(
            Source(
                url=md.get("url", ""),
                title=md.get("title", ""),
                section_heading=md.get("section_heading", ""),
                score=float(m.get("score", 0.0)),
                text=md.get("text", ""),
            )
        )
    return sources


def _build_context(sources: List[Source]) -> str:
    """
    Build formatted context string from retrieved sources.

    Formats each source with title, section, URL, and content for injection
    into the LLM prompt.
    """
    blocks = []
    for i, s in enumerate(sources, 1):
        blocks.append(
            "\n".join(
                [
                    f"[{i}] Title: {s.title}",
                    f"[{i}] Section: {s.section_heading}",
                    f"[{i}] URL: {s.url}",
                    f"[{i}] Content: {s.text}",
                ]
            )
        )
    return "\n\n".join(blocks)


def answer_question(question: str) -> Dict[str, Any]:
    """
    Main RAG orchestration: retrieve relevant sources and generate grounded answer.

    Workflow:
      1. Retrieve relevant chunks from vector store
      2. Apply relevance threshold guard (prevent hallucinations)
      3. Build prompt with retrieved context
      4. Generate answer via LLM
      5. Return answer with source citations

    Args:
        question: User's question text.

    Returns:
        Dictionary with:
          - answer (str): Generated response text with citations
          - sources (List[Dict]): Retrieved sources with metadata and scores
          - reason (str): Status indicator ("ok")

    Raises:
        AppError: For various failure modes:
          - 400: Empty question
          - 404: No relevant sources found / low confidence
          - 502: Embedding or LLM upstream failure
          - 503: Vector store unavailable
    """
    q = question.strip()
    if not q:
        raise AppError(code="bad_request", message="Question cannot be empty.", status_code=400)

    sources = retrieve_sources(question)
    logger.info(
        "retrieval_stats",
        extra={
            "question_length": len(question),
            "sources_found": len(sources),
            "top_scores": [s.score for s in sources[:3]],
            "mean_score": sum(s.score for s in sources) / len(sources) if sources else 0
        }
    )

    if not sources:
        raise AppError(
            code="not_found",
            message="I couldn't find relevant information in the provided help center content.",
            status_code=404,
        )

    top1 = sources[0].score
    if top1 < settings.rag_score_threshold:
        logger.info("low_confidence top1_score=%.4f threshold=%.4f", top1, settings.rag_score_threshold)
        raise AppError(
            code="low_confidence",
            message="I couldn't find this in the provided help center content.",
            status_code=404,
            details={"top_score": top1},
        )

    context = _build_context(sources)

    client: OpenAI = get_openai_client()

    template = load_prompt_template()
    prompt = template.format(context=context, question=question)

    try:
        resp = client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
    except Exception as e:
        logger.exception("llm_call_failed")
        raise AppError(
            code="llm_upstream_error",
            message="Failed to generate an answer from the language model.",
            status_code=502,
        ) from e

    answer = resp.choices[0].message.content or ""
    answer = normalize_citations(answer.strip())

    return {
        "answer": answer.strip(),
        "sources": [
            {
                "index": i + 1,
                "url": s.url,
                "title": s.title,
                "section_heading": s.section_heading,
                "score": s.score,
            }
            for i, s in enumerate(sources)
        ],
        "reason": "ok",
    }
