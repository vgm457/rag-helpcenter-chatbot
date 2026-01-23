from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from app.core.config import settings
from app.rag.adapters.embeddings import embed_texts, get_openai_client
from app.rag.adapters.pinecone_store import query
from app.rag.utils import normalize_citations

PROMPT_PATH = Path(__file__).parent / "prompts" / "answer.md"


def load_prompt_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class Source:
    url: str
    title: str
    section_heading: str
    score: float
    text: str


def _filter_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove low-value sections from retrieval results.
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
    Applies filtering + top-k trimming.
    """
    q_vec = embed_texts([question])[0]

    matches = query(q_vec, top_k=settings.rag_top_k_retrieve)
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
    Build a compact context string to inject into the prompt.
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
    Main RAG entrypoint:
    - retrieve context
    - apply threshold guard
    - call LLM
    - return answer + sources
    """
    sources = retrieve_sources(question)

    if not sources:
        return {
            "answer": "I couldn't find relevant information in the provided help center content.",
            "sources": [],
            "reason": "no_matches",
        }

    top1 = sources[0].score
    if top1 < settings.rag_score_threshold:
        return {
            "answer": "I couldn't find this in the provided help center content.",
            "sources": [],
            "reason": "low_confidence",
            "top_score": top1,
        }

    context = _build_context(sources)

    client: OpenAI = get_openai_client()

    template = load_prompt_template()
    prompt = template.format(context=context, question=question)

    resp = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )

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
