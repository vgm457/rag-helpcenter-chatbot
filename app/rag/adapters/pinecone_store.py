import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings

logger = logging.getLogger(__name__)

load_dotenv()


def get_pinecone_client() -> Pinecone:
    """
    Create an Pinecone client with API key from settings or environment.

    Returns:
        Configured Pinecone client instance.

    Raises:
        RuntimeError: If PINECONE_API_KEY is not set in settings or environment.
    """
    api_key = settings.pinecone_api_key or os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing PINECONE_API_KEY (set env var or settings.pinecone_api_key).")
    return Pinecone(api_key=api_key)


def ensure_index(dimension: int) -> None:
    """
    Create the configured Pinecone index if it does not already exist.

    Args:
        dimension: Vector dimensionality for the index.
    """
    pc = get_pinecone_client()
    name = settings.pinecone_index_name

    existing_indexes = {idx["name"] for idx in pc.list_indexes()}

    if name in existing_indexes:
        return

    pc.create_index(
        name=name,
        dimension=dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        ),
    )


def upsert_vectors(
    items: List[Tuple[str, List[float], Dict[str, Any]]],
    namespace: str | None = None,
    batch_size: int = 100,
) -> None:
    """
    Upsert (id, vector, metadata) records into Pinecone.

    Args:
        items: List of (id, vector, metadata) tuples.
        namespace: Pinecone namespace (defaults to settings).
        batch_size: Number of vectors per batch.
    """
    logger.info("pinecone_upsert start items=%d namespace=%s batch_size=%d", len(items), namespace, batch_size)
    namespace = namespace or settings.pinecone_namespace
    pc = get_pinecone_client()
    index = pc.Index(settings.pinecone_index_name)

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        # Pinecone expects list of dicts or tuples; dict is explicit:
        vectors = [{"id": _id, "values": vec, "metadata": meta} for (_id, vec, meta) in batch]
        try:
            index.upsert(vectors=vectors, namespace=namespace)
        except Exception as e:
            logger.exception("pinecone_upsert_failed batch_size=%d namespace=%s error=%s",
                             len(vectors), namespace, str(e))
            raise


def query(
    vector: List[float],
    top_k: int = 5,
    namespace: str | None = None,
) -> List[Dict[str, Any]]:
    """
    Query the Pinecone index for nearest neighbors of a given vector.

    Args:
        vector: Query embedding vector.
        top_k: Number of nearest neighbors to retrieve.
        namespace: Pinecone namespace to query.

    Returns:
        A list of match dictionaries containing: id (str), score (float), metadata (dict)

    Raises:
        Exception: Re-raises any exception encountered during querying,
        after logging diagnostic information.
    """
    logger.debug("pinecone_query top_k=%d namespace=%s", top_k, namespace)
    namespace = namespace or settings.pinecone_namespace
    pc = get_pinecone_client()
    index = pc.Index(settings.pinecone_index_name)

    try:
        res = index.query(vector=vector, top_k=top_k, include_metadata=True, namespace=namespace)
    except Exception as e:
        logger.exception("pinecone_query_failed top_k=%d namespace=%s error=%s", top_k, namespace, str(e))
        raise
    # res.matches is a list of Match objects; convert to plain dicts
    return [{"id": m.id, "score": float(m.score), "metadata": dict(m.metadata or {})} for m in res.matches]


def query_filtered(
    vector: List[float],
    top_k: int = 10,
    final_k: int = 5,
    namespace: str | None = None,
    exclude_section_headings: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Query Pinecone then filter out unwanted sections (e.g. 'Related articles').

    Args:
        vector: Query vector.
        top_k: Number of results to retrieve before filtering.
        final_k: Number of results to return after filtering.
        namespace: Pinecone namespace to query.
        exclude_section_headings: Set of section headings to exclude (e.g. {"Related articles"})

    Returns:
        A filtered list of match dictionaries sorted by relevance score (highest first).
    """
    exclude_section_headings = exclude_section_headings or set()
    matches = query(vector=vector, top_k=top_k, namespace=namespace)

    filtered = [
        m for m in matches
        if (m.get("metadata", {}).get("section_heading") not in exclude_section_headings)
    ]

    return filtered[:final_k]
