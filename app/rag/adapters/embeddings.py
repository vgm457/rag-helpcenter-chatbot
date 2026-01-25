import logging
import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings

logger = logging.getLogger(__name__)

load_dotenv()


def get_openai_client() -> OpenAI:
    """
    Create an OpenAI client with API key from settings or environment.

    Returns:
        Configured OpenAI client instance.

    Raises:
        RuntimeError: If OPENAI_API_KEY is not set in settings or environment.
    """
    api_key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY (set env var or settings.openai_api_key).")
    return OpenAI(api_key=api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def embed_texts(texts: List[str], model: str | None = None, batch_size: int = 64) -> List[List[float]]:
    """
    Generate embeddings for a list of texts using OpenAI's embedding API.

    Automatically retries on transient failures (max 3 attempts with exponential backoff).
    Processes texts in batches for efficiency.

    Args:
        texts: List of text strings to embed.
        model: Embedding model name. Defaults to settings.openai_embedding_model
            (text-embedding-3-small).
        batch_size: Number of texts to embed per API call. Defaults to 64.

    Returns:
        List of embedding vectors (each vector is a list of floats).
        For text-embedding-3-small, each vector has 1536 dimensions.

    Raises:
        Exception: If OpenAI API call fails after all retry attempts.
    """
    logger.debug("embed_texts start texts=%d batch_size=%d model=%s", len(texts), batch_size, model)

    client = get_openai_client()
    model = model or settings.openai_embedding_model

    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            resp = client.embeddings.create(model=model, input=batch)
        except Exception as e:
            logger.exception("openai_embeddings_failed batch_size=%d error=%s", len(batch), str(e))
            raise
        # OpenAI returns data aligned with inputs
        vectors.extend([d.embedding for d in resp.data])
    return vectors
