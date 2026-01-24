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
    Create an OpenAI client (reads OPENAI_API_KEY from env if not set in settings).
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
    Embed a list of texts using OpenAI embeddings.

    Notes:
    - For `text-embedding-3-small`, embedding dimension is 1536 by default.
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
