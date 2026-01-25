import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


class Settings(BaseModel):
    # paths
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")

    # OpenAI
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Pinecone
    pinecone_api_key: str | None = None
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "rag-helpcenter")
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")       # free tier often limited
    pinecone_metric: str = "cosine"                                        # recommended for OpenAI embeddings
    pinecone_namespace: str = os.getenv("PINECONE_NAMESPACE", "dev")

    # Rag
    rag_top_k_retrieve: int = 8
    rag_top_k_final: int = 3
    rag_score_threshold: float = 0.45


settings = Settings()
