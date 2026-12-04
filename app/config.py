"""Settings, read from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Vector store: a Qdrant server URL, or ":memory:" for tests and quick demos.
    qdrant_url: str = ":memory:"
    collection: str = "docs"

    # Retrieval: "dense" (embeddings), "sparse" (BM25) or "hybrid" (both, fused).
    retrieval_mode: str = "hybrid"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    top_k: int = 4

    # Chunking.
    chunk_size: int = 900
    chunk_overlap: int = 120

    # LLM: any OpenAI-compatible endpoint (OpenAI, Groq, Together, a local Ollama server).
    # Leave llm_base_url empty to run without an LLM: the API then returns an
    # extractive answer (the best-matching sentences) with its sources.
    llm_base_url: str = ""
    llm_api_key: str = "not-needed"
    llm_model: str = "qwen2.5:1.5b-instruct"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0

    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
