"""
Application Settings and Configuration Management
Uses Pydantic BaseSettings for strong typing, environment variable parsing, and dynamic fallbacks.
"""

from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Execution Mode
    EXECUTION_MODE: Literal["production", "local"] = Field(
        default="local",
        description="Local mode uses in-memory NetworkX and In-Memory Vector Store. Production uses Neo4j and Qdrant."
    )

    # LLM Settings
    LLM_PROVIDER: Literal["openai", "gemini", "anthropic", "ollama", "mock"] = Field(
        default="mock",
        description="LLM Provider to use. 'mock' mode enables zero-dependency testing."
    )
    LLM_MODEL: str = Field(default="gpt-4o")
    LLM_TEMPERATURE: float = Field(default=0.0)
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None)
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434")

    # Embeddings
    EMBEDDING_PROVIDER: Literal["fastembed", "openai", "gemini", "mock"] = Field(
        default="fastembed",
        description="Embeddings engine: 'fastembed' (local ONNX runtime), 'openai', 'gemini', or 'mock'."
    )
    EMBEDDING_MODEL: str = Field(default="BAAI/bge-small-en-v1.5")
    EMBEDDING_DIMENSION: int = Field(default=384)

    # Neo4j Graph DB
    NEO4J_URI: str = Field(default="bolt://localhost:7687")
    NEO4J_USERNAME: str = Field(default="neo4j")
    NEO4J_PASSWORD: str = Field(default="graphrag_password123")
    NEO4J_DATABASE: str = Field(default="neo4j")

    # Qdrant Vector DB
    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_API_KEY: Optional[str] = Field(default=None)
    QDRANT_COLLECTION_NAME: str = Field(default="enterprise_multimodal_graphrag")

    # Reranker
    RERANKER_PROVIDER: Literal["flashrank", "cohere", "similarity"] = Field(default="similarity")
    COHERE_API_KEY: Optional[str] = Field(default=None)

    # Document & Chunking
    CHUNK_SIZE: int = Field(default=800)
    CHUNK_OVERLAP: int = Field(default=150)
    VISION_DPI: int = Field(default=200)

    # Retrieval Tuning
    VECTOR_TOP_K: int = Field(default=10)
    BM25_TOP_K: int = Field(default=10)
    GRAPH_HOPS: int = Field(default=2)
    RRF_K: int = Field(default=60)
    FINAL_TOP_K: int = Field(default=5)

    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    CACHE_DIR: Path = BASE_DIR / "data" / "cache"
    SAMPLES_DIR: Path = BASE_DIR / "data" / "samples"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
