"""
Vector Retriever: Dense semantic search interface.
"""

from typing import List, Optional
from src.models.schema import RetrievalResult, ModalityType
from src.storage.vector_store import BaseVectorStore, BaseEmbeddingModel, FastEmbedEmbedding
from config.logging_config import logger


class VectorRetriever:
    def __init__(self, vector_store: BaseVectorStore, embedding_model: Optional[BaseEmbeddingModel] = None):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or FastEmbedEmbedding()
        logger.info("Initialized VectorRetriever.")

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        query_vec = self.embedding_model.embed_text(query)
        results = self.vector_store.search(
            query_embedding=query_vec,
            top_k=top_k,
            filter_modality=filter_modality
        )
        return results
