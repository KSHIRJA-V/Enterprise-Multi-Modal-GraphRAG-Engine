"""
BM25 Retriever: Sparse lexical search interface.
"""

from typing import List, Optional
from src.models.schema import RetrievalResult, ModalityType
from src.storage.bm25_store import BM25Store
from config.logging_config import logger


class BM25Retriever:
    def __init__(self, bm25_store: BM25Store):
        self.bm25_store = bm25_store
        logger.info("Initialized BM25Retriever.")

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        return self.bm25_store.search(
            query=query,
            top_k=top_k,
            filter_modality=filter_modality
        )
