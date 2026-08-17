"""
Re-ranker: Cross-Encoder / Cohere / Similarity scoring to re-order and filter candidate chunks.
"""

from typing import List, Optional
from src.models.schema import RetrievalResult
from config.logging_config import logger
from config.settings import settings


class ReRanker:
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider or settings.RERANKER_PROVIDER
        self._init_backend()
        logger.info(f"Initialized ReRanker (provider: {self.provider})")

    def _init_backend(self):
        if self.provider == "cohere" and settings.COHERE_API_KEY:
            try:
                import cohere
                self.cohere_client = cohere.Client(api_key=settings.COHERE_API_KEY)
            except Exception as e:
                logger.warning(f"Cohere init failed ({e}), using similarity reranking.")
                self.provider = "similarity"
        elif self.provider == "flashrank":
            try:
                from flashrank import Ranker
                self.flashrank_ranker = Ranker()
            except Exception as e:
                logger.warning(f"FlashRank init failed ({e}), using similarity reranking.")
                self.provider = "similarity"

    def rerank(self, query: str, results: List[RetrievalResult], top_k: int = 5) -> List[RetrievalResult]:
        if not results:
            return []

        if self.provider == "cohere" and hasattr(self, "cohere_client"):
            return self._rerank_cohere(query, results, top_k)
        elif self.provider == "flashrank" and hasattr(self, "flashrank_ranker"):
            return self._rerank_flashrank(query, results, top_k)
        else:
            return self._rerank_lexical_similarity(query, results, top_k)

    def _rerank_cohere(self, query: str, results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        docs = [r.content for r in results]
        response = self.cohere_client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=docs,
            top_n=top_k
        )
        ranked = []
        for hit in response.results:
            orig = results[hit.index]
            orig.score = float(hit.relevance_score)
            ranked.append(orig)
        return ranked

    def _rerank_flashrank(self, query: str, results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        from flashrank import RerankRequest
        passages = [{"id": i, "text": r.content} for i, r in enumerate(results)]
        req = RerankRequest(query=query, passages=passages)
        rerank_resp = self.flashrank_ranker.rerank(req)

        ranked = []
        for hit in rerank_resp[:top_k]:
            orig = results[hit["id"]]
            orig.score = float(hit["score"])
            ranked.append(orig)
        return ranked

    def _rerank_lexical_similarity(self, query: str, results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        # Weighted combination of keyword coverage and original score
        q_words = set(query.lower().split())
        for r in results:
            content_words = set(r.content.lower().split())
            overlap = len(q_words.intersection(content_words)) / max(len(q_words), 1)
            # Boost visual tables & graph paths for complex multi-hop queries
            modality_boost = 1.2 if r.modality in ["table", "diagram"] else 1.0
            r.score = (0.6 * r.score + 0.4 * overlap) * modality_boost

        sorted_results = sorted(results, key=lambda x: x.score, reverse=True)
        return sorted_results[:top_k]
