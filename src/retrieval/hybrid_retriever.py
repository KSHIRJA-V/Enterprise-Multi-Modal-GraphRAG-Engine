"""
Hybrid Retriever: Reciprocal Rank Fusion (RRF) combining Vector Similarity,
BM25 Keyword Matching, and Knowledge Graph Multi-Hop Traversal.
"""

from typing import List, Dict, Optional
from src.models.schema import RetrievalResult, RetrievalSource, ModalityType
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import ReRanker
from config.logging_config import logger
from config.settings import settings


class HybridRetriever:
    """
    Production Hybrid Retriever orchestrating parallel retrieval routes:
    - Vector Semantic Search (Dense)
    - BM25 Lexical Search (Sparse)
    - Knowledge Graph Multi-Hop Traversal (Relational)
    Merged via Reciprocal Rank Fusion (RRF) + Cross-Encoder Re-ranking.
    """

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        graph_retriever: GraphRetriever,
        reranker: Optional[ReRanker] = None,
        rrf_k: int = settings.RRF_K,
        vector_weight: float = 1.0,
        bm25_weight: float = 0.8,
        graph_weight: float = 1.2
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.graph_retriever = graph_retriever
        self.reranker = reranker or ReRanker()
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.graph_weight = graph_weight
        logger.info("Initialized HybridRetriever with RRF.")

    def retrieve(
        self,
        query: str,
        top_k: int = settings.FINAL_TOP_K,
        filter_modality: Optional[ModalityType] = None,
        enable_graph: bool = True,
        enable_bm25: bool = True,
        enable_vector: bool = True
    ) -> List[RetrievalResult]:
        # 1. Parallel multi-route retrieval
        vector_hits: List[RetrievalResult] = []
        bm25_hits: List[RetrievalResult] = []
        graph_hits: List[RetrievalResult] = []

        if enable_vector:
            vector_hits = self.vector_retriever.retrieve(query, top_k=settings.VECTOR_TOP_K, filter_modality=filter_modality)
        if enable_bm25:
            bm25_hits = self.bm25_retriever.retrieve(query, top_k=settings.BM25_TOP_K, filter_modality=filter_modality)
        if enable_graph:
            graph_hits = self.graph_retriever.retrieve(query, max_hops=settings.GRAPH_HOPS, top_k=settings.VECTOR_TOP_K)

        logger.info(f"Retrieved: {len(vector_hits)} vector hits, {len(bm25_hits)} BM25 hits, {len(graph_hits)} graph hits.")

        # 2. Reciprocal Rank Fusion (RRF)
        # RRF_Score(d) = sum( weight_i / (k + rank_i(d)) )
        fused_scores: Dict[str, float] = {}
        chunk_map: Dict[str, RetrievalResult] = {}
        sources_map: Dict[str, List[RetrievalSource]] = {}

        def process_ranked_list(hits: List[RetrievalResult], weight: float, source: RetrievalSource):
            for rank, item in enumerate(hits):
                cid = item.chunk_id
                rrf_score = weight / (self.rrf_k + rank + 1)
                fused_scores[cid] = fused_scores.get(cid, 0.0) + rrf_score

                if cid not in chunk_map:
                    chunk_map[cid] = item
                    sources_map[cid] = [source]
                else:
                    sources_map[cid].append(source)
                    # Merge entity context
                    if item.entities_involved:
                        chunk_map[cid].entities_involved = list(set(chunk_map[cid].entities_involved + item.entities_involved))
                    if item.graph_path:
                        chunk_map[cid].graph_path = item.graph_path

        if enable_vector:
            process_ranked_list(vector_hits, self.vector_weight, RetrievalSource.VECTOR)
        if enable_bm25:
            process_ranked_list(bm25_hits, self.bm25_weight, RetrievalSource.BM25)
        if enable_graph:
            process_ranked_list(graph_hits, self.graph_weight, RetrievalSource.GRAPH_NEIGHBORHOOD)

        # 3. Assemble fused results
        fused_results: List[RetrievalResult] = []
        for cid, score in fused_scores.items():
            res = chunk_map[cid]
            res.score = score
            res.source = RetrievalSource.RRF_FUSED
            res.metadata["retrieval_sources"] = [s.value for s in sources_map[cid]]
            fused_results.append(res)

        fused_results = sorted(fused_results, key=lambda x: x.score, reverse=True)

        # 4. Final Re-ranking
        ranked_results = self.reranker.rerank(query=query, results=fused_results, top_k=top_k)
        logger.info(f"Returning {len(ranked_results)} top re-ranked chunks.")
        return ranked_results
