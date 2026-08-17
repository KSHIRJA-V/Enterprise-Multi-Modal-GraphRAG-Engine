"""
BM25 Sparse Lexical Store for Exact Matching (identifiers, financial terms, codes).
"""

import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from src.models.schema import DocumentChunk, RetrievalResult, RetrievalSource, ModalityType
from config.logging_config import logger


class BM25Store:
    def __init__(self):
        self.chunks: Dict[str, DocumentChunk] = {}
        self.chunk_ids: List[str] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        logger.info("Initialized BM25 Sparse Index.")

    def _tokenize(self, text: str) -> List[str]:
        # Lowercase, alphanumeric tokens and clean currency/symbols
        tokens = re.findall(r'[\w$%\.]+', text.lower().replace(',', ''))
        return tokens if tokens else [""]

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return

        for c in chunks:
            if c.chunk_id not in self.chunks:
                self.chunks[c.chunk_id] = c
                self.chunk_ids.append(c.chunk_id)
                self.tokenized_corpus.append(self._tokenize(c.content))

        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            logger.info(f"Updated BM25 Index with {len(self.chunks)} total documents.")

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        if not self.bm25 or not self.chunk_ids:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        raw_scores = self.bm25.get_scores(tokenized_query)
        max_score = max(raw_scores) if max(raw_scores) > 0 else 1.0

        # Sort indices by score descending
        ranked_indices = sorted(range(len(raw_scores)), key=lambda i: raw_scores[i], reverse=True)

        results: List[RetrievalResult] = []
        for idx in ranked_indices:
            score = raw_scores[idx]
            cid = self.chunk_ids[idx]
            chunk = self.chunks[cid]

            if filter_modality and chunk.modality != filter_modality:
                continue

            # Check if at least one query token appears in doc
            doc_tokens = set(self.tokenized_corpus[idx])
            q_matches = len(set(tokenized_query).intersection(doc_tokens))

            if score <= 0 and q_matches == 0:
                continue

            # Normalized score with term-overlap guarantee
            norm_score = max(float(score / max_score) if max_score > 0 else 0.5, q_matches / len(tokenized_query))

            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    content=chunk.content,
                    modality=chunk.modality,
                    score=min(1.0, norm_score),
                    source=RetrievalSource.BM25,
                    doc_id=chunk.doc_id,
                    page_number=chunk.page_number,
                    image_path=chunk.image_path,
                    entities_involved=chunk.entity_ids,
                    metadata=chunk.metadata
                )
            )
            if len(results) >= top_k:
                break

        return results

    def clear(self) -> None:
        self.chunks.clear()
        self.chunk_ids.clear()
        self.tokenized_corpus.clear()
        self.bm25 = None
        logger.info("Cleared BM25 Store.")
