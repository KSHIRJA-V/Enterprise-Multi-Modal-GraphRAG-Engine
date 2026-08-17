"""
Vector Storage Layer: Abstract base class with Qdrant and In-Memory Vector Store implementations.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np
from src.models.schema import DocumentChunk, RetrievalResult, RetrievalSource, ModalityType
from config.logging_config import logger


class BaseEmbeddingModel(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        pass


class FastEmbedEmbedding(BaseEmbeddingModel):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        self._init_model()

    def _init_model(self):
        try:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)
            logger.info(f"Loaded FastEmbed model: {self.model_name}")
        except Exception as e:
            logger.warning(f"FastEmbed not available ({e}), falling back to deterministic local embedder.")
            self._model = None

    def embed_text(self, text: str) -> List[float]:
        if self._model:
            embeddings = list(self._model.embed([text]))
            return embeddings[0].tolist()
        return self._fallback_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self._model:
            embeddings = list(self._model.embed(texts))
            return [e.tolist() for e in embeddings]
        return [self._fallback_embed(t) for t in texts]

    def _fallback_embed(self, text: str, dim: int = 384) -> List[float]:
        # Deterministic hashing embedding fallback for zero-dependency testing
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()
        for i, word in enumerate(words):
            h = hash(word)
            idx = abs(h) % dim
            val = ((h >> 8) % 100) / 100.0
            vec[idx] += val
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


class BaseVectorStore(ABC):
    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        pass

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass


class InMemoryVectorStore(BaseVectorStore):
    """
    In-memory Vector Store using cosine similarity for lightning-fast testing and local mode.
    """

    def __init__(self, embedding_model: Optional[BaseEmbeddingModel] = None):
        self.embedding_model = embedding_model or FastEmbedEmbedding()
        self.chunks: Dict[str, DocumentChunk] = {}
        self.chunk_ids: List[str] = []
        self.embeddings_matrix: Optional[np.ndarray] = None
        logger.info("Initialized InMemoryVectorStore.")

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return

        texts_to_embed = []
        chunks_to_embed = []
        for c in chunks:
            self.chunks[c.chunk_id] = c
            if c.embedding is None:
                texts_to_embed.append(c.content)
                chunks_to_embed.append(c)

        if texts_to_embed:
            vectors = self.embedding_model.embed_batch(texts_to_embed)
            for chunk, vec in zip(chunks_to_embed, vectors):
                chunk.embedding = vec

        self._rebuild_index()
        logger.info(f"Indexed {len(chunks)} chunks in InMemoryVectorStore (Total: {len(self.chunks)}).")

    def _rebuild_index(self):
        self.chunk_ids = list(self.chunks.keys())
        if not self.chunk_ids:
            self.embeddings_matrix = None
            return

        matrix = [self.chunks[cid].embedding for cid in self.chunk_ids]
        self.embeddings_matrix = np.array(matrix, dtype=np.float32)
        # Normalize rows
        norms = np.linalg.norm(self.embeddings_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings_matrix = self.embeddings_matrix / norms

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        if self.embeddings_matrix is None or len(self.chunk_ids) == 0:
            return []

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores = np.dot(self.embeddings_matrix, q_vec)
        ranked_indices = np.argsort(scores)[::-1]

        results: List[RetrievalResult] = []
        for idx in ranked_indices:
            cid = self.chunk_ids[idx]
            chunk = self.chunks[cid]
            if filter_modality and chunk.modality != filter_modality:
                continue

            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    content=chunk.content,
                    modality=chunk.modality,
                    score=float(scores[idx]),
                    source=RetrievalSource.VECTOR,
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

    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        return self.chunks.get(chunk_id)

    def clear(self) -> None:
        self.chunks.clear()
        self.chunk_ids.clear()
        self.embeddings_matrix = None
        logger.info("Cleared InMemoryVectorStore.")


class QdrantVectorStore(BaseVectorStore):
    """
    Production-grade Qdrant Vector Store with payload filtering and collection management.
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "enterprise_multimodal_graphrag",
        dimension: int = 384,
        api_key: Optional[str] = None,
        embedding_model: Optional[BaseEmbeddingModel] = None
    ):
        self.url = url
        self.collection_name = collection_name
        self.dimension = dimension
        self.api_key = api_key
        self.embedding_model = embedding_model or FastEmbedEmbedding()
        self.client = None
        self._connect()

    def _connect(self):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            self.client = QdrantClient(url=self.url, api_key=self.api_key)
            collections = self.client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE)
                )
            logger.info(f"Connected to Qdrant at {self.url}, collection: {self.collection_name}")
        except Exception as e:
            logger.warning(f"Could not connect to Qdrant ({e}). Will use in-memory fallback.")
            self.client = None

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not self.client or not chunks:
            return

        from qdrant_client.models import PointStruct
        texts = [c.content for c in chunks if c.embedding is None]
        if texts:
            vectors = self.embedding_model.embed_batch(texts)
            idx = 0
            for c in chunks:
                if c.embedding is None:
                    c.embedding = vectors[idx]
                    idx += 1

        points = []
        for c in chunks:
            points.append(
                PointStruct(
                    id=c.chunk_id,
                    vector=c.embedding,
                    payload={
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "content": c.content,
                        "modality": c.modality.value,
                        "page_number": c.page_number,
                        "image_path": c.image_path,
                        "entity_ids": c.entity_ids,
                        "metadata": c.metadata
                    }
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        logger.info(f"Upserted {len(points)} points into Qdrant collection {self.collection_name}")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_modality: Optional[ModalityType] = None
    ) -> List[RetrievalResult]:
        if not self.client:
            return []

        from qdrant_client.models import Filter, FieldCondition, MatchValue
        query_filter = None
        if filter_modality:
            query_filter = Filter(
                must=[FieldCondition(key="modality", match=MatchValue(value=filter_modality.value))]
            )

        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            query_filter=query_filter
        )

        results = []
        for hit in search_result:
            p = hit.payload or {}
            results.append(
                RetrievalResult(
                    chunk_id=p.get("chunk_id", str(hit.id)),
                    content=p.get("content", ""),
                    modality=ModalityType(p.get("modality", "text")),
                    score=float(hit.score),
                    source=RetrievalSource.VECTOR,
                    doc_id=p.get("doc_id"),
                    page_number=p.get("page_number", 1),
                    image_path=p.get("image_path"),
                    entities_involved=p.get("entity_ids", []),
                    metadata=p.get("metadata", {})
                )
            )
        return results

    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        if not self.client:
            return None
        res = self.client.retrieve(collection_name=self.collection_name, ids=[chunk_id])
        if res:
            p = res[0].payload or {}
            return DocumentChunk(
                chunk_id=p.get("chunk_id", chunk_id),
                doc_id=p.get("doc_id", ""),
                content=p.get("content", ""),
                modality=ModalityType(p.get("modality", "text")),
                page_number=p.get("page_number", 1),
                image_path=p.get("image_path"),
                entity_ids=p.get("entity_ids", []),
                metadata=p.get("metadata", {})
            )
        return None

    def clear(self) -> None:
        if self.client:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted Qdrant collection {self.collection_name}")
