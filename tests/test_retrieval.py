"""
Retrieval Layer Unit Tests
"""

import pytest
from src.models.schema import DocumentChunk, ModalityType, Entity, Relation
from src.storage.graph_store import NetworkXGraphStore
from src.storage.vector_store import InMemoryVectorStore
from src.storage.bm25_store import BM25Store
from src.storage.doc_store import DocumentStore
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import ReRanker
from src.retrieval.hybrid_retriever import HybridRetriever


def test_hybrid_retriever():
    g_store = NetworkXGraphStore()
    v_store = InMemoryVectorStore()
    b_store = BM25Store()
    d_store = DocumentStore()

    c1 = DocumentChunk(doc_id="doc1", content="DeepMind Technologies developed Gemini 1.5 Pro.", modality=ModalityType.TEXT)
    c2 = DocumentChunk(doc_id="doc1", content="Alphabet owns DeepMind and Google.", modality=ModalityType.TEXT)

    d_store.add_chunks([c1, c2])
    v_store.add_chunks([c1, c2])
    b_store.add_chunks([c1, c2])

    e1 = Entity(name="Alphabet", entity_type="ORGANIZATION", chunk_ids=[c2.chunk_id])
    e2 = Entity(name="DeepMind", entity_type="ORGANIZATION", chunk_ids=[c1.chunk_id, c2.chunk_id])
    e3 = Entity(name="Gemini", entity_type="TECHNOLOGY", chunk_ids=[c1.chunk_id])

    g_store.add_entity(e1)
    g_store.add_entity(e2)
    g_store.add_entity(e3)
    g_store.add_relation(Relation(source_name="Alphabet", target_name="DeepMind", relation_type="OWNS", chunk_ids=[c2.chunk_id]))
    g_store.add_relation(Relation(source_name="DeepMind", target_name="Gemini", relation_type="PRODUCES", chunk_ids=[c1.chunk_id]))

    vr = VectorRetriever(v_store)
    br = BM25Retriever(b_store)
    gr = GraphRetriever(g_store, d_store)
    hybrid = HybridRetriever(vr, br, gr)

    results = hybrid.retrieve("What models does DeepMind produce for Alphabet?", top_k=2)
    assert len(results) > 0
    assert any("Gemini" in r.content or "DeepMind" in r.content for r in results)
