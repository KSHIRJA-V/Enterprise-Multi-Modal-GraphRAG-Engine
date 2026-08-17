"""
Storage Layer Unit Tests
"""

import pytest
from src.models.schema import Entity, Relation, DocumentChunk, ModalityType
from src.storage.graph_store import NetworkXGraphStore
from src.storage.vector_store import InMemoryVectorStore, FastEmbedEmbedding
from src.storage.bm25_store import BM25Store
from src.storage.doc_store import DocumentStore


def test_networkx_graph_store():
    store = NetworkXGraphStore()

    e1 = Entity(name="Alphabet", entity_type="ORGANIZATION", description="Parent company")
    e2 = Entity(name="Google", entity_type="ORGANIZATION", description="Search subsidiary")
    e3 = Entity(name="DeepMind", entity_type="ORGANIZATION", description="AI lab")

    store.add_entity(e1)
    store.add_entity(e2)
    store.add_entity(e3)

    r1 = Relation(source_name="Alphabet", target_name="Google", relation_type="OWNS")
    r2 = Relation(source_name="Alphabet", target_name="DeepMind", relation_type="OWNS")

    store.add_relation(r1)
    store.add_relation(r2)

    assert store.get_entity("Alphabet") is not None
    assert store.get_entity("Google") is not None

    neighbors = store.get_neighbors("Alphabet", max_hops=1)
    assert len(neighbors) == 2

    paths = store.find_path("Google", "DeepMind", max_hops=3)
    assert len(paths) > 0
    assert paths[0] == ["Google", "Alphabet", "DeepMind"]

    data = store.get_all_graph_data()
    assert len(data.nodes) == 3
    assert len(data.edges) == 2


def test_in_memory_vector_store():
    store = InMemoryVectorStore()
    chunk1 = DocumentChunk(doc_id="doc1", content="Alphabet financial performance 2024 revenue growth", modality=ModalityType.TEXT)
    chunk2 = DocumentChunk(doc_id="doc1", content="DeepMind Gemini 1.5 Pro multimodal foundation model", modality=ModalityType.TEXT)

    store.add_chunks([chunk1, chunk2])

    query_vec = store.embedding_model.embed_text("Alphabet financial earnings")
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == chunk1.chunk_id


def test_bm25_store():
    store = BM25Store()
    chunk1 = DocumentChunk(doc_id="doc1", content="Q2 2024 Cloud revenue reached $10,347 Million", modality=ModalityType.TABLE)
    chunk2 = DocumentChunk(doc_id="doc1", content="Waymo operates autonomous vehicles in Phoenix", modality=ModalityType.TEXT)

    store.add_chunks([chunk1, chunk2])

    results = store.search("Cloud $10,347", top_k=1)
    assert len(results) == 1
    assert results[0].chunk_id == chunk1.chunk_id
