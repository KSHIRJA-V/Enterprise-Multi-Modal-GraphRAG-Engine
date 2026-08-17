"""
Graph Retriever: Multi-hop graph traversal, entity neighborhood expansion,
and shortest relational path discovery between query entities.
"""

import re
from typing import List, Dict, Any, Optional, Set
from src.models.schema import RetrievalResult, RetrievalSource, ModalityType, DocumentChunk
from src.storage.graph_store import BaseGraphStore
from src.storage.doc_store import DocumentStore
from config.logging_config import logger


class GraphRetriever:
    def __init__(self, graph_store: BaseGraphStore, doc_store: DocumentStore):
        self.graph_store = graph_store
        self.doc_store = doc_store
        logger.info("Initialized GraphRetriever.")

    def extract_query_entities(self, query: str) -> List[str]:
        """Identifies key potential entity names from the user query."""
        # Check capitalized terms and tokens
        potential_entities = []
        tokens = re.findall(r'\b[A-Za-z0-9\-\.]+\b', query)

        # Check all nodes in graph for exact/partial matches
        all_graph = self.graph_store.get_all_graph_data()
        known_nodes = [n["id"] for n in all_graph.nodes]

        query_low = query.lower()
        for node_name in known_nodes:
            if node_name.lower() in query_low:
                potential_entities.append(node_name)

        # If no exact graph match, extract capitalized words or main nouns
        if not potential_entities:
            caps = re.findall(r'\b[A-Z][a-z0-9]+\b', query)
            stopwords = {"What", "Who", "Where", "When", "Why", "How", "Explain", "List", "Show", "Describe", "Which", "Is", "Are"}
            potential_entities = [c for c in caps if c not in stopwords]

        return list(set(potential_entities))

    def retrieve(
        self,
        query: str,
        max_hops: int = 2,
        top_k: int = 10
    ) -> List[RetrievalResult]:
        """
        Extracts entities from the query, traverses the graph to collect multi-hop neighborhoods
        and shortest paths, and fetches corresponding grounded document chunks.
        """
        entities = self.extract_query_entities(query)
        if not entities:
            logger.info("No query entities matched in graph.")
            return []

        logger.info(f"Graph retrieval seed entities: {entities}")
        results: List[RetrievalResult] = []
        visited_chunk_ids: Set[str] = set()

        # 1. Multi-hop Neighborhood Expansion
        traversed_triplets = []
        for ent in entities:
            neighbors = self.graph_store.get_neighbors(ent, max_hops=max_hops)
            for rel in neighbors:
                traversed_triplets.append(f"({rel['source']}) -[{rel['relation_type']}]-> ({rel['target']}) : {rel['description']}")
                for cid in rel.get("chunk_ids", []):
                    if cid not in visited_chunk_ids:
                        visited_chunk_ids.add(cid)
                        chunk = self.doc_store.get_chunk(cid)
                        if chunk:
                            results.append(
                                RetrievalResult(
                                    chunk_id=chunk.chunk_id,
                                    content=chunk.content,
                                    modality=chunk.modality,
                                    score=0.95,
                                    source=RetrievalSource.GRAPH_NEIGHBORHOOD,
                                    doc_id=chunk.doc_id,
                                    page_number=chunk.page_number,
                                    image_path=chunk.image_path,
                                    entities_involved=[rel["source"], rel["target"]],
                                    graph_path=[rel["source"], rel["relation_type"], rel["target"]],
                                    metadata={"relation_type": rel["relation_type"], "description": rel["description"]}
                                )
                            )

        # 2. Relational Path Discovery between pairs of entities
        if len(entities) >= 2:
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    paths = self.graph_store.find_path(entities[i], entities[j], max_hops=max_hops + 1)
                    for path in paths:
                        path_str = " -> ".join(path)
                        # Create synthetic path context chunk
                        results.append(
                            RetrievalResult(
                                chunk_id=f"path_{i}_{j}_{len(results)}",
                                content=f"[Knowledge Graph Multi-Hop Path]: {path_str}",
                                modality=ModalityType.TEXT,
                                score=0.98,
                                source=RetrievalSource.GRAPH_PATH,
                                entities_involved=path,
                                graph_path=path,
                                metadata={"is_synthetic_path": True}
                            )
                        )

        # 3. Direct Entity Node chunks
        for ent_name in entities:
            ent_obj = self.graph_store.get_entity(ent_name)
            if ent_obj:
                for cid in ent_obj.chunk_ids:
                    if cid not in visited_chunk_ids:
                        visited_chunk_ids.add(cid)
                        chunk = self.doc_store.get_chunk(cid)
                        if chunk:
                            results.append(
                                RetrievalResult(
                                    chunk_id=chunk.chunk_id,
                                    content=chunk.content,
                                    modality=chunk.modality,
                                    score=0.90,
                                    source=RetrievalSource.GRAPH_NEIGHBORHOOD,
                                    doc_id=chunk.doc_id,
                                    page_number=chunk.page_number,
                                    image_path=chunk.image_path,
                                    entities_involved=[ent_name],
                                    metadata={"entity_type": ent_obj.entity_type}
                                )
                            )

        return results[:top_k]
