"""
Ingestion Pipeline: End-to-end multi-modal ingestion orchestrator.
Coordinates document parsing, vision analysis, chunking, entity extraction,
and parallel index population across Graph, Vector, and BM25 stores.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from src.models.schema import Document, DocumentChunk, Entity, Relation
from src.ingestion.document_parser import DocumentParser
from src.ingestion.visual_extractor import VisualExtractor
from src.ingestion.chunker import MultiModalChunker
from src.ingestion.entity_relation_extractor import EntityRelationExtractor
from src.storage.graph_store import BaseGraphStore
from src.storage.vector_store import BaseVectorStore
from src.storage.bm25_store import BM25Store
from src.storage.doc_store import DocumentStore
from config.logging_config import logger


class IngestionPipeline:
    def __init__(
        self,
        graph_store: BaseGraphStore,
        vector_store: BaseVectorStore,
        bm25_store: BM25Store,
        doc_store: DocumentStore,
        parser: Optional[DocumentParser] = None,
        visual_extractor: Optional[VisualExtractor] = None,
        chunker: Optional[MultiModalChunker] = None,
        entity_extractor: Optional[EntityRelationExtractor] = None
    ):
        self.graph_store = graph_store
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.doc_store = doc_store

        self.parser = parser or DocumentParser()
        self.visual_extractor = visual_extractor or VisualExtractor()
        self.chunker = chunker or MultiModalChunker()
        self.entity_extractor = entity_extractor or EntityRelationExtractor()

        logger.info("Initialized IngestionPipeline.")

    def ingest_file(self, file_path: str) -> Dict[str, Any]:
        """
        Executes complete ingestion workflow for a single document file.
        """
        logger.info(f"==> Starting ingestion for: {file_path}")

        # 1. Parse document structure
        doc, parsed_elements = self.parser.parse_document(file_path)
        self.doc_store.add_document(doc)

        # 2. Visual analysis (tables, diagrams, charts)
        visual_components = []
        for elem in parsed_elements:
            page_num = elem.get("page_number", 1)
            page_img = elem.get("page_image_path")
            page_raw = elem.get("raw_text", "")

            # Run visual analysis
            comps = self.visual_extractor.analyze_visual_page(
                page_image_path=page_img,
                page_text=page_raw,
                page_number=page_num
            )
            visual_components.extend(comps)

        logger.info(f"Extracted {len(visual_components)} visual components (tables/diagrams).")

        # 3. Multi-modal chunking
        chunks = self.chunker.chunk_document(
            document=doc,
            parsed_elements=parsed_elements,
            visual_components=visual_components
        )
        self.doc_store.add_chunks(chunks)

        # 4. Extract Entities and Relations
        entities, relations = self.entity_extractor.extract_from_chunks(chunks)

        # 5. Populate Storage Backends
        # a. Graph Store
        for ent in entities:
            self.graph_store.add_entity(ent)
        for rel in relations:
            self.graph_store.add_relation(rel)

        # b. Vector Store
        self.vector_store.add_chunks(chunks)

        # c. BM25 Store
        self.bm25_store.add_chunks(chunks)

        summary = {
            "document_id": doc.id,
            "filename": doc.filename,
            "num_pages": doc.num_pages,
            "num_chunks": len(chunks),
            "num_visual_components": len(visual_components),
            "num_entities": len(entities),
            "num_relations": len(relations)
        }
        logger.info(f"==> Successfully ingested {doc.filename}: {summary}")
        return summary

    def ingest_batch(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        results = []
        for fp in file_paths:
            try:
                res = self.ingest_file(fp)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed to ingest {fp}: {e}")
                results.append({"filename": fp, "error": str(e)})
        return results
