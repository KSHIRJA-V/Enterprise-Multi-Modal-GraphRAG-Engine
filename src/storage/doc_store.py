"""
Document Store for persistence and metadata lookup of full documents and chunks.
"""

from typing import Dict, Optional, List
from src.models.schema import Document, DocumentChunk
from config.logging_config import logger


class DocumentStore:
    def __init__(self):
        self.documents: Dict[str, Document] = {}
        self.chunks: Dict[str, DocumentChunk] = {}
        logger.info("Initialized DocumentStore.")

    def add_document(self, doc: Document) -> None:
        self.documents[doc.id] = doc

    def add_chunk(self, chunk: DocumentChunk) -> None:
        self.chunks[chunk.chunk_id] = chunk

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        for c in chunks:
            self.chunks[c.chunk_id] = c

    def get_document(self, doc_id: str) -> Optional[Document]:
        return self.documents.get(doc_id)

    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        return self.chunks.get(chunk_id)

    def get_chunks_for_document(self, doc_id: str) -> List[DocumentChunk]:
        return [c for c in self.chunks.values() if c.doc_id == doc_id]

    def get_all_documents(self) -> List[Document]:
        return list(self.documents.values())

    def clear(self) -> None:
        self.documents.clear()
        self.chunks.clear()
        logger.info("Cleared DocumentStore.")
