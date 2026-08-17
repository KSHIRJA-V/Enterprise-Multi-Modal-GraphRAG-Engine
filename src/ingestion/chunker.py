"""
Multi-Modal Chunker: Hierarchical chunking preserving cross-references between text paragraphs,
structured Markdown tables, and visual diagram descriptions.
"""

from typing import List, Dict, Any, Optional
import uuid
from src.models.schema import Document, DocumentChunk, ModalityType
from config.logging_config import logger
from config.settings import settings


class MultiModalChunker:
    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(f"Initialized MultiModalChunker (chunk_size: {self.chunk_size}, overlap: {self.chunk_overlap})")

    def chunk_document(
        self,
        document: Document,
        parsed_elements: List[Dict[str, Any]],
        visual_components: List[Dict[str, Any]]
    ) -> List[DocumentChunk]:
        """
        Creates fine-grained chunks from text and attaches visual tables/diagrams as first-class chunks.
        """
        chunks: List[DocumentChunk] = []

        # 1. Chunk text elements per page
        for page_data in parsed_elements:
            page_num = page_data.get("page_number", 1)
            raw_text = page_data.get("raw_text", "")
            page_img = page_data.get("page_image_path")

            if raw_text.strip():
                text_chunks = self._chunk_text(raw_text, doc_id=document.id, page_num=page_num, image_path=page_img)
                chunks.extend(text_chunks)

        # 2. Add visual components (tables, diagrams) as dedicated high-priority chunks
        for comp in visual_components:
            cid = str(uuid.uuid4())
            modality = comp.get("modality", ModalityType.TABLE)
            title = comp.get("title", "Visual Component")
            content = f"[{modality.value.upper()}: {title}]\n{comp.get('content', '')}"

            visual_chunk = DocumentChunk(
                chunk_id=cid,
                doc_id=document.id,
                content=content,
                modality=modality,
                page_number=comp.get("page_number", 1),
                image_path=comp.get("image_path"),
                structured_data=comp.get("structured_data"),
                metadata={"title": title, "is_visual": True}
            )
            chunks.append(visual_chunk)

        logger.info(f"Created {len(chunks)} multi-modal chunks for document '{document.filename}'.")
        return chunks

    def _chunk_text(
        self,
        text: str,
        doc_id: str,
        page_num: int,
        image_path: Optional[str]
    ) -> List[DocumentChunk]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

        chunks = []
        current_chunk_words: List[str] = []
        current_len = 0

        for para in paragraphs:
            words = para.split()
            if not words:
                continue

            if current_len + len(words) > self.chunk_size and current_chunk_words:
                chunk_content = " ".join(current_chunk_words)
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        content=chunk_content,
                        modality=ModalityType.TEXT,
                        page_number=page_num,
                        image_path=image_path,
                        metadata={"source_page": page_num}
                    )
                )
                # Apply overlap
                overlap_words = current_chunk_words[-self.chunk_overlap:] if len(current_chunk_words) > self.chunk_overlap else []
                current_chunk_words = list(overlap_words)
                current_len = len(current_chunk_words)

            current_chunk_words.extend(words)
            current_len += len(words)

        if current_chunk_words:
            chunk_content = " ".join(current_chunk_words)
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    content=chunk_content,
                    modality=ModalityType.TEXT,
                    page_number=page_num,
                    image_path=image_path,
                    metadata={"source_page": page_num}
                )
            )

        return chunks
