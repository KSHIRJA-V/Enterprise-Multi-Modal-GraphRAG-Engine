"""
Document Parser: Ingests PDFs, images, and text documents.
Supports PyMuPDF (fitz) layout extraction with page rendering, and provides a pure-Python fallback.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from src.models.schema import Document, ModalityType
from config.logging_config import logger
from config.settings import settings


class DocumentParser:
    def __init__(self, output_dir: Optional[Path] = None, dpi: int = 200):
        self.output_dir = output_dir or settings.CACHE_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        logger.info(f"Initialized DocumentParser (output_dir: {self.output_dir}, dpi: {self.dpi})")

    def parse_document(self, file_path: str) -> Tuple[Document, List[Dict[str, Any]]]:
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Document not found at {file_path}")

        ext = p.suffix.lower()
        if ext == ".pdf":
            return self._parse_pdf(p)
        elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
            return self._parse_single_image(p)
        elif ext in [".txt", ".md"]:
            return self._parse_text_file(p)
        else:
            return self._parse_text_file(p)

    def _parse_pdf(self, path: Path) -> Tuple[Document, List[Dict[str, Any]]]:
        try:
            import fitz # PyMuPDF
            doc = fitz.open(str(path))
            num_pages = len(doc)
            document_record = Document(
                filename=path.name,
                file_path=str(path),
                file_type="pdf",
                num_pages=num_pages,
                metadata={"title": doc.metadata.get("title", path.stem), "author": doc.metadata.get("author", "")}
            )

            elements: List[Dict[str, Any]] = []

            for page_idx in range(num_pages):
                page = doc[page_idx]
                page_num = page_idx + 1

                # 1. Render page image for Vision-LLM processing
                page_image_path = None
                try:
                    zoom = self.dpi / 72.0
                    matrix = fitz.Matrix(zoom, zoom)
                    pix = page.get_pixmap(matrix=matrix)
                    page_image_name = f"{path.stem}_p{page_num}.png"
                    img_p = self.output_dir / page_image_name
                    pix.save(str(img_p))
                    page_image_path = str(img_p)
                except Exception:
                    pass

                # 2. Extract layout text blocks
                blocks = page.get_text("dict").get("blocks", [])
                page_text_blocks = []

                for b in blocks:
                    b_type = b.get("type", 0)
                    bbox = b.get("bbox", [0, 0, 0, 0])
                    if b_type == 0:
                        block_text = ""
                        for line in b.get("lines", []):
                            line_text = "".join([span.get("text", "") for span in line.get("spans", [])])
                            block_text += line_text + " "
                        block_text = block_text.strip()
                        if block_text:
                            page_text_blocks.append({"type": "text", "text": block_text, "bbox": bbox, "page": page_num})

                raw_text = page.get_text("text")
                elements.append({
                    "page_number": page_num,
                    "page_image_path": page_image_path,
                    "text_blocks": page_text_blocks,
                    "raw_text": raw_text
                })

            doc.close()
            logger.info(f"Parsed PDF '{path.name}': {num_pages} pages.")
            return document_record, elements

        except ImportError:
            logger.warning("PyMuPDF (fitz) not installed. Reading PDF as raw text stream fallback.")
            raw_content = path.read_bytes().decode("latin1", errors="ignore")
            # Extract plain text characters from stream
            clean_lines = [line for line in raw_content.splitlines() if len(line.strip()) > 3 and not line.startswith("%")]
            content = "\n".join(clean_lines[:100])
            doc = Document(filename=path.name, file_path=str(path), file_type="pdf", num_pages=1)
            elements = [{
                "page_number": 1,
                "page_image_path": None,
                "text_blocks": [{"type": "text", "text": content, "bbox": [0,0,0,0], "page": 1}],
                "raw_text": content
            }]
            return doc, elements

    def _parse_single_image(self, path: Path) -> Tuple[Document, List[Dict[str, Any]]]:
        document_record = Document(
            filename=path.name,
            file_path=str(path),
            file_type="image",
            num_pages=1,
            metadata={"format": path.suffix.lower()}
        )
        elements = [{
            "page_number": 1,
            "page_image_path": str(path),
            "text_blocks": [],
            "raw_text": f"[Image file: {path.name}]"
        }]
        return document_record, elements

    def _parse_text_file(self, path: Path) -> Tuple[Document, List[Dict[str, Any]]]:
        content = path.read_text(encoding="utf-8", errors="ignore")
        document_record = Document(
            filename=path.name,
            file_path=str(path),
            file_type="text",
            num_pages=1,
            metadata={"lines": len(content.splitlines())}
        )
        elements = [{
            "page_number": 1,
            "page_image_path": None,
            "text_blocks": [{"type": "text", "text": content, "bbox": [0, 0, 100, 100], "page": 1}],
            "raw_text": content
        }]
        return document_record, elements
