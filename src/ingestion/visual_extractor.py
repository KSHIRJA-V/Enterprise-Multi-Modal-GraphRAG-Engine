"""
Visual Extractor: Vision-LLM parser for complex tables, schematics, charts, and diagrams.
Translates visual artifacts into structured Markdown tables, JSON metrics, and entity-rich descriptions.
"""

import json
import base64
import os
from typing import Dict, Any, List, Optional
from pathlib import Path
from src.models.schema import ModalityType
from config.logging_config import logger
from config.settings import settings


class VisualExtractor:
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider or settings.LLM_PROVIDER
        logger.info(f"Initialized VisualExtractor with provider: {self.provider}")

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def analyze_visual_page(
        self,
        page_image_path: Optional[str],
        page_text: str,
        page_number: int
    ) -> List[Dict[str, Any]]:
        """
        Analyzes page visual artifacts to discover and extract:
        1. Markdown formatted tables
        2. Architecture & workflow diagram descriptions
        3. Financial/metric charts and KPI summaries
        """
        if not page_image_path or not os.path.exists(page_image_path):
            return self._heuristic_table_extractor(page_text, page_number)

        if self.provider == "openai" and settings.OPENAI_API_KEY:
            return self._analyze_with_openai_vision(page_image_path, page_text, page_number)
        elif self.provider == "gemini" and settings.GEMINI_API_KEY:
            return self._analyze_with_gemini_vision(page_image_path, page_text, page_number)
        else:
            return self._heuristic_visual_extractor(page_image_path, page_text, page_number)

    def _analyze_with_openai_vision(self, image_path: str, page_text: str, page_number: int) -> List[Dict[str, Any]]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            base64_img = self._encode_image(image_path)

            prompt = (
                "You are an expert multi-modal document parser. Inspect the attached document page image. "
                "Extract all: "
                "1. Tables (convert to strict Markdown tables with exact headers and cell values). "
                "2. Diagrams, charts, flowcharts, or system schematics (describe components, connections, and key metrics). "
                "Output a valid JSON list of extracted visual components: "
                '[{"type": "table"|"diagram", "title": "...", "content": "Markdown/description", "entities": ["..."]}]'
            )

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}}
                        ]
                    }
                ],
                response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            items = data.get("items", data.get("components", []))
            if isinstance(data, list):
                items = data

            results = []
            for it in items:
                modality = ModalityType.TABLE if it.get("type") == "table" else ModalityType.DIAGRAM
                results.append({
                    "modality": modality,
                    "title": it.get("title", f"Visual Asset (Page {page_number})"),
                    "content": it.get("content", ""),
                    "structured_data": it,
                    "page_number": page_number,
                    "image_path": image_path
                })
            return results
        except Exception as e:
            logger.warning(f"OpenAI vision call failed ({e}). Falling back to heuristic visual extraction.")
            return self._heuristic_visual_extractor(image_path, page_text, page_number)

    def _analyze_with_gemini_vision(self, image_path: str, page_text: str, page_number: int) -> List[Dict[str, Any]]:
        try:
            import google.generativeai as genai
            from PIL import Image
            genai.configure(api_key=settings.GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-1.5-flash")
            img = Image.open(image_path)

            prompt = (
                "Extract all tables into Markdown format and describe all diagrams/charts from this page. "
                "Return a JSON object with key 'components' containing list of objects: "
                "[{'type': 'table'|'diagram', 'title': '...', 'content': '...', 'entities': ['...']}]"
            )
            response = model.generate_content([prompt, img])
            text = response.text
            # Clean json
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            data = json.loads(text)
            components = data.get("components", [])

            results = []
            for it in components:
                modality = ModalityType.TABLE if it.get("type") == "table" else ModalityType.DIAGRAM
                results.append({
                    "modality": modality,
                    "title": it.get("title", f"Visual Asset (Page {page_number})"),
                    "content": it.get("content", ""),
                    "structured_data": it,
                    "page_number": page_number,
                    "image_path": image_path
                })
            return results
        except Exception as e:
            logger.warning(f"Gemini vision call failed ({e}). Falling back to heuristic visual extraction.")
            return self._heuristic_visual_extractor(image_path, page_text, page_number)

    def _heuristic_table_extractor(self, text: str, page_number: int) -> List[Dict[str, Any]]:
        """Extracts markdown or column-aligned tables from raw text."""
        lines = text.splitlines()
        results = []
        table_lines = []
        in_table = False

        for line in lines:
            stripped = line.strip()
            # Detect pipe table or tab-separated structure
            if "|" in stripped or "\t" in stripped:
                in_table = True
                table_lines.append(stripped)
            elif in_table:
                if len(table_lines) >= 2:
                    content = "\n".join(table_lines)
                    results.append({
                        "modality": ModalityType.TABLE,
                        "title": f"Structured Table (Page {page_number})",
                        "content": content,
                        "structured_data": {"raw_table": content},
                        "page_number": page_number,
                        "image_path": None
                    })
                table_lines = []
                in_table = False

        if in_table and len(table_lines) >= 2:
            content = "\n".join(table_lines)
            results.append({
                "modality": ModalityType.TABLE,
                "title": f"Structured Table (Page {page_number})",
                "content": content,
                "structured_data": {"raw_table": content},
                "page_number": page_number,
                "image_path": None
            })

        return results

    def _heuristic_visual_extractor(self, image_path: str, page_text: str, page_number: int) -> List[Dict[str, Any]]:
        """Intelligent local heuristic parser detecting tables and diagram captions."""
        results = self._heuristic_table_extractor(page_text, page_number)

        # Check for diagram / figure / chart keywords
        lines = page_text.splitlines()
        for i, line in enumerate(lines):
            low = line.lower().strip()
            if any(k in low for k in ["figure ", "fig.", "diagram:", "architecture:", "schematic:", "chart:"]):
                snippet = " ".join([l.strip() for l in lines[max(0, i-1):min(len(lines), i+4)]])
                results.append({
                    "modality": ModalityType.DIAGRAM,
                    "title": line.strip()[:60],
                    "content": f"Visual Schematic / Diagram: {snippet}",
                    "structured_data": {"caption": line.strip(), "context": snippet},
                    "page_number": page_number,
                    "image_path": image_path
                })

        return results
