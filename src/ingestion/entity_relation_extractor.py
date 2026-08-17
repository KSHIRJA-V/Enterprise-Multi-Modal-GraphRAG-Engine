"""
Entity & Relation Extractor: Structured LLM-driven Named Entity Recognition and Knowledge Graph Triplet extraction.
Includes entity disambiguation, deduplication, and schema validation.
"""

import json
import re
from typing import List, Tuple, Dict, Any, Optional
from src.models.schema import Entity, Relation, DocumentChunk
from config.logging_config import logger
from config.settings import settings


EXTRACTION_PROMPT = """
You are an expert Knowledge Graph architect.
Extract all salient entities and their directional relationships from the provided document chunk.

Entity Types:
- ORGANIZATION (companies, divisions, institutions)
- PRODUCT (hardware, software, services)
- TECHNOLOGY (algorithms, protocols, frameworks, architectures)
- METRIC (revenue, latency, accuracy, percentages, numbers)
- PERSON (executives, researchers, authors)
- LOCATION (countries, cities, regions)
- CONCEPT (key principles, methodologies, processes)

Relation Types:
- OWNS, PRODUCES, OPERATES_IN, MEASURES, DEPENDS_ON, INTEGRATES_WITH, REPORTED_IN, INCREASES, DECREASES, PART_OF

Return a JSON object:
{
  "entities": [
    {"name": "Entity Name", "type": "ORGANIZATION|PRODUCT|...", "description": "Brief context"}
  ],
  "relations": [
    {"source": "Entity A", "target": "Entity B", "type": "RELATION_TYPE", "description": "Why they relate"}
  ]
}

Document Chunk:
\"\"\"{chunk_content}\"\"\"
"""


class EntityRelationExtractor:
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider or settings.LLM_PROVIDER
        logger.info(f"Initialized EntityRelationExtractor (provider: {self.provider})")

    def extract_from_chunks(
        self,
        chunks: List[DocumentChunk]
    ) -> Tuple[List[Entity], List[Relation]]:
        """
        Extracts entities and relations across a batch of chunks, deduplicating nodes and assigning chunk IDs.
        """
        all_entities_map: Dict[str, Entity] = {} # normalized_name -> Entity
        all_relations: List[Relation] = []

        for chunk in chunks:
            raw_entities, raw_relations = self._extract_from_single_chunk(chunk.content)

            chunk_entity_ids = []
            for ent_dict in raw_entities:
                name = ent_dict.get("name", "").strip()
                if not name or len(name) < 2:
                    continue

                norm = name.lower()
                ent_type = ent_dict.get("type", "CONCEPT").upper()
                desc = ent_dict.get("description", "")

                if norm in all_entities_map:
                    ent = all_entities_map[norm]
                    if chunk.chunk_id not in ent.chunk_ids:
                        ent.chunk_ids.append(chunk.chunk_id)
                    if desc and len(desc) > len(ent.description or ""):
                        ent.description = desc
                else:
                    ent = Entity(
                        name=name,
                        entity_type=ent_type,
                        description=desc,
                        chunk_ids=[chunk.chunk_id]
                    )
                    all_entities_map[norm] = ent

                chunk_entity_ids.append(all_entities_map[norm].id)

            chunk.entity_ids = list(set(chunk_entity_ids))

            for rel_dict in raw_relations:
                src = rel_dict.get("source", "").strip()
                tgt = rel_dict.get("target", "").strip()
                rel_type = rel_dict.get("type", "RELATED_TO").strip().upper().replace(" ", "_")
                desc = rel_dict.get("description", "")

                if src and tgt and src.lower() != tgt.lower():
                    # Ensure source and target are in entity map
                    if src.lower() not in all_entities_map:
                        all_entities_map[src.lower()] = Entity(name=src, entity_type="CONCEPT", chunk_ids=[chunk.chunk_id])
                    if tgt.lower() not in all_entities_map:
                        all_entities_map[tgt.lower()] = Entity(name=tgt, entity_type="CONCEPT", chunk_ids=[chunk.chunk_id])

                    rel = Relation(
                        source_name=src,
                        target_name=tgt,
                        source_id=all_entities_map[src.lower()].id,
                        target_id=all_entities_map[tgt.lower()].id,
                        relation_type=rel_type,
                        description=desc,
                        chunk_ids=[chunk.chunk_id]
                    )
                    all_relations.append(rel)

        entities_list = list(all_entities_map.values())
        logger.info(f"Extracted {len(entities_list)} unique entities and {len(all_relations)} relations from {len(chunks)} chunks.")
        return entities_list, all_relations

    def _extract_from_single_chunk(self, content: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if self.provider == "openai" and settings.OPENAI_API_KEY:
            return self._extract_with_openai(content)
        elif self.provider == "gemini" and settings.GEMINI_API_KEY:
            return self._extract_with_gemini(content)
        else:
            return self._heuristic_extractor(content)

    def _extract_with_openai(self, content: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            prompt = EXTRACTION_PROMPT.format(chunk_content=content)
            response = client.chat.completions.create(
                model=settings.LLM_MODEL or "gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            data = json.loads(response.choices[0].message.content)
            return data.get("entities", []), data.get("relations", [])
        except Exception as e:
            logger.warning(f"OpenAI entity extraction failed ({e}), using heuristic fallback.")
            return self._heuristic_extractor(content)

    def _extract_with_gemini(self, content: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        try:
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-1.5-flash")
            prompt = EXTRACTION_PROMPT.format(chunk_content=content)
            response = model.generate_content(prompt)
            text = response.text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            data = json.loads(text)
            return data.get("entities", []), data.get("relations", [])
        except Exception as e:
            logger.warning(f"Gemini entity extraction failed ({e}), using heuristic fallback.")
            return self._heuristic_extractor(content)

    def _heuristic_extractor(self, content: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Intelligent rule-based entity and relation extraction for zero-cost / offline execution.
        Recognizes capitalized named entities, numerical/financial metrics, percentages, and relational verbs.
        """
        entities = []
        relations = []

        # 1. Extract Metrics & Financials (e.g., $1.2B, 95.4%, 120ms, $45.2 Million)
        metric_matches = re.findall(r'(\$[\d\.]+\s*(?:billion|million|trillion|B|M|k)?|\b\d+(?:\.\d+)?%|\b\d+\s*(?:ms|seconds|GB|TB|users|QPS)\b)', content, re.IGNORECASE)
        for m in set(metric_matches):
            entities.append({
                "name": m.strip(),
                "type": "METRIC",
                "description": f"Metric extracted: {m.strip()}"
            })

        # 2. Extract Capitalized Entities (Multi-word capitalized phrases)
        cap_matches = re.findall(r'\b[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*\b', content)
        stopwords = {"The", "This", "That", "These", "Those", "In", "On", "At", "By", "For", "With", "About", "Against", "Between", "Into", "Through", "During", "Before", "After", "Above", "Below", "To", "From", "Up", "Down", "Table", "Figure", "Page", "Section", "Chapter"}
        
        found_names = set()
        for name in cap_matches:
            name_clean = name.strip()
            if len(name_clean) > 2 and name_clean not in stopwords and not name_clean.isdigit():
                found_names.add(name_clean)
                ent_type = "ORGANIZATION" if any(k in name_clean.lower() for k in ["corp", "inc", "ltd", "google", "meta", "apple", "amazon", "microsoft", "nvidia", "qdrant", "neo4j"]) else "CONCEPT"
                entities.append({
                    "name": name_clean,
                    "type": ent_type,
                    "description": f"Entity '{name_clean}' identified in document."
                })

        # 3. Extract Relational links between discovered entities
        names_list = list(found_names)
        for i in range(len(names_list)):
            for j in range(i + 1, min(len(names_list), i + 4)):
                e1 = names_list[i]
                e2 = names_list[j]
                # Check co-occurrence in sentences
                for sent in content.split("."):
                    if e1 in sent and e2 in sent:
                        # Determine relationship verb
                        rel_type = "RELATED_TO"
                        sent_low = sent.lower()
                        if "acquired" in sent_low or "owns" in sent_low:
                            rel_type = "OWNS"
                        elif "produced" in sent_low or "developed" in sent_low or "launches" in sent_low:
                            rel_type = "PRODUCES"
                        elif "reported" in sent_low or "revenue" in sent_low:
                            rel_type = "REPORTED_IN"
                        elif "increased" in sent_low or "grew" in sent_low:
                            rel_type = "INCREASES"
                        elif "depends" in sent_low or "built on" in sent_low or "uses" in sent_low:
                            rel_type = "DEPENDS_ON"
                        elif "integrates" in sent_low or "connects" in sent_low:
                            rel_type = "INTEGRATES_WITH"

                        relations.append({
                            "source": e1,
                            "target": e2,
                            "type": rel_type,
                            "description": sent.strip()[:150]
                        })
                        break

        # Link metrics to nearby entities
        for m in metric_matches[:5]:
            if names_list:
                relations.append({
                    "source": names_list[0],
                    "target": m.strip(),
                    "type": "MEASURES",
                    "description": f"{names_list[0]} associated metric {m.strip()}"
                })

        return entities, relations
