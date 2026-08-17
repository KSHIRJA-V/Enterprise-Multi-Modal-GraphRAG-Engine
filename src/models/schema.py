"""
Core Domain Schemas and Data Models for Multi-Modal GraphRAG
"""

from enum import Enum
from typing import List, Dict, Any, Optional, Set
from pydantic import BaseModel, Field
import uuid
import time


class ModalityType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    DIAGRAM = "diagram"
    IMAGE = "image"
    HYBRID = "hybrid"


class RetrievalSource(str, Enum):
    VECTOR = "vector"
    BM25 = "bm25"
    GRAPH_NEIGHBORHOOD = "graph_neighborhood"
    GRAPH_PATH = "graph_path"
    TABLE_LOOKUP = "table_lookup"
    RRF_FUSED = "rrf_fused"


class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    file_path: Optional[str] = None
    file_type: str = "pdf"
    num_pages: int = 1
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class DocumentChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    content: str
    modality: ModalityType = ModalityType.TEXT
    page_number: int = 1
    bounding_box: Optional[List[float]] = None # [x0, y0, x1, y1]
    image_path: Optional[str] = None # Path to rendered diagram/table crop if applicable
    structured_data: Optional[Dict[str, Any]] = None # Table JSON / markdown representations
    entity_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None


class Entity(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    entity_type: str = "CONCEPT" # ORGANIZATION, METRIC, PRODUCT, PERSON, CONCEPT, TECHNOLOGY, LOCATION
    description: Optional[str] = ""
    aliases: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    properties: Dict[str, Any] = Field(default_factory=dict)


class Relation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_name: str
    target_name: str
    source_id: Optional[str] = None
    target_id: Optional[str] = None
    relation_type: str # e.g., OWNS, OPERATES_IN, MEASURES, DEPENDS_ON, AFFECTS, REPORTED_IN, HAS_COMPONENT
    description: Optional[str] = ""
    chunk_ids: List[str] = Field(default_factory=list)
    weight: float = 1.0
    properties: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeGraphData(BaseModel):
    nodes: List[Dict[str, Any]] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)
    summary_stats: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    chunk_id: str
    content: str
    modality: ModalityType = ModalityType.TEXT
    score: float
    source: RetrievalSource
    doc_id: Optional[str] = None
    page_number: Optional[int] = 1
    image_path: Optional[str] = None
    entities_involved: List[str] = Field(default_factory=list)
    graph_path: Optional[List[str]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    citation_id: int
    source_chunk_id: str
    page_number: int
    modality: ModalityType
    snippet: str


class ReasoningStep(BaseModel):
    step_number: int
    node_name: str
    thought: str
    action: str
    observation: str
    entities_explored: List[str] = Field(default_factory=list)


class GraphRAGResponse(BaseModel):
    query: str
    answer: str
    retrieved_contexts: List[RetrievalResult] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    reasoning_trace: List[ReasoningStep] = Field(default_factory=list)
    graph_nodes_used: List[str] = Field(default_factory=list)
    graph_edges_used: List[str] = Field(default_factory=list)
    confidence_score: float = 1.0
    faithfulness_score: Optional[float] = None
    execution_time_seconds: float = 0.0
    strategy: str = "multimodal_graphrag"


class EvaluationMetricResult(BaseModel):
    query: str
    ground_truth: Optional[str] = None
    generated_answer: str
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    multi_hop_traversal_accuracy: float = 0.0
    latency_seconds: float = 0.0
    retrieval_strategy: str = "multimodal_graphrag"
