"""
LangGraph State Schema for Multi-Modal GraphRAG
"""

from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict
from src.models.schema import RetrievalResult, Citation, ReasoningStep, ModalityType


class GraphRAGState(TypedDict):
    query: str
    query_type: str # 'factoid', 'multi_hop', 'table_lookup', 'global_summary'
    extracted_entities: List[str]
    sub_questions: List[str]
    retrieved_results: List[RetrievalResult]
    graph_context: List[str]
    graph_nodes_used: List[str]
    graph_edges_used: List[str]
    reasoning_steps: List[ReasoningStep]
    synthesized_answer: str
    citations: List[Citation]
    is_grounded: bool
    confidence_score: float
    iteration_count: int
