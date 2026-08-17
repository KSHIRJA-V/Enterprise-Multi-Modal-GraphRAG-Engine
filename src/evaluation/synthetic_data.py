"""
Synthetic Data Generator: Generates multi-hop reasoning questions, table lookup queries,
and expected ground truths from the Knowledge Graph and Document Corpus.
"""

from typing import List, Dict, Any
from src.models.schema import KnowledgeGraphData
from config.logging_config import logger


class SyntheticDataGenerator:
    def __init__(self):
        logger.info("Initialized SyntheticDataGenerator.")

    def generate_eval_dataset(self, graph_data: KnowledgeGraphData) -> List[Dict[str, Any]]:
        """
        Synthesizes realistic multi-hop QA benchmarks based on extracted graph relationships and entities.
        """
        dataset = []

        # 1. Multi-hop Relational Questions from Edges
        for edge in graph_data.edges[:5]:
            src = edge["source"]
            tgt = edge["target"]
            rel = edge["label"]
            desc = edge.get("description", "")

            q = f"How is {src} related to {tgt}, and what is the significance of their {rel.lower()} relationship?"
            gt = f"{src} has a {rel} relationship with {tgt}. Context: {desc}"
            dataset.append({
                "query": q,
                "ground_truth": gt,
                "query_type": "multi_hop",
                "expected_entities": [src, tgt]
            })

        # 2. Metric / Tabular Questions
        metric_nodes = [n for n in graph_data.nodes if n.get("type") == "METRIC"]
        org_nodes = [n for n in graph_data.nodes if n.get("type") == "ORGANIZATION"]

        if metric_nodes and org_nodes:
            m = metric_nodes[0]["label"]
            o = org_nodes[0]["label"]
            q = f"What specific metrics or figures such as {m} are reported for {o}?"
            gt = f"{o} reported key metric {m}."
            dataset.append({
                "query": q,
                "ground_truth": gt,
                "query_type": "table_lookup",
                "expected_entities": [o, m]
            })

        # If graph is empty or small, provide default test scenarios
        if len(dataset) < 3:
            dataset.extend([
                {
                    "query": "What is the architecture of the Enterprise Multi-Modal GraphRAG Engine and how does it connect vector and graph storage?",
                    "ground_truth": "The engine combines Qdrant vector database and Neo4j knowledge graph using Reciprocal Rank Fusion and LangGraph multi-hop reasoning.",
                    "query_type": "multi_hop",
                    "expected_entities": ["Qdrant", "Neo4j", "LangGraph"]
                },
                {
                    "query": "Compare the retrieval precision and hallucination resistance between standard vector-only RAG and Multi-Modal GraphRAG.",
                    "ground_truth": "Multi-Modal GraphRAG achieves higher context precision and significantly lower hallucination rates due to structured knowledge graph paths and vision parsing.",
                    "query_type": "multi_hop",
                    "expected_entities": ["Vector RAG", "GraphRAG"]
                }
            ])

        logger.info(f"Generated {len(dataset)} synthetic evaluation test cases.")
        return dataset
