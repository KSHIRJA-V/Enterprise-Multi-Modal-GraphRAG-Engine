"""
Benchmark Runner: Executes comprehensive comparative evaluations comparing:
1. Standard Vector RAG
2. Hybrid RAG (Vector + BM25)
3. Enterprise Multi-Modal GraphRAG
"""

import sys
import pandas as pd
from typing import List, Dict, Any, Optional
from src.reasoning.engine import MultiModalGraphRAGEngine
from src.evaluation.ragas_evaluator import GraphRAGEvaluator
from src.evaluation.synthetic_data import SyntheticDataGenerator
from config.logging_config import logger, console
from rich.table import Table


class BenchmarkRunner:
    def __init__(self, engine: MultiModalGraphRAGEngine):
        self.engine = engine
        self.evaluator = GraphRAGEvaluator()
        self.synth_gen = SyntheticDataGenerator()
        logger.info("Initialized BenchmarkRunner.")

    def run_benchmark(self, custom_queries: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
        if custom_queries:
            test_cases = custom_queries
        else:
            graph_data = self.engine.get_knowledge_graph_data()
            test_cases = self.synth_gen.generate_eval_dataset(graph_data)

        logger.info(f"=== Starting Benchmark on {len(test_cases)} Test Scenarios ===")

        records = []
        strategies = ["vector_rag", "hybrid_rag", "multimodal_graphrag"]

        for tc in test_cases:
            query = tc["query"]
            gt = tc.get("ground_truth", "")
            expected_ents = tc.get("expected_entities", [])

            for strat in strategies:
                logger.info(f"Evaluating '{strat}' on query: {query[:50]}...")
                resp = self.engine.query(query, strategy=strat)
                eval_res = self.evaluator.evaluate_response(
                    query=query,
                    response=resp,
                    ground_truth=gt,
                    expected_entities=expected_ents
                )

                records.append({
                    "Strategy": strat,
                    "Query": query[:60] + "...",
                    "Faithfulness": eval_res.faithfulness,
                    "Answer Relevance": eval_res.answer_relevance,
                    "Context Precision": eval_res.context_precision,
                    "Context Recall": eval_res.context_recall,
                    "Multi-Hop Acc": eval_res.multi_hop_traversal_accuracy,
                    "Latency (s)": eval_res.latency_seconds
                })

        df = pd.DataFrame(records)
        self._print_summary_table(df)
        return df

    def _print_summary_table(self, df: pd.DataFrame):
        summary = df.groupby("Strategy").agg({
            "Faithfulness": "mean",
            "Answer Relevance": "mean",
            "Context Precision": "mean",
            "Context Recall": "mean",
            "Multi-Hop Acc": "mean",
            "Latency (s)": "mean"
        }).reset_index()

        table = Table(title="[Benchmark Matrix] Multi-Modal GraphRAG vs Baselines", show_header=True, header_style="bold magenta")
        table.add_column("Strategy", style="bold cyan")
        table.add_column("Faithfulness", justify="right")
        table.add_column("Answer Relevance", justify="right")
        table.add_column("Context Precision", justify="right")
        table.add_column("Context Recall", justify="right")
        table.add_column("Multi-Hop Acc", justify="right")
        table.add_column("Avg Latency (s)", justify="right")

        for _, row in summary.iterrows():
            table.add_row(
                str(row["Strategy"]),
                f"{row['Faithfulness']:.3f}",
                f"{row['Answer Relevance']:.3f}",
                f"{row['Context Precision']:.3f}",
                f"{row['Context Recall']:.3f}",
                f"{row['Multi-Hop Acc']:.3f}",
                f"{row['Latency (s)']:.3f}"
            )

        console.print(table)
