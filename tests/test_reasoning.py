"""
Reasoning & Ingestion Tests
"""

import pytest
from src.reasoning.engine import MultiModalGraphRAGEngine
from src.evaluation.ragas_evaluator import GraphRAGEvaluator
from src.evaluation.synthetic_data import SyntheticDataGenerator


def test_engine_end_to_end(tmp_path):
    engine = MultiModalGraphRAGEngine(mode="local")

    # Create dummy text file
    sample_txt = tmp_path / "sample_test.md"
    sample_txt.write_text("""
# Enterprise Infrastructure Report
Alphabet owns DeepMind and Google Cloud Platform.
DeepMind developed the Gemini 1.5 Pro neural architecture.
Google Cloud Platform Q2 2024 revenue was $10,347 Million with 28.8% growth.
    """, encoding="utf-8")

    summary = engine.ingest_file(str(sample_txt))
    assert summary["num_chunks"] > 0
    assert summary["num_entities"] > 0

    # Query GraphRAG
    resp = engine.query("What did DeepMind develop and who owns it?", strategy="multimodal_graphrag")
    assert resp.answer != ""
    assert len(resp.reasoning_trace) > 0
    assert len(resp.retrieved_contexts) > 0

    # Evaluate
    evaluator = GraphRAGEvaluator()
    metric = evaluator.evaluate_response(
        query="What did DeepMind develop?",
        response=resp,
        ground_truth="DeepMind developed Gemini 1.5 Pro.",
        expected_entities=["DeepMind", "Gemini"]
    )
    assert metric.faithfulness > 0.0
    assert metric.answer_relevance > 0.0
