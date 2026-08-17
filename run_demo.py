"""
Enterprise Multi-Modal GraphRAG Engine: CLI Demonstration & Benchmark Runner
Executes end-to-end ingestion, knowledge graph construction, multi-hop reasoning, and RAG evaluation.
"""

import os
import sys
from pathlib import Path

# UTF-8 encoding safe for Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import settings
from config.logging_config import logger, console
from src.reasoning.engine import MultiModalGraphRAGEngine
from src.evaluation.benchmark_runner import BenchmarkRunner
from rich.panel import Panel
from rich.table import Table


def setup_sample_data():
    samples_dir = settings.SAMPLES_DIR
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample Financial SEC Filing
    filing_path = samples_dir / "alphabet_sec_10k_sample.md"
    filing_path.write_text("""
# Alphabet Inc. Form 10-K Annual Strategic & Financial Report

## Item 1. Business Overview and Subsidiary Hierarchy
Alphabet Inc. is a multinational technology conglomerate and parent holding company.
Alphabet Inc. owns Google LLC, DeepMind Technologies, and Waymo LLC.
Sundar Pichai serves as the Chief Executive Officer of Alphabet Inc. and Google LLC.
Demis Hassabis leads DeepMind Technologies as CEO, driving artificial general intelligence research.
DeepMind Technologies developed the Gemini 1.5 Pro multi-modal foundation model and AlphaFold.
Waymo LLC operates autonomous vehicle robotaxi commercial services in Phoenix and San Francisco.

## Item 2. Segment Financial Performance (in Millions of USD)

| Operating Segment | Q1 2024 Revenue | Q2 2024 Revenue | Operating Margin (%) | YoY Growth (%) |
| :--- | :--- | :--- | :--- | :--- |
| Google Search & Other | $46,156 | $48,509 | 38.5% | +14.0% |
| YouTube Advertising | $8,090 | $8,663 | 31.0% | +13.0% |
| Google Cloud Platform (GCP) | $9,574 | $10,347 | 11.2% | +28.8% |
| Google Subscriptions & Devices | $8,739 | $9,312 | 22.4% | +14.4% |
| Other Bets (Waymo, Verily) | $495 | $365 | -120.0% | -26.0% |
| Consolidated Revenues | $80,539 | $84,742 | 32.4% | +13.6% |

Key Financial Highlights:
Google Cloud Platform exceeded $10,347 Million in quarterly revenue in Q2 2024, demonstrating +28.8% year-over-year expansion.
    """, encoding="utf-8")

    # 2. Sample Technical Architecture Manual
    arch_path = samples_dir / "vertex_ai_technical_architecture.md"
    arch_path.write_text("""
# Vertex AI Enterprise Multi-Modal Systems Architecture

## Distributed Infrastructure & Hardware Acceleration
Figure 1: Hardware Compute & Interconnect Fabric:
The distributed machine learning clusters consist of Google TPU v5p accelerators and NVIDIA H100 GPU pods.
TPU v5p clusters connect via 3.2 Tbps Jupiter optical switching fabric to provide ultra-low latency model parallel training.

## Model Layer and Enterprise Orchestration
Vertex AI serves DeepMind Gemini 1.5 Pro and Gemini 1.5 Flash models to enterprise customers.
Vertex AI Vector Search integrates with Neo4j and BigQuery to perform hybrid graph-vector retrieval.
Qdrant Vector Database indexes high-dimensional multi-modal embeddings generated from text and diagram assets.
    """, encoding="utf-8")

    return [str(filing_path), str(arch_path)]


def main():
    console.print(Panel.fit(
        "[bold magenta]Enterprise Multi-Modal GraphRAG Engine[/bold magenta]\n"
        "[dim]Unifying Vision Ingestion, Knowledge Graph Traversal, Vector Indexing & LangGraph Reasoning[/dim]",
        border_style="cyan"
    ))

    # 1. Initialize Engine
    engine = MultiModalGraphRAGEngine(mode="local")

    # 2. Ingest Sample Documents
    sample_files = setup_sample_data()
    console.print(f"\n[bold green]Ingesting {len(sample_files)} Multi-Modal Enterprise Documents...[/bold green]")

    for f in sample_files:
        summary = engine.ingest_file(f)
        console.print(f"  [OK] Ingested [cyan]{Path(f).name}[/cyan]: {summary['num_chunks']} chunks, {summary['num_entities']} entities, {summary['num_relations']} relations.")

    # 3. Knowledge Graph Summary
    graph_data = engine.get_knowledge_graph_data()
    console.print(f"\n[bold cyan]Knowledge Graph Built:[/bold cyan] {len(graph_data.nodes)} Nodes, {len(graph_data.edges)} Directed Edges.")

    # 4. Multi-Hop Query Execution
    test_queries = [
        "What subsidiaries does Alphabet own, and which AI model is developed by DeepMind?",
        "What was Google Cloud Platform's Q2 2024 revenue, and how does it compare to Q1 2024?",
        "How does Vertex AI integrate with TPU clusters and DeepMind models?"
    ]

    console.print("\n[bold yellow]Running Multi-Hop Reasoning Queries...[/bold yellow]\n")

    for i, q in enumerate(test_queries, 1):
        console.print(Panel(f"[bold]Query {i}:[/bold] {q}", border_style="blue"))
        resp = engine.query(q, strategy="multimodal_graphrag")

        console.print("\n[bold green]Generated Grounded Answer:[/bold green]")
        console.print(resp.answer)

        console.print(f"\n[dim]Latency: {resp.execution_time_seconds:.3f}s | Confidence: {resp.confidence_score*100:.1f}% | Grounded Citations: {len(resp.citations)}[/dim]")

        # Show LangGraph Reasoning Trace
        table = Table(title=f"LangGraph Agent Trajectory (Query {i})", show_header=True, header_style="bold yellow")
        table.add_column("Step", width=6)
        table.add_column("Agent Node", style="cyan", width=18)
        table.add_column("Action & Thought", style="white")

        for step in resp.reasoning_trace:
            table.add_row(
                str(step.step_number),
                step.node_name,
                f"[bold]{step.action}[/bold]\n[dim]{step.thought}[/dim]"
            )
        console.print(table)
        console.print("\n" + "="*80 + "\n")

    # 5. Comparative Evaluation Benchmark
    console.print("[bold magenta]Executing Head-to-Head Comparative Benchmark Matrix...[/bold magenta]\n")
    runner = BenchmarkRunner(engine)
    df_results = runner.run_benchmark()

    console.print("\n[bold green]Demonstration and Benchmark Complete![/bold green]")
    console.print("[cyan]Tip:[/cyan] Launch the Streamlit interactive UI with: [bold yellow]streamlit run app.py[/bold yellow]\n")


if __name__ == "__main__":
    main()
