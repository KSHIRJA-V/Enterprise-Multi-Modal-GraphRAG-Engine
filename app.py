"""
Streamlit Web UI: Interactive Multi-Modal GraphRAG Dashboard
Includes Document Ingestion, Interactive Knowledge Graph, Multi-Modal Query Playground, and Evaluation Suite.
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import tempfile
import os
from pathlib import Path
from src.reasoning.engine import MultiModalGraphRAGEngine
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.models.schema import ModalityType
from config.settings import settings

# Page Configuration
st.set_page_config(
    page_title="Enterprise Multi-Modal GraphRAG Engine",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4A00E0, #8E2DE2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-vector { background-color: #2b5876; color: #fff; }
    .badge-graph { background-color: #6a11cb; color: #fff; }
    .badge-table { background-color: #11998e; color: #fff; }
    .badge-diagram { background-color: #f7971e; color: #fff; }
    .card {
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #333;
        background-color: #161b22;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    return MultiModalGraphRAGEngine(mode="local")


engine = get_engine()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/isometric/512/artificial-intelligence.png", width=70)
    st.title("GraphRAG Engine")
    st.markdown("**Enterprise Multi-Modal Knowledge Architecture**")

    st.divider()
    st.subheader(" System Status")
    st.write(f"**Execution Mode:** `{engine.mode.upper()}`")
    st.write(f"**Graph Store:** `{engine.graph_store.__class__.__name__}`")
    st.write(f"**Vector Store:** `{engine.vector_store.__class__.__name__}`")
    st.write(f"**LLM Provider:** `{engine.llm_provider}`")

    st.divider()
    if st.button(" Clear Database Stores", use_container_width=True):
        engine.clear()
        st.success("All stores cleared!")
        st.rerun()

st.markdown('<div class="main-header">Enterprise Multi-Modal GraphRAG Engine</div>', unsafe_allow_html=True)
st.markdown("Unifying **Vision Ingestion**, **Knowledge Graph Traversal (Neo4j)**, **Vector Indexing (Qdrant)**, and **LangGraph Multi-Hop Reasoning**.")

tabs = st.tabs([" Ingestion Studio", " Knowledge Graph", " Multi-Modal Query Playground", "Benchmarks & Evaluation"])

# ==============================================================================
# TAB 1: INGESTION STUDIO
# ==============================================================================
with tabs[0]:
    st.header("Document Ingestion & Multi-Modal Processing")
    st.markdown("Ingest unstructured corporate filings, technical manuals, schematics, and financial tables.")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, PNG, JPG, TXT, MD)",
            type=["pdf", "png", "jpg", "jpeg", "txt", "md"],
            accept_multiple_files=True
        )

        if st.button(" Process & Ingest Uploaded Documents", type="primary", disabled=not uploaded_files):
            progress_bar = st.progress(0)
            status_text = st.empty()

            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                summary = engine.ingest_file(tmp_path)
                os.unlink(tmp_path)
                progress_bar.progress((i + 1) / len(uploaded_files))

            status_text.text("Ingestion Complete!")
            st.success(f"Successfully processed {len(uploaded_files)} document(s)!")

    with col2:
        st.subheader(" Quick Start Sample Data")
        st.markdown("Load pre-configured multi-modal sample report (Alphabet 10-K excerpt with tables and cloud architecture).")
        if st.button(" Load Sample Enterprise Dataset", use_container_width=True):
            sample_file = settings.SAMPLES_DIR / "sample_enterprise_filing.md"
            if not sample_file.exists():
                # Create sample file
                sample_file.parent.mkdir(parents=True, exist_ok=True)
                sample_file.write_text("""
# Alphabet Inc. Enterprise Strategic & Financial Overview 2024

## Corporate Hierarchy and Subsidiaries
Alphabet Inc. is the parent holding company that owns Google LLC, DeepMind Technologies, and Waymo.
Sundar Pichai serves as the Chief Executive Officer of Alphabet and Google.
DeepMind Technologies develops Gemini Ultra and AlphaFold, operating as the core AI research division.
Waymo is Alphabet's autonomous driving division operating commercial robotaxi services in San Francisco and Phoenix.

## Financial Performance by Segment (in Millions of USD)

| Segment | Q1 2024 Revenue | Q2 2024 Revenue | Operating Margin (%) | Growth YoY (%) |
| :--- | :--- | :--- | :--- | :--- |
| Google Search & Other | $46,156 | $48,509 | 38.5% | 14.0% |
| YouTube Advertising | $8,090 | $8,663 | 31.0% | 13.0% |
| Google Cloud Platform (GCP) | $9,574 | $10,347 | 11.2% | 28.8% |
| Other Bets (Waymo, Verily) | $495 | $365 | -120.0% | -26.0% |
| Total Consolidated Revenue | $80,539 | $84,742 | 32.4% | 13.6% |

## Cloud & AI Infrastructure Architecture
Google Cloud Platform integrates Vertex AI with BigQuery and Cloud Spanner to deliver enterprise generative AI solutions.
Vertex AI depends on custom Google TPU v5p and NVIDIA H100 GPU clusters hosted across 40 global cloud regions.
DeepMind develops Gemini models which are served directly through Vertex AI APIs to enterprise customers.
                """, encoding="utf-8")

            summary = engine.ingest_file(str(sample_file))
            st.success(f"Sample dataset loaded: {summary['num_chunks']} chunks, {summary['num_entities']} entities, {summary['num_relations']} relations!")
            st.rerun()

    st.divider()
    graph_data = engine.get_knowledge_graph_data()
    docs = engine.doc_store.get_all_documents()

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Ingested Documents", len(docs))
    col_m2.metric("Total Chunks", len(engine.doc_store.chunks))
    col_m3.metric("Extracted Entities", len(graph_data.nodes))
    col_m4.metric("Knowledge Graph Edges", len(graph_data.edges))

# ==============================================================================
# TAB 2: KNOWLEDGE GRAPH
# ==============================================================================
with tabs[1]:
    st.header("Interactive Knowledge Graph Explorer")
    st.markdown("Explore extracted entities, multi-hop relationship chains, and cross-document links.")

    graph_data = engine.get_knowledge_graph_data()
    if not graph_data.nodes:
        st.info("No knowledge graph data yet. Please ingest documents in the Ingestion Studio tab.")
    else:
        col_g1, col_g2 = st.columns([3, 1])

        with col_g2:
            st.subheader("Filter & Inspect")
            all_types = list(set([n.get("type", "CONCEPT") for n in graph_data.nodes]))
            selected_types = st.multiselect("Filter by Entity Type", options=all_types, default=all_types)

            search_entity = st.text_input(" Search Entity Node")

            # Entity details
            all_node_names = [n["id"] for n in graph_data.nodes]
            inspect_node = st.selectbox("Inspect Node Details", options=all_node_names)
            if inspect_node:
                ent_obj = engine.graph_store.get_entity(inspect_node)
                if ent_obj:
                    st.write(f"**Name:** {ent_obj.name}")
                    st.write(f"**Type:** `{ent_obj.entity_type}`")
                    st.write(f"**Description:** {ent_obj.description}")
                    st.write(f"**Connected Chunks:** {len(ent_obj.chunk_ids)}")

        with col_g1:
            html_path = "temp_kg_view.html"
            engine.export_pyvis_html(html_path)
            if os.path.exists(html_path):
                with open(html_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                components.html(html_content, height=650, scrolling=True)

# ==============================================================================
# TAB 3: QUERY PLAYGROUND
# ==============================================================================
with tabs[2]:
    st.header("Multi-Modal Query & Reasoning Playground")
    st.markdown("Ask complex multi-hop, tabular, or diagrammatic questions with traceable citations.")

    col_q1, col_q2 = st.columns([3, 1])

    with col_q2:
        st.subheader(" Query Configuration")
        strategy = st.radio(
            "Retrieval Strategy",
            options=["multimodal_graphrag", "hybrid_rag", "vector_rag"],
            format_func=lambda x: {
                "multimodal_graphrag": " Multi-Modal GraphRAG (Full)",
                "hybrid_rag": " Hybrid RAG (Vector + BM25)",
                "vector_rag": " Standard Vector RAG"
            }[x]
        )

        preset_queries = [
            "What subsidiaries does Alphabet own, and which AI model is developed by DeepMind?",
            "What was Google Cloud Platform's Q2 2024 revenue and how does it compare to its Q1 revenue?",
            "How does Vertex AI integrate with TPU clusters and Gemini models?",
            "Who is the CEO of Alphabet and what autonomous division operates in Phoenix?"
        ]
        selected_preset = st.selectbox("Preset Multi-Hop Questions", ["(Custom Query)"] + preset_queries)

    with col_q1:
        default_q = selected_preset if selected_preset != "(Custom Query)" else "What subsidiaries does Alphabet own, and which AI model is developed by DeepMind?"
        user_query = st.text_area("Enter your question:", value=default_q, height=90)

        if st.button(" Execute Query", type="primary"):
            with st.spinner("Executing LangGraph Multi-Hop Reasoning..."):
                response = engine.query(user_query, strategy=strategy)

            st.markdown("### Synthesized Answer")
            st.markdown(response.answer)

            col_res1, col_res2, col_res3 = st.columns(3)
            col_res1.metric("Execution Latency", f"{response.execution_time_seconds:.2f}s")
            col_res2.metric("Confidence Score", f"{response.confidence_score * 100:.1f}%")
            col_res3.metric("Citations Grounded", len(response.citations))

            st.divider()

            # Detailed Expanders
            exp_trace, exp_ctx, exp_graph = st.tabs([" LangGraph Agent Trace", " Retrieved Multi-Modal Evidence", " Traversed Graph Paths"])

            with exp_trace:
                st.subheader("Step-by-Step LangGraph Agent Trajectory")
                for step in response.reasoning_trace:
                    st.markdown(f"**Step {step.step_number}: `{step.node_name}`**")
                    st.write(f"- *Thought:* {step.thought}")
                    st.write(f"- *Action:* {step.action}")
                    st.write(f"- *Observation:* `{step.observation}`")
                    st.divider()

            with exp_ctx:
                st.subheader(f"Retrieved Evidence Chunks ({len(response.retrieved_contexts)})")
                for i, ctx in enumerate(response.retrieved_contexts):
                    with st.expander(f"Context [{i+1}] - Modality: {ctx.modality.value.upper()} | Score: {ctx.score:.3f} | Source: {ctx.source.value}"):
                        st.markdown(ctx.content)
                        if ctx.image_path and os.path.exists(ctx.image_path):
                            st.image(ctx.image_path, width=300)

            with exp_graph:
                st.subheader("Knowledge Graph Entities & Relationships Traversed")
                st.write(f"**Nodes Explored:** {', '.join(response.graph_nodes_used)}")
                if response.graph_edges_used:
                    st.write(f"**Edges Traversed:** {', '.join(response.graph_edges_used)}")
                else:
                    st.info("Direct semantic match without multi-hop expansion.")

# ==============================================================================
# TAB 4: BENCHMARKS & EVALUATION
# ==============================================================================
with tabs[3]:
    st.header("Ragas & DeepEval Benchmarking Suite")
    st.markdown("Head-to-head empirical comparison of **Vector RAG** vs **Hybrid RAG** vs **Enterprise Multi-Modal GraphRAG**.")

    if st.button(" Run Comparative Benchmark Matrix", type="primary"):
        with st.spinner("Running benchmark across all strategies..."):
            runner = BenchmarkRunner(engine)
            df_results = runner.run_benchmark()
            st.session_state["benchmark_df"] = df_results
            st.success("Benchmark completed successfully!")

    if "benchmark_df" in st.session_state:
        df = st.session_state["benchmark_df"]
        st.subheader("Detailed Evaluation Runs")
        st.dataframe(df, use_container_width=True)

        st.subheader("Strategy Performance Aggregates")
        summary_df = df.groupby("Strategy").agg({
            "Faithfulness": "mean",
            "Answer Relevance": "mean",
            "Context Precision": "mean",
            "Context Recall": "mean",
            "Multi-Hop Acc": "mean",
            "Latency (s)": "mean"
        }).reset_index()

        st.dataframe(summary_df, use_container_width=True)

        st.bar_chart(
            data=summary_df.set_index("Strategy")[["Faithfulness", "Answer Relevance", "Context Precision", "Multi-Hop Acc"]]
        )
