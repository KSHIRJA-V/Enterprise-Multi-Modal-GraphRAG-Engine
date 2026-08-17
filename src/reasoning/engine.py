"""
MultiModalGraphRAGEngine: Top-level unified facade for Ingestion, Storage, Hybrid Retrieval,
Multi-Hop Reasoning, and Interactive Graph Visualization.
"""

from typing import List, Dict, Any, Optional, Literal
from pathlib import Path
from src.models.schema import GraphRAGResponse, Document, KnowledgeGraphData, ModalityType, RetrievalResult, RetrievalSource
from src.storage.graph_store import BaseGraphStore, NetworkXGraphStore, Neo4jGraphStore
from src.storage.vector_store import BaseVectorStore, InMemoryVectorStore, QdrantVectorStore, FastEmbedEmbedding
from src.storage.bm25_store import BM25Store
from src.storage.doc_store import DocumentStore
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import ReRanker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reasoning.graph_workflow import GraphRAGWorkflow
from config.logging_config import logger
from config.settings import settings


class MultiModalGraphRAGEngine:
    def __init__(
        self,
        mode: Optional[Literal["production", "local"]] = None,
        llm_provider: Optional[str] = None,
        embedding_model: Optional[Any] = None
    ):
        self.mode = mode or settings.EXECUTION_MODE
        self.llm_provider = llm_provider or settings.LLM_PROVIDER
        logger.info(f"=== Initializing Enterprise Multi-Modal GraphRAG Engine (Mode: {self.mode}) ===")

        # 1. Initialize Storage Layer
        self.doc_store = DocumentStore()
        self.bm25_store = BM25Store()

        self.embedding_engine = FastEmbedEmbedding(model_name=settings.EMBEDDING_MODEL)

        if self.mode == "production":
            self.graph_store: BaseGraphStore = Neo4jGraphStore(
                uri=settings.NEO4J_URI,
                username=settings.NEO4J_USERNAME,
                password=settings.NEO4J_PASSWORD,
                database=settings.NEO4J_DATABASE
            )
            self.vector_store: BaseVectorStore = QdrantVectorStore(
                url=settings.QDRANT_URL,
                collection_name=settings.QDRANT_COLLECTION_NAME,
                dimension=settings.EMBEDDING_DIMENSION,
                api_key=settings.QDRANT_API_KEY,
                embedding_model=self.embedding_engine
            )
        else:
            self.graph_store = NetworkXGraphStore()
            self.vector_store = InMemoryVectorStore(embedding_model=self.embedding_engine)

        # 2. Ingestion Pipeline
        self.ingestion_pipeline = IngestionPipeline(
            graph_store=self.graph_store,
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            doc_store=self.doc_store
        )

        # 3. Retrieval Components
        self.vector_retriever = VectorRetriever(self.vector_store, self.embedding_engine)
        self.bm25_retriever = BM25Retriever(self.bm25_store)
        self.graph_retriever = GraphRetriever(self.graph_store, self.doc_store)
        self.reranker = ReRanker()

        self.hybrid_retriever = HybridRetriever(
            vector_retriever=self.vector_retriever,
            bm25_retriever=self.bm25_retriever,
            graph_retriever=self.graph_retriever,
            reranker=self.reranker
        )

        # 4. LangGraph Reasoning Workflow
        self.workflow = GraphRAGWorkflow(
            hybrid_retriever=self.hybrid_retriever,
            graph_store=self.graph_store,
            doc_store=self.doc_store,
            llm_provider=self.llm_provider
        )

        logger.info("MultiModalGraphRAGEngine initialization complete.")

    def ingest_file(self, file_path: str) -> Dict[str, Any]:
        """Ingests a document (PDF, image, text) into Vector, Graph, and BM25 stores."""
        return self.ingestion_pipeline.ingest_file(file_path)

    def query(
        self,
        query_text: str,
        strategy: Literal["multimodal_graphrag", "hybrid_rag", "vector_rag"] = "multimodal_graphrag"
    ) -> GraphRAGResponse:
        """
        Executes query against selected RAG strategy:
        - "multimodal_graphrag": Full GraphRAG + LangGraph Multi-Hop reasoning
        - "hybrid_rag": Vector + BM25 without graph traversal
        - "vector_rag": Vector similarity search only
        """
        logger.info(f"Querying with strategy '{strategy}': '{query_text}'")

        if strategy == "multimodal_graphrag":
            resp = self.workflow.execute(query_text)
            resp.strategy = "multimodal_graphrag"
            return resp

        elif strategy == "hybrid_rag":
            results = self.hybrid_retriever.retrieve(
                query=query_text,
                top_k=settings.FINAL_TOP_K,
                enable_graph=False,
                enable_bm25=True,
                enable_vector=True
            )
            ans = self._format_baseline_answer(query_text, results, strategy_name="Hybrid RAG (Vector + BM25)")
            return GraphRAGResponse(
                query=query_text,
                answer=ans,
                retrieved_contexts=results,
                strategy="hybrid_rag"
            )

        else: # vector_rag
            results = self.vector_retriever.retrieve(query_text, top_k=settings.FINAL_TOP_K)
            ans = self._format_baseline_answer(query_text, results, strategy_name="Standard Vector RAG")
            return GraphRAGResponse(
                query=query_text,
                answer=ans,
                retrieved_contexts=results,
                strategy="vector_rag"
            )

    def _format_baseline_answer(self, query: str, results: List[RetrievalResult], strategy_name: str) -> str:
        if not results:
            return f"[{strategy_name}]: No relevant context chunks found for '{query}'."
        snippets = "\n\n".join([f"- [{r.modality.value.upper()}] (Score: {r.score:.3f}): {r.content[:200]}..." for r in results[:3]])
        return f"### Response via {strategy_name}\n\n**Top Retrieved Evidence:**\n{snippets}"

    def get_knowledge_graph_data(self) -> KnowledgeGraphData:
        """Returns nodes and edges of the populated Knowledge Graph."""
        return self.graph_store.get_all_graph_data()

    def export_pyvis_html(self, output_path: str = "knowledge_graph.html") -> str:
        """Generates an interactive 2D/3D physics-based HTML visualization of the Knowledge Graph."""
        from pyvis.network import Network
        data = self.get_knowledge_graph_data()

        net = Network(height="750px", width="100%", bgcolor="#1a1a2e", font_color="white", directed=True)
        net.force_atlas_2based()

        # Color mapping for entity types
        color_map = {
            "ORGANIZATION": "#FF6B6B",
            "PRODUCT": "#4ECDC4",
            "TECHNOLOGY": "#45B7D1",
            "METRIC": "#FFE66D",
            "PERSON": "#FFA07A",
            "CONCEPT": "#A8DADC",
            "LOCATION": "#98D8C8"
        }

        for n in data.nodes:
            n_type = n.get("type", "CONCEPT")
            color = color_map.get(n_type, "#97C2FC")
            title_text = f"<b>{n['id']}</b><br>Type: {n_type}<br>{n.get('description', '')}"
            net.add_node(
                n["id"],
                label=n["label"],
                title=title_text,
                color=color,
                size=22 if n_type in ["ORGANIZATION", "PRODUCT"] else 16
            )

        for e in data.edges:
            net.add_edge(
                e["source"],
                e["target"],
                label=e.get("label", "RELATED_TO"),
                title=e.get("description", ""),
                color="#848484",
                arrows="to"
            )

        net.save_graph(output_path)
        logger.info(f"Saved interactive Knowledge Graph to {output_path}")
        return output_path

    def clear(self):
        """Resets all stores."""
        self.graph_store.clear()
        self.vector_store.clear()
        self.bm25_store.clear()
        self.doc_store.clear()
        logger.info("Cleared all database stores in engine.")
