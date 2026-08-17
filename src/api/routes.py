"""
FastAPI Routes for Enterprise Multi-Modal GraphRAG
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import shutil
from pathlib import Path
from src.reasoning.engine import MultiModalGraphRAGEngine
from src.evaluation.benchmark_runner import BenchmarkRunner
from config.settings import settings

router = APIRouter()

# Global engine instance
engine = MultiModalGraphRAGEngine()


class QueryRequest(BaseModel):
    query: str
    strategy: Optional[str] = Field(default="multimodal_graphrag", description="multimodal_graphrag, hybrid_rag, or vector_rag")


class QueryResponse(BaseModel):
    query: str
    answer: str
    strategy: str
    retrieved_contexts: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    reasoning_trace: List[Dict[str, Any]]
    graph_nodes_used: List[str]
    confidence_score: float
    execution_time_seconds: float


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "mode": engine.mode,
        "llm_provider": engine.llm_provider,
        "graph_store": engine.graph_store.__class__.__name__,
        "vector_store": engine.vector_store.__class__.__name__
    }


@router.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    temp_dir = settings.DATA_DIR / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / file.filename

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        summary = engine.ingest_file(str(temp_path))
        return {"status": "success", "summary": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
def execute_query(req: QueryRequest):
    try:
        resp = engine.query(req.query, strategy=req.strategy) # type: ignore
        return QueryResponse(
            query=resp.query,
            answer=resp.answer,
            strategy=resp.strategy,
            retrieved_contexts=[r.model_dump() for r in resp.retrieved_contexts],
            citations=[c.model_dump() for c in resp.citations],
            reasoning_trace=[s.model_dump() for s in resp.reasoning_trace],
            graph_nodes_used=resp.graph_nodes_used,
            confidence_score=resp.confidence_score,
            execution_time_seconds=resp.execution_time_seconds
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/graph")
def get_graph():
    data = engine.get_knowledge_graph_data()
    return data.model_dump()


@router.post("/benchmark")
def run_benchmark():
    runner = BenchmarkRunner(engine)
    df = runner.run_benchmark()
    return df.to_dict(orient="records")
