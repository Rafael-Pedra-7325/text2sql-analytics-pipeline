"""FastAPI server exposing the Text-to-SQL pipeline, SQL sandbox, schema explorer, and benchmark API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.benchmark import BenchmarkRunner
from app.database import get_database_summary, init_and_seed_db, resolve_db_path
from app.pipeline import AnalyticsPipeline

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

SAMPLE_PROMPTS = [
    {
        "label": "Receita & Lucro Mensal (2026)",
        "query": "Receita e lucro mensal em 2026",
        "tag": "Série Temporal",
    },
    {
        "label": "Top 8 Produtos por Receita",
        "query": "Top 8 produtos com maior receita",
        "tag": "Multi-JOIN",
    },
    {
        "label": "Receita & Margem por Categoria",
        "query": "Receita e margem de lucro por categoria de produto",
        "tag": "Margem %",
    },
    {
        "label": "Região × Segmento de Cliente",
        "query": "Faturamento por região e segmento de cliente",
        "tag": "Pivot 2D",
    },
    {
        "label": "Share por Método de Pagamento",
        "query": "Participação de receita por método de pagamento",
        "tag": "Donut",
    },
    {
        "label": "Top 5 Clientes Enterprise",
        "query": "Top 5 clientes Enterprise com maior receita",
        "tag": "Filtro + Top-N",
    },
    {
        "label": "Distribuição de Valor dos Pedidos",
        "query": "Distribuição do valor dos pedidos concluídos",
        "tag": "Histograma",
    },
    {
        "label": "Correlação Itens vs Valor",
        "query": "Relação entre quantidade de itens e valor do pedido",
        "tag": "Scatter Plot",
    },
]


@asynccontextmanager
async def lifespan(_: FastAPI):
    db_path = resolve_db_path()
    init_and_seed_db(db_path)
    yield


app = FastAPI(
    title="SQLPulse — Text-to-SQL & AutoChart Analytics Engine",
    description="Pipeline de consulta e transformação de dados em Python, SQL, Pandas e Matplotlib com benchmarks controlados (p50/p95).",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class NLQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="Pergunta analítica em linguagem natural")
    mode: str = Field(default="auto", pattern="^(auto|semantic|llm)$")
    chart_type: str = Field(default="auto", pattern="^(auto|bar|hbar|line|donut|scatter|histogram)$")


class DirectSQLRequest(BaseModel):
    sql: str = Field(..., min_length=2, max_length=4000, description="Consulta SQL SELECT/WITH")
    chart_type: str = Field(default="auto", pattern="^(auto|bar|hbar|line|donut|scatter|histogram)$")


class BenchmarkRequest(BaseModel):
    iterations: int = Field(default=5, ge=2, le=15, description="Execuções repetidas por caso para medir p50/p95 e consistência")
    mode: str = Field(default="semantic", pattern="^(semantic|auto)$")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    db_path = resolve_db_path()
    pipeline = AnalyticsPipeline(db_path=db_path)
    return {
        "status": "ok",
        "version": __version__,
        "database_ready": db_path.exists(),
        "llm_provider_configured": pipeline.nl_engine.available_llm_provider(),
    }


@app.get("/api/schema")
def schema_overview() -> dict[str, Any]:
    db_path = resolve_db_path()
    summary = get_database_summary(db_path)
    pipeline = AnalyticsPipeline(db_path=db_path)
    return {
        **summary,
        "llm_provider": pipeline.nl_engine.available_llm_provider(),
        "sample_prompts": SAMPLE_PROMPTS,
    }


@app.post("/api/query")
def execute_nl_query(payload: NLQueryRequest) -> dict[str, Any]:
    pipeline = AnalyticsPipeline(db_path=resolve_db_path())
    output = pipeline.run_from_text(
        natural_query=payload.query,
        mode=payload.mode,
        chart_override=payload.chart_type,
        render_chart=True,
    )
    return asdict(output)


@app.post("/api/sql")
def execute_direct_sql(payload: DirectSQLRequest) -> dict[str, Any]:
    pipeline = AnalyticsPipeline(db_path=resolve_db_path())
    output = pipeline.run_from_sql(
        raw_sql=payload.sql,
        chart_override=payload.chart_type,
        render_chart=True,
    )
    return asdict(output)


@app.post("/api/benchmark")
def run_controlled_benchmark(payload: BenchmarkRequest) -> dict[str, Any]:
    runner = BenchmarkRunner(db_path=resolve_db_path())
    return runner.run_suite(iterations=payload.iterations, mode=payload.mode)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_spa() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend bundle not found.")
    return FileResponse(str(index_file))
