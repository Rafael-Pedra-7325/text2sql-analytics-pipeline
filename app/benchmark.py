"""Controlled Benchmark Suite for Text-to-SQL Accuracy (EX), Latency (p50/p95), and Consistency."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from app.database import init_and_seed_db
from app.pipeline import BG_OUTER, BG_PLOT, GRID_COLOR, PALETTE, TEXT_MUTED, TEXT_PRIMARY, AnalyticsPipeline


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    tier: str
    natural_query: str
    gold_sql: str


BENCHMARK_SUITE: list[BenchmarkCase] = [
    BenchmarkCase(
        case_id="B01",
        tier="Básico",
        natural_query="Receita total por método de pagamento",
        gold_sql="""
            SELECT o.payment_method AS metodo_pagamento, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            WHERE o.status = 'Concluído'
            GROUP BY o.payment_method
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B02",
        tier="Básico",
        natural_query="Total de pedidos por status",
        gold_sql="""
            SELECT o.status AS status, COUNT(o.order_id) AS total_pedidos
            FROM orders o
            GROUP BY o.status
            ORDER BY total_pedidos DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B03",
        tier="Básico",
        natural_query="Receita e lucro mensal em 2026",
        gold_sql="""
            SELECT o.order_month AS mes, ROUND(SUM(o.total_amount), 2) AS receita_total, ROUND(SUM(o.profit_amount), 2) AS lucro_total
            FROM orders o
            WHERE o.order_year = 2026 AND o.status = 'Concluído'
            GROUP BY o.order_month
            ORDER BY mes ASC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B04",
        tier="Básico",
        natural_query="Ticket médio por canal de aquisição",
        gold_sql="""
            SELECT o.channel AS canal, ROUND(AVG(o.total_amount), 2) AS ticket_medio
            FROM orders o
            WHERE o.status = 'Concluído'
            GROUP BY o.channel
            ORDER BY ticket_medio DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B05",
        tier="Básico",
        natural_query="Total de pedidos cancelados por canal",
        gold_sql="""
            SELECT o.channel AS canal, COUNT(o.order_id) AS total_pedidos
            FROM orders o
            WHERE o.status = 'Cancelado'
            GROUP BY o.channel
            ORDER BY total_pedidos DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B06",
        tier="Intermediário",
        natural_query="Faturamento total por região",
        gold_sql="""
            SELECT c.region AS regiao, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.status = 'Concluído'
            GROUP BY c.region
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B07",
        tier="Intermediário",
        natural_query="Receita e lucro por segmento de cliente",
        gold_sql="""
            SELECT c.segment AS segmento, ROUND(SUM(o.total_amount), 2) AS receita_total, ROUND(SUM(o.profit_amount), 2) AS lucro_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.status = 'Concluído'
            GROUP BY c.segment
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B08",
        tier="Intermediário",
        natural_query="Evolução mensal de receita no Sudeste em 2026",
        gold_sql="""
            SELECT o.order_month AS mes, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.order_year = 2026 AND c.region = 'Sudeste' AND o.status = 'Concluído'
            GROUP BY o.order_month
            ORDER BY mes ASC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B09",
        tier="Intermediário",
        natural_query="Top 5 clientes Enterprise com maior receita",
        gold_sql="""
            SELECT c.customer_name AS cliente, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE c.segment = 'Enterprise' AND o.status = 'Concluído'
            GROUP BY c.customer_name
            ORDER BY receita_total DESC
            LIMIT 5
        """,
    ),
    BenchmarkCase(
        case_id="B10",
        tier="Intermediário",
        natural_query="Faturamento por estado no Nordeste",
        gold_sql="""
            SELECT c.state AS estado, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE c.region = 'Nordeste' AND o.status = 'Concluído'
            GROUP BY c.state
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B11",
        tier="Avançado",
        natural_query="Receita total por categoria de produto",
        gold_sql="""
            SELECT p.category AS categoria, ROUND(SUM(oi.subtotal), 2) AS receita_total
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.status = 'Concluído'
            GROUP BY p.category
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B12",
        tier="Avançado",
        natural_query="Top 8 produtos com maior receita",
        gold_sql="""
            SELECT p.product_name AS produto, ROUND(SUM(oi.subtotal), 2) AS receita_total
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.status = 'Concluído'
            GROUP BY p.product_name
            ORDER BY receita_total DESC
            LIMIT 8
        """,
    ),
    BenchmarkCase(
        case_id="B13",
        tier="Avançado",
        natural_query="Quantidade vendida por categoria em 2026",
        gold_sql="""
            SELECT p.category AS categoria, SUM(oi.quantity) AS quantidade_vendida
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.order_year = 2026 AND o.status = 'Concluído'
            GROUP BY p.category
            ORDER BY quantidade_vendida DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B14",
        tier="Avançado",
        natural_query="Receita e margem de lucro por categoria de produto",
        gold_sql="""
            SELECT
                p.category AS categoria,
                ROUND(SUM(oi.subtotal), 2) AS receita_total,
                ROUND(SUM(oi.item_profit) * 100.0 / NULLIF(SUM(oi.subtotal), 0), 2) AS margem_pct
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.status = 'Concluído'
            GROUP BY p.category
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
    BenchmarkCase(
        case_id="B15",
        tier="Avançado",
        natural_query="Top 5 produtos mais lucrativos no Sudeste",
        gold_sql="""
            SELECT p.product_name AS produto, ROUND(SUM(oi.item_profit), 2) AS lucro_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE c.region = 'Sudeste' AND o.status = 'Concluído'
            GROUP BY p.product_name
            ORDER BY lucro_total DESC
            LIMIT 5
        """,
    ),
    BenchmarkCase(
        case_id="B16",
        tier="Avançado",
        natural_query="Faturamento por região e segmento de cliente",
        gold_sql="""
            SELECT c.region AS regiao, c.segment AS segmento, ROUND(SUM(o.total_amount), 2) AS receita_total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.status = 'Concluído'
            GROUP BY c.region, c.segment
            ORDER BY receita_total DESC
            LIMIT 100
        """,
    ),
]


def canonicalize_dataframe(df: pd.DataFrame) -> tuple[list[tuple[Any, ...]], str]:
    """
    Convert a DataFrame into a canonical alias-agnostic representation for
    Execution Accuracy (EX) comparison and deterministic SHA-256 consistency hashing.
    """
    if df.empty:
        return [], hashlib.sha256(b"EMPTY").hexdigest()[:16]

    rows: list[tuple[Any, ...]] = []
    for _, row in df.iterrows():
        norm_cells: list[Any] = []
        for val in row.values:
            if pd.isna(val):
                norm_cells.append(None)
            elif isinstance(val, (int, np.integer)):
                norm_cells.append(round(float(val), 2))
            elif isinstance(val, (float, np.floating)):
                norm_cells.append(round(float(val), 2))
            else:
                norm_cells.append(str(val).strip())
        rows.append(tuple(norm_cells))

    sorted_rows = sorted(rows, key=lambda r: json.dumps(r, ensure_ascii=False))
    digest = hashlib.sha256(json.dumps(sorted_rows, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return sorted_rows, digest


class BenchmarkRunner:
    """Executes controlled multi-iteration benchmarks measuring EX accuracy, p50/p95 latency, and consistency."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        self.pipeline = AnalyticsPipeline(db_path=db_path)

    def run_suite(self, iterations: int = 5, mode: str = "semantic") -> dict[str, Any]:
        runs_per_case = max(2, min(15, int(iterations)))
        t_suite_start = time.perf_counter()

        all_query_latencies: list[float] = []
        chart_latencies: list[float] = []
        case_reports: list[dict[str, Any]] = []

        tier_buckets: dict[str, dict[str, list[float]]] = {}

        for case in BENCHMARK_SUITE:
            gold_df = self.pipeline.execute_sql_to_df(case.gold_sql)
            gold_rows, gold_hash = canonicalize_dataframe(gold_df)

            run_hashes: list[str] = []
            case_latencies: list[float] = []
            valid_runs = 0
            accurate_runs = 0
            generated_sql = ""
            chart_ms_sample = 0.0

            for r_idx in range(runs_per_case):
                t0 = time.perf_counter()
                nl_res = self.pipeline.nl_engine.translate(case.natural_query, mode=mode)
                val_res = nl_res.validation
                is_valid = bool(val_res and val_res.is_valid)

                if is_valid:
                    valid_runs += 1
                    generated_sql = val_res.sanitized_sql
                    pred_df = self.pipeline.execute_sql_to_df(generated_sql)
                    _ = self.pipeline.transform_dataframe(pred_df)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    pred_rows, pred_hash = canonicalize_dataframe(pred_df)
                    run_hashes.append(pred_hash)
                    if pred_rows == gold_rows:
                        accurate_runs += 1

                    if r_idx == 0 and case.case_id in {"B01", "B03", "B07", "B12", "B16"}:
                        out = self.pipeline.run_from_text(case.natural_query, mode=mode, render_chart=True)
                        chart_ms_sample = out.timings_ms.get("chart_ms", 0.0)
                        chart_latencies.append(chart_ms_sample)
                else:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    run_hashes.append("INVALID_SQL")

                case_latencies.append(elapsed_ms)
                all_query_latencies.append(elapsed_ms)

            if run_hashes:
                dominant_count = max(run_hashes.count(h) for h in set(run_hashes))
                consistency_pct = (dominant_count / len(run_hashes)) * 100.0
            else:
                consistency_pct = 0.0

            accuracy_pct = (accurate_runs / runs_per_case) * 100.0
            valid_pct = (valid_runs / runs_per_case) * 100.0
            case_p50 = float(np.percentile(case_latencies, 50))
            case_p95 = float(np.percentile(case_latencies, 95))

            bucket = tier_buckets.setdefault(case.tier, {"acc": [], "cons": [], "lat": []})
            bucket["acc"].append(accuracy_pct)
            bucket["cons"].append(consistency_pct)
            bucket["lat"].extend(case_latencies)

            case_reports.append(
                {
                    "case_id": case.case_id,
                    "tier": case.tier,
                    "natural_query": case.natural_query,
                    "generated_sql": generated_sql,
                    "valid_sql": valid_pct == 100.0,
                    "execution_match": accuracy_pct == 100.0,
                    "accuracy_pct": round(accuracy_pct, 1),
                    "consistency_pct": round(consistency_pct, 1),
                    "p50_ms": round(case_p50, 2),
                    "p95_ms": round(case_p95, 2),
                    "chart_ms": round(chart_ms_sample, 2),
                    "result_hash": run_hashes[0] if run_hashes else "",
                    "gold_hash": gold_hash,
                    "gold_rows": len(gold_df),
                }
            )

        total_duration_ms = (time.perf_counter() - t_suite_start) * 1000.0
        lat_arr = np.array(all_query_latencies, dtype=float)
        chart_arr = np.array(chart_latencies, dtype=float) if chart_latencies else np.array([0.0])

        summary = {
            "total_cases": len(BENCHMARK_SUITE),
            "iterations_per_case": runs_per_case,
            "total_executions": len(all_query_latencies),
            "engine_mode": mode,
            "execution_accuracy_pct": round(float(np.mean([c["accuracy_pct"] for c in case_reports])), 2),
            "valid_sql_rate_pct": round(float(np.mean([100.0 if c["valid_sql"] else 0.0 for c in case_reports])), 2),
            "consistency_pct": round(float(np.mean([c["consistency_pct"] for c in case_reports])), 2),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "latency_mean_ms": round(float(np.mean(lat_arr)), 2),
            "latency_min_ms": round(float(np.min(lat_arr)), 2),
            "latency_max_ms": round(float(np.max(lat_arr)), 2),
            "chart_render_p50_ms": round(float(np.percentile(chart_arr, 50)), 2),
            "chart_render_p95_ms": round(float(np.percentile(chart_arr, 95)), 2),
            "suite_wall_time_ms": round(total_duration_ms, 1),
        }

        tier_summary = []
        for tier_name in ("Básico", "Intermediário", "Avançado"):
            b = tier_buckets.get(tier_name)
            if not b:
                continue
            tier_summary.append(
                {
                    "tier": tier_name,
                    "cases": len(b["acc"]),
                    "accuracy_pct": round(float(np.mean(b["acc"])), 1),
                    "consistency_pct": round(float(np.mean(b["cons"])), 1),
                    "p50_ms": round(float(np.percentile(b["lat"], 50)), 2),
                    "p95_ms": round(float(np.percentile(b["lat"], 95)), 2),
                }
            )

        telemetry_chart = self._render_benchmark_chart(case_reports, tier_summary, summary)

        return {
            "summary": summary,
            "tiers": tier_summary,
            "cases": case_reports,
            "telemetry_chart_base64": telemetry_chart,
        }

    @staticmethod
    def _render_benchmark_chart(
        cases: list[dict[str, Any]],
        tiers: list[dict[str, Any]],
        summary: dict[str, Any],
    ) -> str:
        """Render a 2-panel dark-mode Matplotlib telemetry chart for Benchmark p50/p95 Latency & Tier Accuracy."""
        fig = Figure(figsize=(11.2, 4.9), dpi=150, facecolor=BG_OUTER)
        FigureCanvasAgg(fig)

        ax1 = fig.add_subplot(121, facecolor=BG_PLOT)
        ax2 = fig.add_subplot(122, facecolor=BG_PLOT)

        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#334155")
            ax.spines["bottom"].set_color("#334155")
            ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
            ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.85, zorder=0)

        ids = [c["case_id"] for c in cases]
        p50s = [c["p50_ms"] for c in cases]
        p95s = [c["p95_ms"] for c in cases]
        x_idx = np.arange(len(ids))

        ax1.bar(x_idx, p95s, width=0.58, color="#3B82F6", alpha=0.42, label="Caso p95 (ms)", zorder=2)
        ax1.bar(x_idx, p50s, width=0.58, color=PALETTE[0], label="Caso p50 (ms)", zorder=3)
        ax1.axhline(summary["latency_p50_ms"], color=PALETTE[2], linestyle="--", linewidth=1.6, label=f"Global p50: {summary['latency_p50_ms']}ms", zorder=4)
        ax1.axhline(summary["latency_p95_ms"], color=PALETTE[3], linestyle=":", linewidth=1.8, label=f"Global p95: {summary['latency_p95_ms']}ms", zorder=4)
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(ids, rotation=45, ha="right")
        ax1.set_ylabel("Latência Pipeline SQL+Pandas (ms)", color=TEXT_MUTED, fontsize=9)
        ax1.set_title("Perfil de Latência por Caso (p50 vs p95)", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10)
        ax1.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=7.8, loc="upper left")
        ax1.margins(y=0.22)

        t_names = [t["tier"] for t in tiers]
        t_acc = [t["accuracy_pct"] for t in tiers]
        t_cons = [t["consistency_pct"] for t in tiers]
        tx = np.arange(len(t_names))
        w = 0.34

        b1 = ax2.bar(tx - w / 2, t_acc, width=w, color=PALETTE[2], label="Acurácia EX (%)", zorder=3)
        b2 = ax2.bar(tx + w / 2, t_cons, width=w, color=PALETTE[1], label="Consistência (%)", zorder=3)
        for b in list(b1) + list(b2):
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold")

        ax2.set_xticks(tx)
        ax2.set_xticklabels(t_names)
        ax2.set_ylim(0, 116)
        ax2.set_ylabel("Score (%)", color=TEXT_MUTED, fontsize=9)
        ax2.set_title("Acurácia & Consistência por Nível de Complexidade", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10)
        ax2.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8, loc="lower right")

        fig.suptitle(
            f"SQLPulse Controlled Benchmark • {summary['total_executions']} Execuções ({summary['total_cases']} Casos × {summary['iterations_per_case']} Runs)",
            fontsize=12.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            x=0.03,
            y=0.97,
            ha="left",
        )
        fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.91))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.2)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")


def main() -> None:
    """CLI entrypoint: python -m app.benchmark"""
    init_and_seed_db()
    runner = BenchmarkRunner()
    report = runner.run_suite(iterations=5, mode="semantic")
    s = report["summary"]
    print("=" * 78)
    print(" SQLPULSE — CONTROLLED TEXT-TO-SQL & DATA PIPELINE BENCHMARK")
    print("=" * 78)
    print(f" Casos Avaliados     : {s['total_cases']} ({s['total_executions']} execuções totais)")
    print(f" Acurácia (EX)       : {s['execution_accuracy_pct']}%")
    print(f" Taxa de SQL Válido  : {s['valid_sql_rate_pct']}%")
    print(f" Consistência        : {s['consistency_pct']}%")
    print(f" Latência SQL+Pandas : p50 = {s['latency_p50_ms']} ms | p95 = {s['latency_p95_ms']} ms (média = {s['latency_mean_ms']} ms)")
    print(f" Render Matplotlib   : p50 = {s['chart_render_p50_ms']} ms | p95 = {s['chart_render_p95_ms']} ms")
    print("-" * 78)
    for c in report["cases"]:
        status = "PASS" if c["execution_match"] else "DIFF"
        print(f" [{c['case_id']}] ({c['tier']:<13}) {status} | p50={c['p50_ms']:>5.2f}ms | p95={c['p95_ms']:>5.2f}ms | {c['natural_query']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
