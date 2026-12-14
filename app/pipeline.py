"""Data execution, Pandas transformation pipeline, and automatic Matplotlib chart generator."""

from __future__ import annotations

import base64
import io
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from app.database import get_connection
from app.text_to_sql import HybridTextToSQLEngine
from app.validator import SQLValidator

PALETTE = ["#06B6D4", "#8B5CF6", "#10B981", "#F59E0B", "#EC4899", "#3B82F6", "#14B8A6", "#F97316"]
BG_OUTER = "#0B101E"
BG_PLOT = "#111827"
GRID_COLOR = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"


def _is_currency_col(col_name: str) -> bool:
    return bool(re.search(r"(receita|faturamento|lucro|valor|subtotal|ticket|amount|price|revenue|profit)", col_name.lower()))


def _is_percent_col(col_name: str) -> bool:
    return bool(re.search(r"(pct|percent|margem|desconto|participacao|variacao)", col_name.lower()))


def format_metric_value(val: float, col_name: str = "") -> str:
    """Human-friendly compact formatter for BRL currency, percentages, and counts."""
    if pd.isna(val):
        return "-"
    if _is_percent_col(col_name):
        return f"{val:.1f}%"
    prefix = "R$ " if _is_currency_col(col_name) else ""
    abs_v = abs(val)
    if abs_v >= 1_000_000:
        return f"{prefix}{val / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{prefix}{val / 1_000:.1f}k"
    if abs_v == int(abs_v) and not prefix:
        return f"{int(val):,}".replace(",", ".")
    return f"{prefix}{val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pretty_label(col_name: str) -> str:
    mapping = {
        "mes": "Mês",
        "ano": "Ano",
        "regiao": "Região",
        "estado": "Estado (UF)",
        "segmento": "Segmento",
        "categoria": "Categoria",
        "produto": "Produto",
        "cliente": "Cliente",
        "metodo_pagamento": "Método de Pagamento",
        "canal": "Canal de Aquisição",
        "status": "Status do Pedido",
        "receita_total": "Receita Total (R$)",
        "lucro_total": "Lucro Líquido (R$)",
        "margem_pct": "Margem (%)",
        "ticket_medio": "Ticket Médio (R$)",
        "quantidade_vendida": "Qtd. Vendida",
        "total_pedidos": "Total de Pedidos",
        "clientes_unicos": "Clientes Únicos",
        "desconto_medio_pct": "Desconto Médio (%)",
        "valor_pedido": "Valor do Pedido (R$)",
        "lucro_pedido": "Lucro do Pedido (R$)",
        "desconto_pct": "Desconto (%)",
        "quantidade_itens": "Qtd. Itens",
        "participacao_pct": "Participação (%)",
        "variacao_mom_pct": "Variação MoM (%)",
    }
    return mapping.get(col_name.lower(), col_name.replace("_", " ").title())


@dataclass
class PipelineOutput:
    success: bool
    natural_query: str
    sql: str
    engine_used: str
    intent_summary: str
    chart_type: str
    chart_base64: str | None
    row_count: int
    columns: list[str]
    records: list[dict[str, Any]]
    kpis: list[dict[str, str]] = field(default_factory=list)
    insights: list[str] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None


class AnalyticsPipeline:
    """End-to-end Text-to-SQL -> Validation -> SQLite -> Pandas ETL -> Matplotlib AutoChart pipeline."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        self.validator = SQLValidator(db_path=db_path)
        self.nl_engine = HybridTextToSQLEngine(db_path=db_path)

    def execute_sql_to_df(self, validated_sql: str) -> pd.DataFrame:
        conn = get_connection(self.db_path, read_only=True)
        try:
            df = pd.read_sql_query(validated_sql, conn)
            return df
        finally:
            conn.close()

    def run_from_text(
        self,
        natural_query: str,
        mode: str = "auto",
        chart_override: str = "auto",
        render_chart: bool = True,
    ) -> PipelineOutput:
        t0 = time.perf_counter()
        try:
            nl_res = self.nl_engine.translate(natural_query, mode=mode)
        except ValueError as exc:
            return PipelineOutput(
                success=False,
                natural_query=natural_query,
                sql="",
                engine_used="none",
                intent_summary="",
                chart_type="none",
                chart_base64=None,
                row_count=0,
                columns=[],
                records=[],
                error=str(exc),
            )
        t_translate = (time.perf_counter() - t0) * 1000.0

        return self._execute_validated_pipeline(
            natural_query=natural_query,
            raw_sql=nl_res.sql,
            engine_used=nl_res.engine_used,
            intent_summary=nl_res.intent_summary,
            suggested_chart=nl_res.suggested_chart if chart_override == "auto" else chart_override,
            pre_validation=nl_res.validation,
            translation_ms=t_translate,
            render_chart=render_chart,
            chart_Forced=(chart_override != "auto"),
        )

    def run_from_sql(
        self,
        raw_sql: str,
        chart_override: str = "auto",
        render_chart: bool = True,
    ) -> PipelineOutput:
        return self._execute_validated_pipeline(
            natural_query="[Consulta SQL Direta]",
            raw_sql=raw_sql,
            engine_used="direct-sql",
            intent_summary="Execução direta no Sandbox SQL validado",
            suggested_chart=chart_override,
            pre_validation=None,
            translation_ms=0.0,
            render_chart=render_chart,
            chart_Forced=(chart_override != "auto"),
        )

    def _execute_validated_pipeline(
        self,
        natural_query: str,
        raw_sql: str,
        engine_used: str,
        intent_summary: str,
        suggested_chart: str,
        pre_validation: Any,
        translation_ms: float,
        render_chart: bool,
        chart_Forced: bool,
    ) -> PipelineOutput:
        t_val_start = time.perf_counter()
        val_res = pre_validation if pre_validation is not None else self.validator.validate(raw_sql)
        validation_ms = (time.perf_counter() - t_val_start) * 1000.0

        validation_dict = {
            "is_valid": val_res.is_valid,
            "errors": val_res.errors,
            "warnings": val_res.warnings,
            "query_plan": val_res.query_plan,
            "referenced_tables": val_res.referenced_tables,
            "auto_limited": val_res.auto_limited,
        }

        if not val_res.is_valid:
            return PipelineOutput(
                success=False,
                natural_query=natural_query,
                sql=val_res.sanitized_sql or raw_sql,
                engine_used=engine_used,
                intent_summary=intent_summary,
                chart_type="none",
                chart_base64=None,
                row_count=0,
                columns=[],
                records=[],
                validation=validation_dict,
                timings_ms={
                    "translation_ms": round(translation_ms, 2),
                    "validation_ms": round(validation_ms, 2),
                    "total_ms": round(translation_ms + validation_ms, 2),
                },
                error=" | ".join(val_res.errors),
            )

        t_exec_start = time.perf_counter()
        try:
            raw_df = self.execute_sql_to_df(val_res.sanitized_sql)
        except Exception as exc:
            return PipelineOutput(
                success=False,
                natural_query=natural_query,
                sql=val_res.sanitized_sql,
                engine_used=engine_used,
                intent_summary=intent_summary,
                chart_type="none",
                chart_base64=None,
                row_count=0,
                columns=[],
                records=[],
                validation=validation_dict,
                error=f"Falha na execução SQL: {exc}",
            )
        execution_ms = (time.perf_counter() - t_exec_start) * 1000.0

        t_tf_start = time.perf_counter()
        df, dim_cols, num_cols, kpis, insights = self.transform_dataframe(raw_df)
        chosen_chart = self.select_chart_type(
            df=raw_df,
            dim_cols=dim_cols,
            num_cols=[c for c in num_cols if c not in {"participacao_pct", "variacao_mom_pct"}],
            hint=suggested_chart,
            forced=chart_Forced,
        )
        transform_ms = (time.perf_counter() - t_tf_start) * 1000.0

        chart_b64: str | None = None
        chart_ms = 0.0
        if render_chart and not raw_df.empty and chosen_chart != "none":
            t_chart_start = time.perf_counter()
            core_num_cols = [c for c in num_cols if c not in {"participacao_pct", "variacao_mom_pct"}]
            chart_b64 = self.render_chart_base64(
                df=raw_df,
                dim_cols=dim_cols,
                num_cols=core_num_cols,
                chart_type=chosen_chart,
                title=natural_query if natural_query != "[Consulta SQL Direta]" else "Visualização Analítica SQL",
                execution_ms=translation_ms + validation_ms + execution_ms + transform_ms,
            )
            chart_ms = (time.perf_counter() - t_chart_start) * 1000.0

        total_ms = translation_ms + validation_ms + execution_ms + transform_ms + chart_ms
        clean_records = df.where(pd.notna(df), None).to_dict(orient="records")

        return PipelineOutput(
            success=True,
            natural_query=natural_query,
            sql=val_res.sanitized_sql,
            engine_used=engine_used,
            intent_summary=intent_summary,
            chart_type=chosen_chart,
            chart_base64=chart_b64,
            row_count=int(len(df)),
            columns=list(df.columns),
            records=clean_records,
            kpis=kpis,
            insights=insights,
            validation=validation_dict,
            timings_ms={
                "translation_ms": round(translation_ms, 2),
                "validation_ms": round(validation_ms, 2),
                "execution_ms": round(execution_ms, 2),
                "transform_ms": round(transform_ms, 2),
                "chart_ms": round(chart_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

    def transform_dataframe(
        self, raw_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str], list[str], list[dict[str, str]], list[str]]:
        """Clean types, enrich with % share / MoM variation in Pandas, and extract KPIs & insights."""
        if raw_df.empty:
            return raw_df.copy(), [], [], [{"label": "Registros", "value": "0"}], ["Nenhum dado retornado para os filtros aplicados."]

        df = raw_df.copy()
        dim_cols: list[str] = []
        num_cols: list[str] = []

        for col in df.columns:
            col_low = col.lower()
            if col_low in {"ano", "order_year", "customer_id", "order_id", "product_id", "item_id"}:
                dim_cols.append(col)
                df[col] = df[col].astype(str)
            elif pd.api.types.is_numeric_dtype(df[col]):
                num_cols.append(col)
                if pd.api.types.is_float_dtype(df[col]):
                    df[col] = df[col].round(2)
            else:
                dim_cols.append(col)
                df[col] = df[col].fillna("N/A").astype(str)

        kpis: list[dict[str, str]] = [{"label": "Linhas Retornadas", "value": str(len(df))}]
        insights: list[str] = []

        if not num_cols:
            return df, dim_cols, num_cols, kpis, insights

        primary_num = num_cols[0]
        series = pd.to_numeric(df[primary_num], errors="coerce").dropna()

        if series.empty:
            return df, dim_cols, num_cols, kpis, insights

        total_val = float(series.sum())
        mean_val = float(series.mean())
        median_val = float(series.median())
        max_val = float(series.max())

        is_rate_metric = _is_percent_col(primary_num) or "ticket" in primary_num.lower() or "medio" in primary_num.lower()
        if not is_rate_metric and len(series) > 1:
            kpis.append({"label": f"Soma • {pretty_label(primary_num)}", "value": format_metric_value(total_val, primary_num)})
        kpis.append({"label": f"Média • {pretty_label(primary_num)}", "value": format_metric_value(mean_val, primary_num)})
        kpis.append({"label": f"Mediana • {pretty_label(primary_num)}", "value": format_metric_value(median_val, primary_num)})

        if len(num_cols) >= 2:
            sec_num = num_cols[1]
            sec_series = pd.to_numeric(df[sec_num], errors="coerce").dropna()
            if not sec_series.empty:
                sec_agg = float(sec_series.mean()) if _is_percent_col(sec_num) else float(sec_series.sum())
                agg_prefix = "Média" if _is_percent_col(sec_num) else "Soma"
                kpis.append({"label": f"{agg_prefix} • {pretty_label(sec_num)}", "value": format_metric_value(sec_agg, sec_num)})

        is_temporal = bool(dim_cols and re.search(r"(mes|month|date|data|ano|year)", dim_cols[0].lower()))
        if dim_cols and 2 <= len(df) <= 60 and not is_rate_metric and total_val > 0:
            df["participacao_pct"] = ((df[primary_num] / total_val) * 100.0).round(2)
            num_cols.append("participacao_pct")

        if is_temporal and len(df) >= 3:
            mom = (df[primary_num].pct_change() * 100.0).round(2)
            df["variacao_mom_pct"] = mom
            num_cols.append("variacao_mom_pct")
            first_v = float(series.iloc[0])
            last_v = float(series.iloc[-1])
            if first_v > 0:
                growth = ((last_v - first_v) / first_v) * 100.0
                direction = "crescimento" if growth >= 0 else "retração"
                insights.append(
                    f"Tendência temporal: {direction} de {growth:+.1f}% entre {df[dim_cols[0]].iloc[0]} e {df[dim_cols[0]].iloc[-1]}."
                )

        if dim_cols and len(df) >= 2:
            top_idx = series.idxmax()
            leader_name = " • ".join(str(df.loc[top_idx, c]) for c in dim_cols[:2])
            share_txt = f" ({(max_val / total_val) * 100:.1f}% do volume)" if (total_val > 0 and not is_rate_metric) else ""
            insights.append(
                f"Destaque principal: {leader_name} lidera em {pretty_label(primary_num)} com {format_metric_value(max_val, primary_num)}{share_txt}."
            )

        if not dim_cols and len(num_cols) >= 2 and len(df) >= 15:
            s1 = pd.to_numeric(df[num_cols[0]], errors="coerce")
            s2 = pd.to_numeric(df[num_cols[1]], errors="coerce")
            corr = float(s1.corr(s2))
            if not np.isnan(corr):
                insights.append(
                    f"Correlação linear de Pearson entre {pretty_label(num_cols[0])} e {pretty_label(num_cols[1])}: r = {corr:.3f}."
                )

        return df, dim_cols, num_cols, kpis[:5], insights

    @staticmethod
    def select_chart_type(
        df: pd.DataFrame,
        dim_cols: list[str],
        num_cols: list[str],
        hint: str = "auto",
        forced: bool = False,
    ) -> str:
        """Select optimal analytical visualization based on Pandas DataFrame shape and dtypes."""
        if df.empty or not num_cols:
            return "none"

        valid_explicit = {"bar", "hbar", "line", "donut", "scatter", "histogram"}
        if forced and hint in valid_explicit:
            if hint == "scatter" and len(num_cols) < 2:
                return "histogram" if len(df) > 10 else "bar"
            return hint

        if len(df) == 1 and (not dim_cols or len(num_cols) >= 1):
            return "bar" if len(num_cols) >= 2 else "none"

        if hint in {"histogram", "scatter"}:
            if hint == "scatter" and len(num_cols) >= 2:
                return "scatter"
            if hint == "histogram":
                return "histogram"

        if not dim_cols:
            if len(num_cols) >= 2 and len(df) >= 12:
                return "scatter"
            return "histogram" if len(df) >= 8 else "bar"

        primary_dim = dim_cols[0].lower()
        if re.search(r"(mes|month|date|data|ano|year)", primary_dim) and len(df) >= 2:
            return "line"

        if hint == "donut" and len(df) <= 7 and len(dim_cols) == 1:
            return "donut"

        if len(dim_cols) == 1 and len(df) <= 5 and primary_dim in {"metodo_pagamento", "payment_method", "status"} and len(num_cols) == 1:
            return "donut"

        max_label_len = int(df[dim_cols[0]].astype(str).map(len).max()) if not df.empty else 0
        if len(dim_cols) == 1 and (len(df) > 7 or max_label_len >= 18 or hint == "hbar"):
            return "hbar"

        return "bar"

    def render_chart_base64(
        self,
        df: pd.DataFrame,
        dim_cols: list[str],
        num_cols: list[str],
        chart_type: str,
        title: str,
        execution_ms: float,
    ) -> str:
        """Thread-safe OO Matplotlib dark-mode HD renderer returning a Base64 PNG string."""
        fig = Figure(figsize=(10.6, 5.4), dpi=150, facecolor=BG_OUTER)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, facecolor=BG_PLOT)

        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#334155")
            ax.spines[spine].set_linewidth(0.9)

        ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
        ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.85, zorder=0)

        plot_df = df.head(24).copy() if chart_type not in {"scatter", "histogram"} else df.copy()
        p_num = num_cols[0]

        if chart_type == "line":
            self._draw_line_chart(fig, ax, plot_df, dim_cols, num_cols)
        elif chart_type == "hbar":
            self._draw_hbar_chart(ax, plot_df, dim_cols, p_num)
        elif chart_type == "donut":
            self._draw_donut_chart(ax, plot_df, dim_cols, p_num)
        elif chart_type == "scatter":
            self._draw_scatter_chart(ax, plot_df, num_cols)
        elif chart_type == "histogram":
            self._draw_histogram_chart(ax, plot_df, p_num)
        else:
            self._draw_bar_chart(ax, plot_df, dim_cols, num_cols)

        clean_title = title if len(title) <= 78 else title[:75] + "..."
        fig.suptitle(
            clean_title,
            fontsize=13,
            fontweight="bold",
            color=TEXT_PRIMARY,
            x=0.04,
            y=0.96,
            ha="left",
        )
        subtitle = (
            f"SQLPulse AutoChart • {pretty_label(p_num)} • "
            f"n={len(df)} registros • pipeline={execution_ms:.1f}ms"
        )
        fig.text(0.04, 0.905, subtitle, fontsize=9, color=TEXT_MUTED, ha="left")

        fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.88))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG_OUTER, bbox_inches="tight", pad_inches=0.22)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    def _draw_line_chart(
        self,
        fig: Figure,
        ax: Any,
        df: pd.DataFrame,
        dim_cols: list[str],
        num_cols: list[str],
    ) -> None:
        x_col = dim_cols[0] if dim_cols else df.columns[0]
        y_col = num_cols[0]

        if len(dim_cols) >= 2:
            piv = df.pivot_table(index=x_col, columns=dim_cols[1], values=y_col, aggfunc="sum").fillna(0)
            x_idx = np.arange(len(piv.index))
            for idx, series_name in enumerate(piv.columns[:6]):
                color = PALETTE[idx % len(PALETTE)]
                vals = piv[series_name].values
                ax.plot(x_idx, vals, marker="o", markersize=4.5, linewidth=2.2, color=color, label=str(series_name), zorder=3)
            ax.set_xticks(x_idx)
            ax.set_xticklabels([str(v) for v in piv.index], rotation=32 if len(piv.index) > 8 else 0, ha="right" if len(piv.index) > 8 else "center")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
            ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)
            return

        x_labels = df[x_col].astype(str).tolist()
        x_idx = np.arange(len(x_labels))
        y1 = pd.to_numeric(df[y_col], errors="coerce").fillna(0.0).values

        ax.plot(x_idx, y1, color=PALETTE[0], linewidth=2.6, marker="o", markersize=5.5, label=pretty_label(y_col), zorder=4)
        ax.fill_between(x_idx, y1, color=PALETTE[0], alpha=0.16, zorder=2)

        if len(num_cols) >= 2 and _is_currency_col(num_cols[1]) == _is_currency_col(y_col):
            y2_col = num_cols[1]
            y2 = pd.to_numeric(df[y2_col], errors="coerce").fillna(0.0).values
            ax.plot(x_idx, y2, color=PALETTE[1], linewidth=2.3, marker="s", markersize=4.5, label=pretty_label(y2_col), zorder=4)
        elif len(num_cols) >= 2:
            y2_col = num_cols[1]
            y2 = pd.to_numeric(df[y2_col], errors="coerce").fillna(0.0).values
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_color("#334155")
            ax2.tick_params(colors=PALETTE[2], labelsize=8.5)
            ax2.plot(x_idx, y2, color=PALETTE[2], linewidth=2.0, linestyle="--", marker="^", markersize=4.5, label=pretty_label(y2_col))
            ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y2_col)))
        elif len(y1) >= 4:
            ma3 = pd.Series(y1).rolling(3, min_periods=1).mean().values
            ax.plot(x_idx, ma3, color=PALETTE[3], linewidth=1.8, linestyle="--", label="Média Móvel (3p)", zorder=3)

        if len(y1) > 0:
            peak_i = int(np.argmax(y1))
            ax.annotate(
                f"Pico: {format_metric_value(float(y1[peak_i]), y_col)}",
                xy=(peak_i, y1[peak_i]),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=BG_OUTER,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": PALETTE[0], "edgecolor": "none"},
                zorder=5,
            )

        step = 2 if len(x_labels) > 16 else 1
        ax.set_xticks(x_idx[::step])
        ax.set_xticklabels(x_labels[::step], rotation=30 if len(x_labels) > 8 else 0, ha="right" if len(x_labels) > 8 else "center")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
        ax.margins(y=0.18)
        ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper left")

    def _draw_bar_chart(
        self,
        ax: Any,
        df: pd.DataFrame,
        dim_cols: list[str],
        num_cols: list[str],
    ) -> None:
        if not dim_cols:
            labels = [pretty_label(c) for c in num_cols[:6]]
            vals = [float(pd.to_numeric(df[c], errors="coerce").iloc[0]) for c in num_cols[:6]]
            x_idx = np.arange(len(labels))
            bars = ax.bar(x_idx, vals, width=0.52, color=PALETTE[: len(labels)], edgecolor="none", zorder=3)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(labels)
            for bar, val, col in zip(bars, vals, num_cols[:6]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f" {format_metric_value(val, col)}",
                    ha="center",
                    va="bottom",
                    color=TEXT_PRIMARY,
                    fontsize=9,
                    fontweight="bold",
                )
            ax.margins(y=0.18)
            return

        x_col = dim_cols[0]
        y_col = num_cols[0]

        if len(dim_cols) >= 2 and df[dim_cols[1]].nunique() <= 5:
            piv = df.pivot_table(index=x_col, columns=dim_cols[1], values=y_col, aggfunc="sum").fillna(0)
            n_groups = len(piv.index)
            n_series = len(piv.columns)
            x_idx = np.arange(n_groups)
            width = min(0.76 / max(1, n_series), 0.28)
            for s_idx, s_name in enumerate(piv.columns):
                offset = (s_idx - (n_series - 1) / 2.0) * width
                ax.bar(
                    x_idx + offset,
                    piv[s_name].values,
                    width=width * 0.92,
                    color=PALETTE[s_idx % len(PALETTE)],
                    label=str(s_name),
                    zorder=3,
                )
            ax.set_xticks(x_idx)
            ax.set_xticklabels([str(v) for v in piv.index], rotation=20 if n_groups > 5 else 0)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
            ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)
            ax.margins(y=0.16)
            return

        labels = [str(v)[:24] for v in df[x_col].tolist()]
        vals = pd.to_numeric(df[y_col], errors="coerce").fillna(0.0).values
        x_idx = np.arange(len(labels))

        if len(num_cols) >= 2 and _is_currency_col(num_cols[1]) == _is_currency_col(y_col) and len(labels) <= 8:
            y2_col = num_cols[1]
            vals2 = pd.to_numeric(df[y2_col], errors="coerce").fillna(0.0).values
            w = 0.36
            b1 = ax.bar(x_idx - w / 2, vals, width=w, color=PALETTE[0], label=pretty_label(y_col), zorder=3)
            b2 = ax.bar(x_idx + w / 2, vals2, width=w, color=PALETTE[1], label=pretty_label(y2_col), zorder=3)
            for b, v in zip(b1, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), format_metric_value(float(v), y_col), ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8)
            for b, v in zip(b2, vals2):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), format_metric_value(float(v), y2_col), ha="center", va="bottom", color=TEXT_MUTED, fontsize=8)
            ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)
        else:
            colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
            bars = ax.bar(x_idx, vals, width=0.56, color=colors, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height(),
                    format_metric_value(float(v), y_col),
                    ha="center",
                    va="bottom",
                    color=TEXT_PRIMARY,
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=22 if len(labels) > 5 else 0, ha="right" if len(labels) > 5 else "center")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
        ax.margins(y=0.18)

    def _draw_hbar_chart(
        self,
        ax: Any,
        df: pd.DataFrame,
        dim_cols: list[str],
        y_col: str,
    ) -> None:
        sub = df.head(12).iloc[::-1]
        if len(dim_cols) >= 2:
            labels = [f"{r[dim_cols[0]]} • {r[dim_cols[1]]}"[:34] for _, r in sub.iterrows()]
        else:
            labels = [str(v)[:34] for v in sub[dim_cols[0]].tolist()]
        vals = pd.to_numeric(sub[y_col], errors="coerce").fillna(0.0).values
        y_idx = np.arange(len(labels))

        colors = [PALETTE[0] if i == len(labels) - 1 else "#2563EB" for i in range(len(labels))]
        bars = ax.barh(y_idx, vals, height=0.62, color=colors, zorder=3)
        ax.set_yticks(y_idx)
        ax.set_yticklabels(labels, color=TEXT_PRIMARY, fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
        ax.grid(True, axis="x", linestyle="--", color=GRID_COLOR, alpha=0.85)
        ax.grid(False, axis="y")

        max_v = float(vals.max()) if len(vals) else 1.0
        for b, v in zip(bars, vals):
            ax.text(
                b.get_width() + max_v * 0.015,
                b.get_y() + b.get_height() / 2,
                format_metric_value(float(v), y_col),
                va="center",
                ha="left",
                color=TEXT_PRIMARY,
                fontsize=8.5,
                fontweight="bold",
            )
        ax.margins(x=0.18)

    def _draw_donut_chart(
        self,
        ax: Any,
        df: pd.DataFrame,
        dim_cols: list[str],
        y_col: str,
    ) -> None:
        ax.set_facecolor(BG_OUTER)
        ax.grid(False)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)

        sub = df.head(6)
        labels = [str(v) for v in sub[dim_cols[0]].tolist()]
        vals = np.maximum(0.0, pd.to_numeric(sub[y_col], errors="coerce").fillna(0.0).values)
        total = float(vals.sum())
        if total <= 0:
            return

        wedges, texts, autotexts = ax.pie(
            vals,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.77,
            colors=PALETTE[: len(labels)],
            wedgeprops={"width": 0.42, "edgecolor": BG_OUTER, "linewidth": 2.5},
            textprops={"color": TEXT_PRIMARY, "fontsize": 9.5},
        )
        for at in autotexts:
            at.set_color(BG_OUTER)
            at.set_fontweight("bold")
            at.set_fontsize(8.5)

        ax.text(
            0,
            0.05,
            format_metric_value(total, y_col),
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        ax.text(
            0,
            -0.14,
            "Total Consolidado",
            ha="center",
            va="center",
            fontsize=8.5,
            color=TEXT_MUTED,
        )

    def _draw_scatter_chart(
        self,
        ax: Any,
        df: pd.DataFrame,
        num_cols: list[str],
    ) -> None:
        x_col, y_col = num_cols[0], num_cols[1]
        x = pd.to_numeric(df[x_col], errors="coerce").fillna(0.0).values
        y = pd.to_numeric(df[y_col], errors="coerce").fillna(0.0).values

        c_vals = pd.to_numeric(df[num_cols[2]], errors="coerce").fillna(0.0).values if len(num_cols) >= 3 else y
        ax.scatter(
            x,
            y,
            c=c_vals,
            cmap="cool",
            alpha=0.78,
            s=46,
            edgecolors="#0F172A",
            linewidth=0.6,
            zorder=3,
        )

        if len(x) >= 3 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(float(x.min()), float(x.max()), 100)
            ax.plot(x_line, slope * x_line + intercept, color=PALETTE[3], linestyle="--", linewidth=2.0, label="Tendência Linear", zorder=4)
            ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)

        ax.set_xlabel(pretty_label(x_col), color=TEXT_MUTED, fontsize=9.5)
        ax.set_ylabel(pretty_label(y_col), color=TEXT_MUTED, fontsize=9.5)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, x_col)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))

    def _draw_histogram_chart(
        self,
        ax: Any,
        df: pd.DataFrame,
        y_col: str,
    ) -> None:
        vals = pd.to_numeric(df[y_col], errors="coerce").dropna().values
        if len(vals) == 0:
            return
        bins = min(24, max(8, int(np.sqrt(len(vals)))))
        ax.hist(vals, bins=bins, color=PALETTE[0], edgecolor=BG_PLOT, alpha=0.86, zorder=3)

        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        ax.axvline(mean_v, color=PALETTE[3], linestyle="--", linewidth=2.0, label=f"Média: {format_metric_value(mean_v, y_col)}", zorder=4)
        ax.axvline(med_v, color=PALETTE[1], linestyle=":", linewidth=2.0, label=f"Mediana: {format_metric_value(med_v, y_col)}", zorder=4)

        ax.set_xlabel(pretty_label(y_col), color=TEXT_MUTED, fontsize=9.5)
        ax.set_ylabel("Frequência (Pedidos)", color=TEXT_MUTED, fontsize=9.5)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: format_metric_value(v, y_col)))
        ax.legend(facecolor=BG_OUTER, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)
