"""Hybrid Text-to-SQL Engine: Optional LLM integration + Deterministic Semantic NL-to-SQL Compiler."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.database import build_schema_prompt_context
from app.validator import SQLValidationResult, SQLValidator


def normalize_text(text: str) -> str:
    """Lowercase and strip accents for robust Portuguese/English intent matching."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_str.lower()).strip()


@dataclass
class TextToSQLResult:
    natural_query: str
    sql: str
    engine_used: str
    intent_summary: str
    suggested_chart: str
    confidence: float
    detected_entities: dict[str, Any] = field(default_factory=dict)
    validation: SQLValidationResult | None = None


STATE_ALIASES = {
    "sao paulo": "SP",
    "rio de janeiro": "RJ",
    "minas gerais": "MG",
    "espirito santo": "ES",
    "parana": "PR",
    "rio grande do sul": "RS",
    "santa catarina": "SC",
    "bahia": "BA",
    "pernambuco": "PE",
    "ceara": "CE",
    "distrito federal": "DF",
    "goias": "GO",
    "amazonas": "AM",
    "para": "PA",
}

STATE_CODES = {"SP", "RJ", "MG", "ES", "PR", "RS", "SC", "BA", "PE", "CE", "DF", "GO", "AM", "PA"}


class HybridTextToSQLEngine:
    """
    Translates natural language analytical questions (PT/EN) into validated SQLite queries.
    Supports:
    - 'semantic': Built-in zero-latency deterministic NL-to-SQL compiler (works offline & on Render zero-config).
    - 'llm': Uses Gemini / Groq / OpenAI API if configured, with automatic validation & semantic fallback.
    - 'auto': Prefers LLM when an API key is configured, otherwise uses the deterministic semantic compiler.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        self.validator = SQLValidator(db_path=db_path)

    def available_llm_provider(self) -> str | None:
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return None

    def translate(self, natural_query: str, mode: str = "auto") -> TextToSQLResult:
        query_clean = (natural_query or "").strip()
        if not query_clean:
            raise ValueError("A pergunta em linguagem natural não pode estar vazia.")

        provider = self.available_llm_provider()
        if mode in ("auto", "llm") and provider is not None:
            llm_result = self._try_llm_translation(query_clean, provider)
            if llm_result is not None and llm_result.validation and llm_result.validation.is_valid:
                return llm_result

        result = self._compile_semantic(query_clean)
        validation = self.validator.validate(result.sql)
        result.sql = validation.sanitized_sql if validation.is_valid else result.sql
        result.validation = validation
        return result

    def _try_llm_translation(self, natural_query: str, provider: str) -> TextToSQLResult | None:
        system_prompt = (
            "You are a senior analytics engineer translating Portuguese or English business questions into SQLite SQL.\n"
            f"{build_schema_prompt_context()}\n"
            "Rules:\n"
            "1. Return ONLY a single read-only SQLite SELECT query (no markdown explanation).\n"
            "2. For financial/revenue/sales queries, filter orders.status = 'Concluído' unless the user asks for all statuses, cancelled, pending, or breakdown by status.\n"
            "3. When joining order_items/products, compute revenue with ROUND(SUM(oi.subtotal), 2) and profit with ROUND(SUM(oi.item_profit), 2) to avoid order-level fan-out.\n"
            "4. Round floats to 2 decimals with ROUND(..., 2).\n"
        )
        try:
            raw_sql = ""
            if provider == "gemini":
                api_key = os.environ["GEMINI_API_KEY"]
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
                payload = {
                    "contents": [{"parts": [{"text": f"{system_prompt}\nQuestion: {natural_query}\nSQL:"}]}],
                    "generationConfig": {"temperature": 0.0},
                }
                resp = httpx.post(url, json=payload, timeout=12.0)
                resp.raise_for_status()
                data = resp.json()
                raw_sql = data["candidates"][0]["content"]["parts"][0]["text"]
            elif provider == "groq":
                api_key = os.environ["GROQ_API_KEY"]
                resp = httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": natural_query},
                        ],
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                raw_sql = resp.json()["choices"][0]["message"]["content"]
            elif provider == "openai":
                api_key = os.environ["OPENAI_API_KEY"]
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": natural_query},
                        ],
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                raw_sql = resp.json()["choices"][0]["message"]["content"]

            if not raw_sql:
                return None

            validation = self.validator.validate(raw_sql)
            if not validation.is_valid:
                return None

            semantic_hint = self._compile_semantic(natural_query)
            return TextToSQLResult(
                natural_query=natural_query,
                sql=validation.sanitized_sql,
                engine_used=f"llm:{provider}",
                intent_summary=semantic_hint.intent_summary,
                suggested_chart=semantic_hint.suggested_chart,
                confidence=0.96,
                detected_entities=semantic_hint.detected_entities,
                validation=validation,
            )
        except Exception:
            return None

    def _compile_semantic(self, natural_query: str) -> TextToSQLResult:
        norm = normalize_text(natural_query)
        entities: dict[str, Any] = {"filters": [], "dimensions": [], "metrics": []}

        # 1. Extract WHERE filters
        where_clauses: list[str] = []
        needs_customers = False
        needs_items = False
        needs_products = False

        years = re.findall(r"\b(202[4-7])\b", norm)
        if len(years) == 1:
            yr = int(years[0])
            where_clauses.append(f"o.order_year = {yr}")
            entities["filters"].append(f"ano={yr}")
        elif len(years) >= 2:
            yr_list = ", ".join(sorted(set(years)))
            where_clauses.append(f"o.order_year IN ({yr_list})")
            entities["filters"].append(f"anos=[{yr_list}]")

        region_map = [
            (r"\bcentro[\s\-]?oeste\b", "Centro-Oeste"),
            (r"\bsudeste\b", "Sudeste"),
            (r"\bnordeste\b", "Nordeste"),
            (r"\bnorte\b", "Norte"),
            (r"\bsul\b", "Sul"),
        ]
        for pattern, region_val in region_map:
            if re.search(pattern, norm) and not re.search(r"por\s+regi", norm):
                where_clauses.append(f"c.region = '{region_val}'")
                needs_customers = True
                entities["filters"].append(f"região={region_val}")
                break

        matched_state = None
        for alias, code in STATE_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", norm):
                matched_state = code
                break
        if not matched_state:
            for token in re.findall(r"\b(?:em|estado|uf)\s+([a-z]{2})\b", norm):
                if token.upper() in STATE_CODES:
                    matched_state = token.upper()
                    break
        if matched_state:
            where_clauses.append(f"c.state = '{matched_state}'")
            needs_customers = True
            entities["filters"].append(f"estado={matched_state}")

        segment_map = [
            (r"\benterprise\b", "Enterprise"),
            (r"\bsmb\b|\bpequenas?\s+empresas?\b", "SMB"),
            (r"\bstartups?\b", "Startup"),
            (r"\bconsumers?\b|\bconsumidor(?:es)?\b", "Consumer"),
        ]
        for pattern, seg_val in segment_map:
            if re.search(pattern, norm) and not re.search(r"por\s+segmento", norm):
                where_clauses.append(f"c.segment = '{seg_val}'")
                needs_customers = True
                entities["filters"].append(f"segmento={seg_val}")
                break

        category_map = [
            (r"\bcloud\b|\binfra(?:estrutura)?\b", "Cloud & Infra"),
            (r"\bia\s*&\s*analytics\b|\binteligencia\s+artificial\b|\bia\b", "IA & Analytics"),
            (r"\bseguranca\b|\bcyber\b|\bsecurity\b", "Segurança"),
            (r"\bhardware\b", "Hardware Pro"),
            (r"\bdevtools\b|\bdev\s+tools\b", "DevTools"),
        ]
        for pattern, cat_val in category_map:
            if re.search(pattern, norm) and not re.search(r"por\s+categoria", norm):
                where_clauses.append(f"p.category = '{cat_val}'")
                needs_items = True
                needs_products = True
                entities["filters"].append(f"categoria={cat_val}")
                break

        payment_map = [
            (r"\bpix\b", "PIX"),
            (r"\bcartao(?:\s+de\s+credito)?\b", "Cartão de Crédito"),
            (r"\bboleto\b", "Boleto Corporativo"),
            (r"\btransferencia\b", "Transferência"),
        ]
        for pattern, pay_val in payment_map:
            if re.search(pattern, norm) and not re.search(r"por\s+(?:metodo|forma|meio)?\s*(?:de\s+)?pagamento", norm):
                where_clauses.append(f"o.payment_method = '{pay_val}'")
                entities["filters"].append(f"pagamento={pay_val}")
                break

        channel_map = [
            (r"\bparceiros?\b", "Parceiros"),
            (r"\borganico\b", "Orgânico"),
            (r"\bpaid\s+ads\b|\banuncios\b|\bads\b", "Paid Ads"),
            (r"\bcanal\s+direto\b|\bvenda\s+direta\b", "Direto"),
        ]
        for pattern, chan_val in channel_map:
            if re.search(pattern, norm) and not re.search(r"por\s+canal", norm):
                where_clauses.append(f"o.channel = '{chan_val}'")
                entities["filters"].append(f"canal={chan_val}")
                break

        grouping_by_status = bool(re.search(r"\bpor\s+status\b|\bby\s+status\b|\bdistribuicao\s+de\s+status\b", norm))
        explicit_all_status = bool(re.search(r"\btodos\s+os\s+(?:pedidos|status)\b|\bqualquer\s+status\b", norm))

        if re.search(r"\bcancelad[oa]s?\b", norm) and not grouping_by_status:
            where_clauses.append("o.status = 'Cancelado'")
            entities["filters"].append("status=Cancelado")
        elif re.search(r"\bpendentes?\b", norm) and not grouping_by_status:
            where_clauses.append("o.status = 'Pendente'")
            entities["filters"].append("status=Pendente")
        elif not grouping_by_status and not explicit_all_status:
            where_clauses.append("o.status = 'Concluído'")
            entities["filters"].append("status=Concluído")

        # 2. Check special statistical intents: Distribution (Histogram) or Correlation (Scatter)
        is_distribution = bool(
            re.search(r"\b(distribuicao|histograma|faixas?\s+de\s+valor|dispersao\s+de\s+valores)\b", norm)
            and not grouping_by_status
            and not re.search(r"\bpor\s+(regiao|segmento|categoria|metodo|forma|pagamento|canal|mes|estado)\b", norm)
        )
        if is_distribution:
            from_sql = self._build_from_clause(needs_customers, needs_items, needs_products)
            where_sql = f"\nWHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            target_col = "o.profit_amount AS lucro_pedido" if "lucro" in norm else "o.total_amount AS valor_pedido"
            entities["metrics"].append("valor_pedido")
            sql = f"SELECT\n    {target_col}\n{from_sql}{where_sql}\nORDER BY o.order_id ASC\nLIMIT 500"
            return TextToSQLResult(
                natural_query=natural_query,
                sql=sql,
                engine_used="semantic-ast",
                intent_summary="Análise de distribuição estatística (Histograma)",
                suggested_chart="histogram",
                confidence=0.94,
                detected_entities=entities,
            )

        is_scatter = bool(
            re.search(r"\b(relacao\s+entre|correlacao|scatter|dispersao|versus|\bvs\b)\b", norm)
        )
        if is_scatter:
            if "quantidade" in norm or "itens" in norm:
                where_sql = f"\nWHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                from_sql = self._build_from_clause(needs_customers, True, needs_products)
                sql = (
                    "SELECT\n"
                    "    SUM(oi.quantity) AS quantidade_itens,\n"
                    "    ROUND(SUM(oi.subtotal), 2) AS valor_pedido,\n"
                    "    ROUND(SUM(oi.item_profit), 2) AS lucro_pedido\n"
                    f"{from_sql}{where_sql}\n"
                    "GROUP BY o.order_id\n"
                    "ORDER BY o.order_id ASC\n"
                    "LIMIT 400"
                )
            else:
                from_sql = self._build_from_clause(needs_customers, needs_items, needs_products)
                where_sql = f"\nWHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                sql = (
                    "SELECT\n"
                    "    o.discount_pct AS desconto_pct,\n"
                    "    o.total_amount AS valor_pedido,\n"
                    "    o.profit_amount AS lucro_pedido\n"
                    f"{from_sql}{where_sql}\n"
                    "ORDER BY o.order_id ASC\n"
                    "LIMIT 400"
                )
            entities["metrics"].extend(["eixo_x", "valor_pedido"])
            return TextToSQLResult(
                natural_query=natural_query,
                sql=sql,
                engine_used="semantic-ast",
                intent_summary="Análise de correlação multivariada (Scatter Plot)",
                suggested_chart="scatter",
                confidence=0.93,
                detected_entities=entities,
            )

        # 3. Extract Dimensions (GROUP BY) ordered by first occurrence in text
        dimension_specs = [
            ("mes", r"\b(por\s+mes|mensal|mensais|evolucao|tendencia|serie\s+temporal|ao\s+longo\s+do\s+tempo|monthly|month)\b", "o.order_month", "mes", False, False, False),
            ("ano", r"\b(por\s+ano|anual|anuais|yearly)\b", "o.order_year", "ano", False, False, False),
            ("produto", r"(?<!categoria\sde\s)(?<!categorias\sde\s)\b(produtos?|products?)\b", "p.product_name", "produto", False, True, True),
            ("categoria", r"\b(por\s+categorias?|categorias?|categories|category)\b", "p.category", "categoria", False, True, True),
            ("cliente", r"\b(por\s+clientes?|(?:top\s+)?\d+\s+clientes?|maiores\s+clientes?|melhores\s+clientes?|clientes?\s+com\s+maior|ranking\s+de\s+clientes?)\b", "c.customer_name", "cliente", True, False, False),
            ("regiao", r"\b(por\s+regi(?:ao|oes)|regi(?:ao|oes)|regional|regions?)\b", "c.region", "regiao", True, False, False),
            ("estado", r"\b(por\s+estados?|por\s+uf|estados?|states?)\b", "c.state", "estado", True, False, False),
            ("segmento", r"\b(por\s+segmentos?|segmentos?|segments?)\b", "c.segment", "segmento", True, False, False),
            ("metodo_pagamento", r"\b(pagamentos?|formas?\s+de\s+pagamento|metodos?\s+de\s+pagamento|meios?\s+de\s+pagamento|payment)\b", "o.payment_method", "metodo_pagamento", False, False, False),
            ("canal", r"\b(por\s+cana(?:l|is)|cana(?:l|is)\s+de\s+(?:aquisicao|venda)|channels?)\b", "o.channel", "canal", False, False, False),
            ("status", r"\b(por\s+status|status\s+dos\s+pedidos|situacao)\b", "o.status", "status", False, False, False),
        ]

        matched_dims: list[tuple[int, str, str, str]] = []
        for dim_key, pattern, col_expr, alias, req_c, req_i, req_p in dimension_specs:
            if dim_key == "regiao" and any(f.startswith("região=") for f in entities["filters"]) and not re.search(r"por\s+regi", norm):
                continue
            if dim_key == "segmento" and any(f.startswith("segmento=") for f in entities["filters"]) and not re.search(r"por\s+segmento", norm):
                continue
            if dim_key == "categoria" and any(f.startswith("categoria=") for f in entities["filters"]) and not re.search(r"por\s+categoria", norm):
                continue
            if dim_key == "metodo_pagamento" and any(f.startswith("pagamento=") for f in entities["filters"]) and not re.search(r"por\s+(?:metodo|forma|meio)?\s*(?:de\s+)?pagamento", norm):
                continue
            if dim_key == "canal" and any(f.startswith("canal=") for f in entities["filters"]) and not re.search(r"por\s+canal", norm):
                continue
            if dim_key == "estado" and any(f.startswith("estado=") for f in entities["filters"]) and not re.search(r"por\s+estado", norm):
                continue

            m = re.search(pattern, norm)
            if m:
                matched_dims.append((m.start(), dim_key, col_expr, alias))
                needs_customers = needs_customers or req_c
                needs_items = needs_items or req_i
                needs_products = needs_products or req_p

        matched_dims.sort(key=lambda x: x[0])
        selected_dims = matched_dims[:2]
        for _, dim_key, _, _ in selected_dims:
            entities["dimensions"].append(dim_key)

        # 4. Extract Metrics (Grain-aware: item-level vs order-level)
        item_grain = needs_items or needs_products
        rev_expr = "ROUND(SUM(oi.subtotal), 2)" if item_grain else "ROUND(SUM(o.total_amount), 2)"
        profit_expr = "ROUND(SUM(oi.item_profit), 2)" if item_grain else "ROUND(SUM(o.profit_amount), 2)"
        orders_expr = "COUNT(DISTINCT o.order_id)" if item_grain else "COUNT(o.order_id)"
        avg_ticket_expr = (
            "ROUND(SUM(oi.subtotal) * 1.0 / COUNT(DISTINCT o.order_id), 2)"
            if item_grain
            else "ROUND(AVG(o.total_amount), 2)"
        )
        margin_expr = (
            "ROUND(SUM(oi.item_profit) * 100.0 / NULLIF(SUM(oi.subtotal), 0), 2)"
            if item_grain
            else "ROUND(SUM(o.profit_amount) * 100.0 / NULLIF(SUM(o.total_amount), 0), 2)"
        )

        metric_candidates: list[tuple[int, str, str]] = []

        def check_metric(pattern: str, expr: str, alias: str, requires_items: bool = False, requires_cust: bool = False) -> None:
            nonlocal needs_items, needs_customers, item_grain
            m = re.search(pattern, norm)
            if m:
                if requires_items and not item_grain:
                    needs_items = True
                if requires_cust:
                    needs_customers = True
                metric_candidates.append((m.start(), expr, alias))

        wants_qty = bool(re.search(r"\b(quantidade|unidades|itens\s+vendidos|volume\s+de\s+itens|mais\s+vendidos\s+em\s+quantidade)\b", norm))
        if wants_qty and not item_grain:
            needs_items = True
            item_grain = True
            rev_expr = "ROUND(SUM(oi.subtotal), 2)"
            profit_expr = "ROUND(SUM(oi.item_profit), 2)"
            orders_expr = "COUNT(DISTINCT o.order_id)"
            avg_ticket_expr = "ROUND(SUM(oi.subtotal) * 1.0 / COUNT(DISTINCT o.order_id), 2)"
            margin_expr = "ROUND(SUM(oi.item_profit) * 100.0 / NULLIF(SUM(o.total_amount), 0), 2)"

        check_metric(r"\b(receita|faturamento|vendas|valor\s+total|revenue|sales)\b", rev_expr, "receita_total")
        check_metric(r"(?<!margem\sde\s)\b(lucro|lucrativos?|lucratividade|profit)\b", profit_expr, "lucro_total")
        check_metric(r"\b(margem(?:\s+de\s+lucro)?|margin)\b", margin_expr, "margem_pct")
        check_metric(r"\b(ticket\s+medio|valor\s+medio|media\s+por\s+pedido|average\s+order)\b", avg_ticket_expr, "ticket_medio")
        if wants_qty:
            m_qty = re.search(r"\b(quantidade|unidades|itens\s+vendidos|volume\s+de\s+itens|mais\s+vendidos)\b", norm)
            metric_candidates.append((m_qty.start() if m_qty else 0, "SUM(oi.quantity)", "quantidade_vendida"))
        check_metric(
            r"\b(quantos\s+pedidos|numero\s+de\s+pedidos|total\s+de\s+pedidos|qtd\s+de\s+pedidos|pedidos|orders)\b",
            orders_expr,
            "total_pedidos",
        )
        check_metric(r"\b(clientes\s+unicos|total\s+de\s+clientes|quantos\s+clientes)\b", "COUNT(DISTINCT o.customer_id)", "clientes_unicos")
        check_metric(r"\b(desconto\s+medio|media\s+de\s+desconto)\b", "ROUND(AVG(o.discount_pct), 2)", "desconto_medio_pct")

        if len(metric_candidates) > 1 and any(alias != "total_pedidos" for _, _, alias in metric_candidates):
            explicit_order_count = bool(
                re.search(r"\b(quantos\s+pedidos|numero\s+de\s+pedidos|total\s+de\s+pedidos|volume\s+de\s+pedidos|pedidos\s+e\s+|e\s+pedidos)\b", norm)
            )
            if not explicit_order_count:
                metric_candidates = [mc for mc in metric_candidates if mc[2] != "total_pedidos"]

        metric_candidates.sort(key=lambda x: x[0])

        if not metric_candidates:
            metric_candidates.append((0, rev_expr, "receita_total"))
            if any(d[1] in {"produto", "categoria"} for d in selected_dims):
                metric_candidates.append((1, "SUM(oi.quantity)", "quantidade_vendida"))

        for _, _, alias in metric_candidates:
            entities["metrics"].append(alias)

        # 5. Extract Top-N / Limit & Sort Direction
        top_n: int | None = None
        top_match = re.search(r"\b(?:top|primeiros?|maiores|melhores|piores|menores)\s+(\d{1,3})\b", norm)
        if not top_match:
            top_match = re.search(r"\b(\d{1,3})\s+(?:maiores|melhores|primeiros|produtos|clientes)\b", norm)
        if top_match:
            top_n = max(1, min(100, int(top_match.group(1))))
            entities["top_n"] = top_n
        elif any(d[1] in {"produto", "cliente"} for d in selected_dims):
            top_n = 10
            entities["top_n"] = 10

        ascending = bool(re.search(r"\b(piores|menores|menos\s+vendidos)\b", norm))

        # 6. Assemble SQL Statement
        select_parts: list[str] = []
        group_cols: list[str] = []
        for _, _, col_expr, alias in selected_dims:
            select_parts.append(f"    {col_expr} AS {alias}")
            group_cols.append(col_expr)

        for _, expr, alias in metric_candidates:
            select_parts.append(f"    {expr} AS {alias}")

        from_sql = self._build_from_clause(needs_customers, needs_items, needs_products)
        where_sql = f"\nWHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        group_sql = f"\nGROUP BY {', '.join(group_cols)}" if group_cols else ""

        order_sql = ""
        if selected_dims and selected_dims[0][1] in {"mes", "ano"}:
            time_alias = selected_dims[0][3]
            order_sql = f"\nORDER BY {time_alias} ASC"
        elif selected_dims:
            primary_metric_alias = metric_candidates[0][2]
            direction = "ASC" if ascending else "DESC"
            order_sql = f"\nORDER BY {primary_metric_alias} {direction}"

        limit_val = top_n if top_n is not None else 100
        limit_sql = f"\nLIMIT {limit_val}" if selected_dims or top_n else "\nLIMIT 1"

        sql = "SELECT\n" + ",\n".join(select_parts) + f"\n{from_sql}{where_sql}{group_sql}{order_sql}{limit_sql}"

        suggested_chart = self._infer_chart_suggestion(norm, selected_dims, metric_candidates, top_n)
        dims_label = ", ".join(entities["dimensions"]) if entities["dimensions"] else "agregação global"
        metrics_label = ", ".join(entities["metrics"])
        intent_summary = f"Consulta analítica de [{metrics_label}] agrupada por [{dims_label}]"

        return TextToSQLResult(
            natural_query=natural_query,
            sql=sql,
            engine_used="semantic-ast",
            intent_summary=intent_summary,
            suggested_chart=suggested_chart,
            confidence=0.95 if selected_dims else 0.90,
            detected_entities=entities,
        )

    @staticmethod
    def _build_from_clause(needs_customers: bool, needs_items: bool, needs_products: bool) -> str:
        clauses = ["FROM orders o"]
        if needs_customers:
            clauses.append("JOIN customers c ON o.customer_id = c.customer_id")
        if needs_items or needs_products:
            clauses.append("JOIN order_items oi ON o.order_id = oi.order_id")
        if needs_products:
            clauses.append("JOIN products p ON oi.product_id = p.product_id")
        return "\n".join(clauses)

    @staticmethod
    def _infer_chart_suggestion(
        norm: str,
        selected_dims: list[tuple[int, str, str, str]],
        metrics: list[tuple[int, str, str]],
        top_n: int | None,
    ) -> str:
        if re.search(r"\b(pizza|donut|rosca|participacao|share|proporcao)\b", norm):
            return "donut"
        if re.search(r"\b(linha|tendencia|evolucao|serie\s+temporal)\b", norm):
            return "line"
        if not selected_dims:
            return "kpi"
        primary_dim = selected_dims[0][1]
        if primary_dim in {"mes", "ano"}:
            return "line"
        if primary_dim in {"metodo_pagamento", "status"} and len(metrics) == 1:
            return "donut"
        if primary_dim in {"produto", "cliente", "estado"} or (top_n and top_n >= 6):
            return "hbar"
        return "bar"
