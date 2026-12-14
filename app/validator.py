"""Multi-layer SQL security, syntax, and execution-plan validator."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from app.database import get_connection

FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "GRANT",
    "REVOKE",
    "LOAD_EXTENSION",
}

FORBIDDEN_CATALOGS = {
    "SQLITE_MASTER",
    "SQLITE_SCHEMA",
    "SQLITE_TEMP_MASTER",
    "SQLITE_TEMP_SCHEMA",
}

ALLOWED_TABLES = {"customers", "products", "orders", "order_items"}


@dataclass
class SQLValidationResult:
    is_valid: bool
    sanitized_sql: str
    original_sql: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    query_plan: list[str] = field(default_factory=list)
    referenced_tables: list[str] = field(default_factory=list)
    auto_limited: bool = False


def _strip_code_fences(raw_sql: str) -> str:
    text = raw_sql.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    return text


def _strip_comments_and_mask_literals(sql: str) -> tuple[str, str, str | None]:
    """
    Remove SQL comments while preserving string literals, and produce a masked string
    (literals blanked out) for safe token scanning.
    Returns (cleaned_sql, masked_sql, quote_error).
    """
    cleaned: list[str] = []
    masked: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if not in_single and not in_double:
            if ch == "-" and nxt == "-":
                i += 2
                while i < n and sql[i] != "\n":
                    i += 1
                continue
            if ch == "/" and nxt == "*":
                i += 2
                closed = False
                while i + 1 < n:
                    if sql[i] == "*" and sql[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "", "", "Comentário de bloco /* ... */ não fechado."
                cleaned.append(" ")
                masked.append(" ")
                continue

            if ch == "'":
                in_single = True
                cleaned.append(ch)
                masked.append("'")
                i += 1
                continue
            if ch == '"':
                in_double = True
                cleaned.append(ch)
                masked.append('"')
                i += 1
                continue

            cleaned.append(ch)
            masked.append(ch)
            i += 1
        elif in_single:
            cleaned.append(ch)
            if ch == "'" and nxt == "'":
                cleaned.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
                masked.append("'")
            else:
                masked.append(" ")
            i += 1
        elif in_double:
            cleaned.append(ch)
            if ch == '"' and nxt == '"':
                cleaned.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
                masked.append('"')
            else:
                masked.append(ch)
            i += 1

    if in_single or in_double:
        return "", "", "Literal de string com aspas não fechadas na consulta SQL."

    return "".join(cleaned).strip(), "".join(masked).strip(), None


class SQLValidator:
    """Validates SQL safety (read-only DML/DDL guard), syntax, and SQLite execution plan."""

    def __init__(self, db_path: Path | None = None, max_rows: int = 500) -> None:
        self.db_path = db_path
        self.max_rows = max_rows

    def validate(self, raw_sql: str) -> SQLValidationResult:
        if not raw_sql or not raw_sql.strip():
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql="",
                original_sql=raw_sql or "",
                errors=["A consulta SQL está vazia."],
            )

        unfenced = _strip_code_fences(raw_sql)
        cleaned, masked, quote_err = _strip_comments_and_mask_literals(unfenced)
        if quote_err:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=unfenced,
                original_sql=raw_sql,
                errors=[quote_err],
            )

        while cleaned.endswith(";"):
            cleaned = cleaned[:-1].rstrip()
            masked = masked[:-1].rstrip()

        if ";" in masked:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=["Múltiplas instruções SQL (stacked queries com ';') são bloqueadas por segurança."],
            )

        if not cleaned:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql="",
                original_sql=raw_sql,
                errors=["Nenhuma instrução SQL válida encontrada após remoção de comentários."],
            )

        depth = 0
        for ch in masked:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return SQLValidationResult(
                        is_valid=False,
                        sanitized_sql=cleaned,
                        original_sql=raw_sql,
                        errors=["Parênteses desbalanceados na consulta SQL."],
                    )
        if depth != 0:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=["Parênteses não fechados na consulta SQL."],
            )

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", masked)
        if not tokens:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=["Consulta SQL malformada."],
            )

        upper_tokens = [t.upper() for t in tokens]
        first_kw = upper_tokens[0]
        if first_kw not in {"SELECT", "WITH"}:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=[
                    f"Operação '{first_kw}' bloqueada: apenas consultas analíticas de leitura (SELECT / WITH) são permitidas."
                ],
            )

        blocked_found = [kw for kw in upper_tokens if kw in FORBIDDEN_KEYWORDS]
        if blocked_found:
            unique_blocked = ", ".join(sorted(set(blocked_found)))
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=[f"Comandos mutáveis ou administrativos bloqueados pelo guardião SQL: {unique_blocked}."],
            )

        catalog_found = [cat for cat in upper_tokens if cat in FORBIDDEN_CATALOGS]
        if catalog_found:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=["Acesso direto às tabelas internas de catálogo do SQLite é bloqueado."],
            )

        referenced = sorted({t.lower() for t in tokens if t.lower() in ALLOWED_TABLES})

        warnings: list[str] = []
        auto_limited = False
        if "LIMIT" not in upper_tokens:
            cleaned = f"{cleaned}\nLIMIT {self.max_rows}"
            auto_limited = True
            warnings.append(f"Cláusula LIMIT {self.max_rows} aplicada automaticamente para proteção de memória.")

        query_plan: list[str] = []
        conn = get_connection(self.db_path, read_only=True)
        try:
            plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {cleaned}").fetchall()
            for row in plan_rows:
                detail = row["detail"] if "detail" in row.keys() else str(tuple(row)[-1])
                query_plan.append(detail)
        except sqlite3.Error as exc:
            return SQLValidationResult(
                is_valid=False,
                sanitized_sql=cleaned,
                original_sql=raw_sql,
                errors=[f"Erro de schema ou sintaxe SQL detectado na pré-validação: {exc}"],
                referenced_tables=referenced,
            )
        finally:
            conn.close()

        return SQLValidationResult(
            is_valid=True,
            sanitized_sql=cleaned,
            original_sql=raw_sql,
            warnings=warnings,
            query_plan=query_plan,
            referenced_tables=referenced,
            auto_limited=auto_limited,
        )
