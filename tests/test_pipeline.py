"""Automated end-to-end test suite for SQLPulse Text-to-SQL, Validator, Pandas/Matplotlib & Benchmark."""

from __future__ import annotations

import base64
import unittest

from fastapi.testclient import TestClient

from app.benchmark import BenchmarkRunner
from app.database import get_database_summary, init_and_seed_db, resolve_db_path
from app.main import app
from app.pipeline import AnalyticsPipeline
from app.validator import SQLValidator


class SQLPulsePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db_path = resolve_db_path()
        init_and_seed_db(cls.db_path)
        cls.validator = SQLValidator(db_path=cls.db_path)
        cls.pipeline = AnalyticsPipeline(db_path=cls.db_path)
        cls.client = TestClient(app)

    def test_01_database_seeded_correctly(self) -> None:
        summary = get_database_summary(self.db_path)
        table_counts = {t["table"]: t["row_count"] for t in summary["tables"]}
        self.assertEqual(table_counts["products"], 20)
        self.assertEqual(table_counts["customers"], 320)
        self.assertEqual(table_counts["orders"], 1850)
        self.assertGreater(table_counts["order_items"], 3000)

    def test_02_sql_validator_blocks_unsafe_and_invalid_queries(self) -> None:
        res_drop = self.validator.validate("DROP TABLE orders;")
        self.assertFalse(res_drop.is_valid)

        res_inj = self.validator.validate("SELECT * FROM orders LIMIT 2; DELETE FROM orders;")
        self.assertFalse(res_inj.is_valid)

        res_col = self.validator.validate("SELECT non_existent_col FROM orders;")
        self.assertFalse(res_col.is_valid)

        res_cte = self.validator.validate(
            "WITH t AS (SELECT region, COUNT(*) AS c FROM customers GROUP BY region) SELECT * FROM t"
        )
        self.assertTrue(res_cte.is_valid)
        self.assertTrue(len(res_cte.query_plan) > 0)
        self.assertTrue(res_cte.auto_limited)

    def test_03_text_to_sql_pandas_and_matplotlib_png(self) -> None:
        out = self.pipeline.run_from_text("Receita e lucro mensal em 2026", render_chart=True)
        self.assertTrue(out.success)
        self.assertEqual(out.chart_type, "line")
        self.assertEqual(out.row_count, 12)
        self.assertIn("participacao_pct", out.columns)
        self.assertIn("variacao_mom_pct", out.columns)
        self.assertIsNotNone(out.chart_base64)

        raw_png = base64.b64decode(out.chart_base64 or "")
        self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_04_controlled_benchmark_accuracy_latency_consistency(self) -> None:
        runner = BenchmarkRunner(db_path=self.db_path)
        report = runner.run_suite(iterations=3, mode="semantic")
        summary = report["summary"]

        self.assertEqual(summary["total_cases"], 16)
        self.assertEqual(summary["valid_sql_rate_pct"], 100.0)
        self.assertEqual(summary["execution_accuracy_pct"], 100.0)
        self.assertEqual(summary["consistency_pct"], 100.0)
        self.assertLessEqual(summary["latency_p50_ms"], summary["latency_p95_ms"])
        self.assertGreater(len(report["telemetry_chart_base64"]), 1000)

    def test_05_fastapi_endpoints(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("SQLPulse", r_home.text)

        r_query = self.client.post("/api/query", json={"query": "Top 5 produtos mais lucrativos no Sudeste"})
        self.assertEqual(r_query.status_code, 200)
        body = r_query.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["row_count"], 5)

        r_guard = self.client.post("/api/sql", json={"sql": "DELETE FROM orders;"})
        self.assertEqual(r_guard.status_code, 200)
        self.assertFalse(r_guard.json()["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
