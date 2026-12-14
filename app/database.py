"""Relational SQLite database manager and deterministic synthetic data seeder."""

from __future__ import annotations

import os
import random
import sqlite3
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def resolve_db_path() -> Path:
    """Resolve a writable SQLite path for local dev and Render containers."""
    env_path = os.getenv("DATABASE_PATH")
    if env_path:
        target = Path(env_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    try:
        DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
        probe = DEFAULT_DATA_DIR / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return DEFAULT_DATA_DIR / "analytics.db"
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "sqlpulse_analytics.db"
        return fallback


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment TEXT NOT NULL,
    region TEXT NOT NULL,
    state TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    unit_cost REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    order_month TEXT NOT NULL,
    order_year INTEGER NOT NULL,
    payment_method TEXT NOT NULL,
    channel TEXT NOT NULL,
    status TEXT NOT NULL,
    discount_pct REAL NOT NULL,
    total_amount REAL NOT NULL,
    profit_amount REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    subtotal REAL NOT NULL,
    item_profit REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE INDEX IF NOT EXISTS idx_customers_region ON customers(region);
CREATE INDEX IF NOT EXISTS idx_customers_segment ON customers(segment);
CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_orders_date ON orders(order_date);
CREATE INDEX IF NOT EXISTS idx_orders_month ON orders(order_month);
CREATE INDEX IF NOT EXISTS idx_orders_year ON orders(order_year);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id);
CREATE INDEX IF NOT EXISTS idx_items_product ON order_items(product_id);
"""

PRODUCT_CATALOG = [
    (1, "Cluster Kubernetes Enterprise", "Cloud & Infra", 4200.0, 2350.0),
    (2, "Storage NVMe Distribuído", "Cloud & Infra", 1850.0, 980.0),
    (3, "CDN Edge Global Pro", "Cloud & Infra", 1290.0, 540.0),
    (4, "Gateway Serverless Mesh", "Cloud & Infra", 980.0, 410.0),
    (5, "Motor Text-to-SQL Neural", "IA & Analytics", 3600.0, 1420.0),
    (6, "Lakehouse BI Connector", "IA & Analytics", 2450.0, 990.0),
    (7, "Feature Store Real-Time", "IA & Analytics", 3100.0, 1280.0),
    (8, "AutoML Forecasting Suite", "IA & Analytics", 2790.0, 1150.0),
    (9, "Zero-Trust IAM Shield", "Segurança", 2150.0, 820.0),
    (10, "SIEM Threat Radar 360", "Segurança", 3400.0, 1490.0),
    (11, "WAF & DDoS Armor", "Segurança", 1650.0, 640.0),
    (12, "Vault Secrets Manager", "Segurança", 1190.0, 430.0),
    (13, "Workstation Dev Xeon", "Hardware Pro", 6800.0, 4650.0),
    (14, "Switch Fibra 40GbE", "Hardware Pro", 5200.0, 3550.0),
    (15, "Appliance GPU Edge Node", "Hardware Pro", 8900.0, 6100.0),
    (16, "Terminal Rack Smart UPS", "Hardware Pro", 3100.0, 2080.0),
    (17, "CI/CD Pipeline Turbo", "DevTools", 1450.0, 490.0),
    (18, "APM Telemetry Tracing", "DevTools", 1920.0, 680.0),
    (19, "Code Review Copilot Team", "DevTools", 1580.0, 520.0),
    (20, "Schema Registry Cloud", "DevTools", 990.0, 340.0),
]

REGION_STATES = {
    "Sudeste": ["SP", "RJ", "MG", "ES"],
    "Sul": ["PR", "RS", "SC"],
    "Nordeste": ["BA", "PE", "CE"],
    "Centro-Oeste": ["DF", "GO"],
    "Norte": ["AM", "PA"],
}

COMPANY_PREFIXES = [
    "Nexus", "Vortex", "Quantum", "Aurea", "Pulse", "Stratos", "Nova",
    "Hyperion", "Vertex", "Horizon", "Atlas", "Orion", "Sigma", "Vector",
    "Kronos", "Zenith", "Lumen", "Helios", "Prisma", "Core",
]
COMPANY_SUFFIXES = [
    "Tech", "Data", "Labs", "Systems", "Cloud", "Digital", "Analytics",
    "Solutions", "Bank", "Logistics", "Health", "Retail", "Group", "Ventures",
]


def get_connection(db_path: Path | None = None, read_only: bool = False) -> sqlite3.Connection:
    """Return a SQLite connection; supports strict URI read-only mode for user queries."""
    target = db_path or resolve_db_path()
    if read_only:
        uri = f"file:{target.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_and_seed_db(db_path: Path | None = None, force_reseed: bool = False) -> dict[str, Any]:
    """Initialize relational schema and populate deterministic dataset if empty."""
    target = db_path or resolve_db_path()
    conn = get_connection(target, read_only=False)
    try:
        cur = conn.cursor()
        cur.executescript(SCHEMA_SQL)

        if force_reseed:
            cur.executescript(
                "DELETE FROM order_items; DELETE FROM orders; DELETE FROM products; DELETE FROM customers;"
            )

        existing_orders = cur.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if existing_orders > 0:
            return get_database_summary(target)

        rng = random.Random(42)

        # 1. Seed Products
        cur.executemany(
            "INSERT INTO products (product_id, product_name, category, unit_price, unit_cost) VALUES (?, ?, ?, ?, ?)",
            PRODUCT_CATALOG,
        )

        # 2. Seed Customers (320 organizations across regions & segments)
        segments = ["Enterprise", "SMB", "Startup", "Consumer"]
        segment_weights = [0.24, 0.36, 0.25, 0.15]
        regions = list(REGION_STATES.keys())
        region_weights = [0.44, 0.21, 0.17, 0.11, 0.07]

        customers_rows = []
        base_signup = date(2024, 1, 1)
        for cid in range(1, 321):
            prefix = COMPANY_PREFIXES[(cid * 7 + rng.randint(0, 5)) % len(COMPANY_PREFIXES)]
            suffix = COMPANY_SUFFIXES[(cid * 3 + rng.randint(0, 5)) % len(COMPANY_SUFFIXES)]
            name = f"{prefix} {suffix} #{cid:03d}"
            segment = rng.choices(segments, weights=segment_weights, k=1)[0]
            region = rng.choices(regions, weights=region_weights, k=1)[0]
            state_choices = REGION_STATES[region]
            state = state_choices[0] if rng.random() < 0.52 else rng.choice(state_choices)
            signup_dt = base_signup + timedelta(days=rng.randint(0, 420))
            customers_rows.append((cid, name, segment, region, state, signup_dt.isoformat()))

        cur.executemany(
            "INSERT INTO customers (customer_id, customer_name, segment, region, state, signup_date) VALUES (?, ?, ?, ?, ?, ?)",
            customers_rows,
        )

        # 3. Seed Orders & Order Items (1,850 orders across 2025-01 to 2026-12)
        payment_methods = ["PIX", "Cartão de Crédito", "Boleto Corporativo", "Transferência"]
        payment_weights = [0.38, 0.30, 0.20, 0.12]
        channels = ["Direto", "Parceiros", "Orgânico", "Paid Ads"]
        channel_weights = [0.34, 0.26, 0.22, 0.18]
        statuses = ["Concluído", "Pendente", "Cancelado"]
        status_weights = [0.84, 0.09, 0.07]

        segment_qty_boost = {"Enterprise": 3, "SMB": 2, "Startup": 1, "Consumer": 1}

        orders_rows = []
        items_rows = []
        item_id = 1
        start_date = date(2025, 1, 1)

        for oid in range(1, 1851):
            progress = (oid - 1) / 1850.0
            day_offset = min(729, int(progress * 715 + rng.randint(0, 18)))
            order_dt = start_date + timedelta(days=day_offset)
            order_month = order_dt.strftime("%Y-%m")
            order_year = order_dt.year

            cust = customers_rows[rng.randint(0, len(customers_rows) - 1)]
            cid, _, cust_segment, _, _, _ = cust

            payment = rng.choices(payment_methods, weights=payment_weights, k=1)[0]
            channel = rng.choices(channels, weights=channel_weights, k=1)[0]
            status = rng.choices(statuses, weights=status_weights, k=1)[0]
            discount_pct = round(rng.choice([0.0, 0.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0]), 2)

            num_items = rng.randint(1, 3)
            chosen_products = rng.sample(PRODUCT_CATALOG, k=num_items)

            order_total = 0.0
            order_profit = 0.0

            for prod in chosen_products:
                pid, _, _, u_price, u_cost = prod
                base_qty = rng.randint(1, 3) + (1 if cust_segment == "Enterprise" and rng.random() < 0.6 else 0)
                qty = max(1, base_qty + (segment_qty_boost[cust_segment] - 1 if rng.random() < 0.35 else 0))
                effective_price = round(u_price * (1.0 - discount_pct / 100.0), 2)
                subtotal = round(effective_price * qty, 2)
                profit = round((effective_price - u_cost) * qty, 2)

                items_rows.append((item_id, oid, pid, qty, effective_price, subtotal, profit))
                item_id += 1
                order_total += subtotal
                order_profit += profit

            orders_rows.append(
                (
                    oid,
                    cid,
                    order_dt.isoformat(),
                    order_month,
                    order_year,
                    payment,
                    channel,
                    status,
                    discount_pct,
                    round(order_total, 2),
                    round(order_profit, 2),
                )
            )

        cur.executemany(
            """
            INSERT INTO orders (
                order_id, customer_id, order_date, order_month, order_year,
                payment_method, channel, status, discount_pct, total_amount, profit_amount
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            orders_rows,
        )
        cur.executemany(
            """
            INSERT INTO order_items (
                item_id, order_id, product_id, quantity, unit_price, subtotal, item_profit
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            items_rows,
        )
        conn.commit()
    finally:
        conn.close()

    return get_database_summary(target)


def get_database_summary(db_path: Path | None = None) -> dict[str, Any]:
    """Introspect live SQLite tables, columns, row counts, and sample values for UI & LLM context."""
    target = db_path or resolve_db_path()
    conn = get_connection(target, read_only=True)
    try:
        cur = conn.cursor()
        tables_info = []
        for table_name in ("customers", "products", "orders", "order_items"):
            count = cur.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            cols_raw = cur.execute(f"PRAGMA table_info({table_name})").fetchall()
            columns = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "pk": bool(row["pk"]),
                }
                for row in cols_raw
            ]
            tables_info.append(
                {
                    "table": table_name,
                    "row_count": count,
                    "columns": columns,
                }
            )
        kpis = cur.execute(
            """
            SELECT
                COUNT(*) AS total_orders,
                ROUND(SUM(CASE WHEN status = 'Concluído' THEN total_amount ELSE 0 END), 2) AS net_revenue,
                ROUND(SUM(CASE WHEN status = 'Concluído' THEN profit_amount ELSE 0 END), 2) AS net_profit,
                MIN(order_date) AS min_date,
                MAX(order_date) AS max_date
            FROM orders
            """
        ).fetchone()

        return {
            "database_engine": "SQLite 3 (Normalized Relational Schema)",
            "tables": tables_info,
            "overview": dict(kpis) if kpis else {},
        }
    finally:
        conn.close()


def build_schema_prompt_context() -> str:
    """Compact DDL context string used by Text-to-SQL LLM prompts."""
    return (
        "SQLite tables:\n"
        "- customers(customer_id PK, customer_name, segment ['Enterprise','SMB','Startup','Consumer'], "
        "region ['Sudeste','Sul','Nordeste','Centro-Oeste','Norte'], state ['SP','RJ','MG','ES','PR','RS','SC','BA','PE','CE','DF','GO','AM','PA'], signup_date 'YYYY-MM-DD')\n"
        "- products(product_id PK, product_name, category ['Cloud & Infra','IA & Analytics','Segurança','Hardware Pro','DevTools'], unit_price, unit_cost)\n"
        "- orders(order_id PK, customer_id FK->customers, order_date 'YYYY-MM-DD', order_month 'YYYY-MM', order_year INT [2025,2026], "
        "payment_method ['PIX','Cartão de Crédito','Boleto Corporativo','Transferência'], channel ['Direto','Parceiros','Orgânico','Paid Ads'], "
        "status ['Concluído','Pendente','Cancelado'], discount_pct, total_amount, profit_amount)\n"
        "- order_items(item_id PK, order_id FK->orders, product_id FK->products, quantity, unit_price, subtotal, item_profit)\n"
    )
