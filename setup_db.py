#!/usr/bin/env python3
"""
Creates the financial_db PostgreSQL database, applies the schema,
and seeds it with NovaTech Inc. sample data (2022–2024, quarterly).

Run: python setup_db.py
"""

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from pathlib import Path
from src.config import DATABASE_URL

SCHEMA_FILE = Path(__file__).parent / "data" / "schema.sql"

# ---------------------------------------------------------------------------
# Seed data — NovaTech Inc. (all figures in thousands USD)
# ---------------------------------------------------------------------------
COMPANY = {
    "name": "NovaTech Inc.",
    "ticker": "NVTK",
    "sector": "Enterprise SaaS",
    "founded_year": 2011,
}

# (year, quarter, revenue, cost_of_revenue, gross_profit, opex, ebitda, net_income, users, employees)
METRICS = [
    # 2022
    (2022, "Q1", 232_100, 84_600, 147_500, 198_400, 22_000, -38_200, 9_800_000,  3_100),
    (2022, "Q2", 248_300, 90_100, 158_200, 206_900, 28_100, -33_600, 10_200_000, 3_180),
    (2022, "Q3", 262_800, 93_400, 169_400, 213_200, 34_700, -27_800, 10_600_000, 3_240),
    (2022, "Q4", 273_800, 96_500, 177_300, 218_600, 40_200, -24_800, 11_100_000, 3_310),
    # 2023
    (2023, "Q1", 304_100, 99_800, 204_300, 226_400, 34_100,  -8_100, 11_900_000, 3_460),
    (2023, "Q2", 329_200, 104_200, 225_000, 234_800, 52_400,  12_600, 12_500_000, 3_540),
    (2023, "Q3", 353_600, 108_400, 245_200, 241_700, 66_900,  27_900, 13_100_000, 3_610),
    (2023, "Q4", 368_400, 109_700, 258_700, 246_300, 46_100,  19_800, 13_800_000, 3_680),
    # 2024
    (2024, "Q1", 398_200, 116_200, 282_000, 241_800, 61_300,  36_400, 14_200_000, 3_812),
    (2024, "Q2", 421_600, 121_500, 300_100, 245_400, 78_100,  54_200, 14_900_000, 3_901),
    (2024, "Q3", 448_900, 125_100, 323_800, 252_600, 91_200,  67_800, 15_400_000, 3_987),
]

# (year, quarter, segment_name, revenue, growth_yoy)
SEGMENTS = [
    # 2022
    (2022, "Q1", "Enterprise",  78_400, None),
    (2022, "Q1", "SMB",         98_800, None),
    (2022, "Q1", "Consumer",    54_900, None),
    (2022, "Q2", "Enterprise",  86_700, None),
    (2022, "Q2", "SMB",        103_100, None),
    (2022, "Q2", "Consumer",    58_500, None),
    (2022, "Q3", "Enterprise",  93_200, None),
    (2022, "Q3", "SMB",        107_800, None),
    (2022, "Q3", "Consumer",    61_800, None),
    (2022, "Q4", "Enterprise",  99_100, None),
    (2022, "Q4", "SMB",        112_500, None),
    (2022, "Q4", "Consumer",    62_200, None),
    # 2023
    (2023, "Q1", "Enterprise", 153_900, 96.30),
    (2023, "Q1", "SMB",         94_800, -4.00),
    (2023, "Q1", "Consumer",    55_400,  0.90),
    (2023, "Q2", "Enterprise", 172_800, 99.30),
    (2023, "Q2", "SMB",         96_700, -6.20),
    (2023, "Q2", "Consumer",    59_700,  2.00),
    (2023, "Q3", "Enterprise", 183_100, 96.50),
    (2023, "Q3", "SMB",         99_300, -7.90),
    (2023, "Q3", "Consumer",    71_200, 15.20),
    (2023, "Q4", "Enterprise", 194_200, 96.00),
    (2023, "Q4", "SMB",        109_100, -3.00),
    (2023, "Q4", "Consumer",    65_100,  4.70),
    # 2024
    (2024, "Q1", "Enterprise", 218_400, 41.90),
    (2024, "Q1", "SMB",        112_700, 18.90),
    (2024, "Q1", "Consumer",    67_100, 21.20),
    (2024, "Q2", "Enterprise", 238_500, 38.00),
    (2024, "Q2", "SMB",        118_300, 22.30),
    (2024, "Q2", "Consumer",    64_800,  8.50),
    (2024, "Q3", "Enterprise", 261_300, 42.70),
    (2024, "Q3", "SMB",        124_100, 24.90),
    (2024, "Q3", "Consumer",    63_500, -10.80),
]


def _parse_db_url(url: str):
    """
    Extract psycopg2 connect kwargs from a DATABASE_URL.
    Handles both TCP (postgresql://user:pass@host/db) and Unix socket
    (postgresql+psycopg2:///db?host=/var/run/postgresql) forms.
    """
    from urllib.parse import urlparse, parse_qs
    p = urlparse(url)
    qs = parse_qs(p.query)
    params: dict = {}
    # dbname: strip leading slash from path
    params["dbname"] = p.path.lstrip("/") or "financial_db"
    # host: prefer query-string ?host= (Unix socket path), then netloc hostname
    if "host" in qs:
        params["host"] = qs["host"][0]
    elif p.hostname:
        params["host"] = p.hostname
    if p.port:
        params["port"] = p.port
    if p.username:
        params["user"] = p.username
    if p.password:
        params["password"] = p.password
    return params


def create_database(params: dict):
    dbname = params["dbname"]
    conn_params = {k: v for k, v in params.items() if k != "dbname"}
    conn_params["dbname"] = "postgres"

    conn = psycopg2.connect(**conn_params)
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()
    cur.execute(f"SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
    if not cur.fetchone():
        cur.execute(f'CREATE DATABASE "{dbname}"')
        print(f"Created database: {dbname}")
    else:
        print(f"Database '{dbname}' already exists.")
    cur.close()
    conn.close()


def apply_schema(conn):
    schema_sql = SCHEMA_FILE.read_text()
    with conn.cursor() as cur:
        cur.execute(schema_sql)
    conn.commit()
    print("Schema applied.")


def seed_data(conn):
    with conn.cursor() as cur:
        # Company
        cur.execute(
            """INSERT INTO companies (name, ticker, sector, founded_year)
               VALUES (%(name)s, %(ticker)s, %(sector)s, %(founded_year)s)
               ON CONFLICT (ticker) DO UPDATE SET name = EXCLUDED.name
               RETURNING id""",
            COMPANY,
        )
        company_id = cur.fetchone()[0]

        # Financial metrics
        cur.executemany(
            """INSERT INTO financial_metrics
               (company_id, year, quarter, revenue, cost_of_revenue, gross_profit,
                operating_expenses, ebitda, net_income, user_count, employee_count)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (company_id, year, quarter) DO UPDATE SET
                   revenue            = EXCLUDED.revenue,
                   cost_of_revenue    = EXCLUDED.cost_of_revenue,
                   gross_profit       = EXCLUDED.gross_profit,
                   operating_expenses = EXCLUDED.operating_expenses,
                   ebitda             = EXCLUDED.ebitda,
                   net_income         = EXCLUDED.net_income,
                   user_count         = EXCLUDED.user_count,
                   employee_count     = EXCLUDED.employee_count""",
            [(company_id, *row) for row in METRICS],
        )

        # Segments
        cur.executemany(
            """INSERT INTO segments (company_id, year, quarter, segment_name, revenue, growth_yoy)
               VALUES (%s,%s,%s,%s,%s,%s)
               ON CONFLICT DO NOTHING""",
            [(company_id, *row) for row in SEGMENTS],
        )

    conn.commit()
    print(f"Seeded {len(METRICS)} quarterly metric rows and {len(SEGMENTS)} segment rows.")


def main():
    params = _parse_db_url(DATABASE_URL)
    create_database(params)

    conn = psycopg2.connect(**params)
    try:
        apply_schema(conn)
        seed_data(conn)
    finally:
        conn.close()

    print("\nDatabase setup complete. Run `python ingest_docs.py` next to load documents into Pinecone.")


if __name__ == "__main__":
    main()

# Seed data covers Q1 2022 through Q1 2025 (13 quarters)
