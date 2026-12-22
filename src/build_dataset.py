"""Session 2: turn the loaded data into one row per person, using only what was known at the cutoff.

    python src/build_dataset.py
"""
import sqlite3
import time
from pathlib import Path

import pandas as pd

from audit import SQL_DIR, write_report

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["02_billing_features.sql", "03_usage_features.sql", "04_model_table.sql"]


def check(conn):
    """Stop the build if any of these questions has an answer other than 0."""
    questions = {
        "people missing from or repeated in the table": """
            SELECT ABS((SELECT COUNT(*) FROM cohorts) - (SELECT COUNT(*) FROM model_table))
                 + (SELECT COUNT(*) FROM (SELECT 1 FROM model_table GROUP BY cohort, msno HAVING COUNT(*) > 1))""",
        "missing labels": "SELECT COUNT(*) FROM model_table WHERE is_churn IS NULL",
        "payments used from after the cutoff": "SELECT COUNT(*) FROM model_table WHERE last_txn_used > cutoff_date",
        "listening used from after the cutoff": "SELECT COUNT(*) FROM model_table WHERE last_log_used > cutoff_date",
        "dates not stored as YYYY-MM-DD text": """
            SELECT COUNT(*) FROM model_table
            WHERE cutoff_date NOT GLOB '????-??-??' OR last_txn_used NOT GLOB '????-??-??'
               OR last_log_used NOT GLOB '????-??-??'""",
        "main-analysis people not due in the target month": """
            SELECT COUNT(*) FROM model_table WHERE in_main_analysis = 1 AND days_to_expiry NOT BETWEEN 1 AND 31""",
    }
    for problem, query in questions.items():
        count = conn.execute(query).fetchone()[0]
        if count:
            raise SystemExit(f"STOPPED. {problem}: {count:,}")
    later = "SELECT COUNT(*) FROM raw_transactions t JOIN cohorts c ON c.msno = t.msno AND t.transaction_date > c.cutoff_date"
    if conn.execute(later).fetchone()[0] == 0:
        raise SystemExit("STOPPED. The raw data has no payments after the cutoff, so the date filter was never tested.")
    print("  all checks passed", flush=True)


def build_model_table(conn):
    for name in STEPS:
        started = time.time()
        conn.executescript((SQL_DIR / name).read_text(encoding="utf-8"))
        print(f"  {name}: {time.time() - started:.0f} seconds", flush=True)
    check(conn)
    table = pd.read_sql_query("SELECT * FROM model_table ORDER BY cohort, msno", conn)
    return table.drop(columns=["last_txn_used", "last_log_used"])


def main():
    db_path = ROOT / "data" / "processed" / "retention.db"
    if not db_path.exists():
        raise SystemExit("Run src/load_data.py first.")
    conn = sqlite3.connect(db_path)
    try:
        print("1/2 Building features (this can take a few minutes)", flush=True)
        table = build_model_table(conn)
        table.to_parquet(db_path.with_name("model_table.parquet"), index=False)
        print("2/2 Writing the group check", flush=True)
        write_report(conn, "05_group_check.sql", "Session 2 group check", ROOT / "outputs" / "group_check.txt")
    finally:
        conn.close()
    print(f"Finished. {len(table):,} rows, {table['in_main_analysis'].sum():,} in the main analysis.")


if __name__ == "__main__":
    main()
