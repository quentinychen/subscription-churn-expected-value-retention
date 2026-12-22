"""Run a file of named SQL queries and save the results as a short text file."""
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def write_report(conn, sql_name, title, summary_path):
    lines = [title]
    # Each query in the SQL file starts with a line like "-- name: Row counts".
    for block in (SQL_DIR / sql_name).read_text(encoding="utf-8").split("-- name: ")[1:]:
        heading, query = block.split("\n", 1)
        table = pd.read_sql_query(query, conn)
        lines += ["", f"[{heading.strip()}]", table.to_string(index=False)]
    text = "\n".join(lines) + "\n"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(text, encoding="utf-8")
    print("\n" + text)
