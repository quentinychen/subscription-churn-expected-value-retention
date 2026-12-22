"""Run every step in order on made-up data, the way a new user would."""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import optimize_targeting as money  # noqa: E402
import train_and_evaluate as tae  # noqa: E402
from build_dataset import build_model_table  # noqa: E402
from charts import draw_all  # noqa: E402
from load_data import build  # noqa: E402
from make_synthetic import make_synthetic  # noqa: E402


def test_raw_files_to_final_report(tmp_path):
    build(make_synthetic(tmp_path / "raw", users=4000), tmp_path / "retention.db", tmp_path / "audit.txt", sample_size=3000)
    conn = sqlite3.connect(tmp_path / "retention.db")
    table = build_model_table(conn)
    conn.close()

    # Pass each result through a file, because the real scripts do.
    table.to_parquet(tmp_path / "model_table.parquet", index=False)
    model_report, saved = tae.evaluate(pd.read_parquet(tmp_path / "model_table.parquet"))
    saved.to_parquet(tmp_path / "scores.parquet", index=False)
    scores = pd.read_parquet(tmp_path / "scores.parquet")

    people, plan_counts = money.keep_monthly_payers(scores[scores["cohort"] == "mar"])
    due_in_march = table[(table["cohort"] == "mar") & (table["in_main_analysis"] == 1)]
    assert plan_counts["people"].sum() == len(due_in_march) > 100

    tae.write_results({**model_report, **money.build_report(people, plan_counts)}, tmp_path / "report.txt", "Whole project")
    money.scored_table(people).to_csv(tmp_path / "accounts.csv", index=False)
    draw_all(scores, people, tmp_path)
    for name in ("report.txt", "accounts.csv"):
        assert "user0" not in (tmp_path / name).read_text()
    assert len(list(tmp_path.glob("chart_*.png"))) == 3
