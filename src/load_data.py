"""Session 1: sample subscribers, load their data into SQLite, and write a short audit.

    python src/load_data.py --trial    quick check on the first million log rows
    python src/load_data.py            full run
"""
import argparse
import io
import os
import sqlite3
import time
from pathlib import Path

import pandas as pd

from audit import write_report
from raw_files import open_raw

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SAMPLE_SIZE = 100_000
CHUNK_ROWS = 1_000_000
TRIAL_LOG_ROWS = 1_000_000

# Memberships in "feb" expire in February 2017, so features stop on January 31.
# Memberships in "mar" expire in March 2017, so features stop on February 28.
COHORTS = {"feb": ("train.csv", "2017-01-31"), "mar": ("train_v2.csv", "2017-02-28")}
LOG_FROM, LOG_TO = 20170101, 20170228  # covers 30 days before both cutoffs
MAX_SECONDS_PER_DAY = 86_400


def iso_dates(values):
    """Turn whole-number dates like 20170331 into '2017-03-31'; invalid ones become missing."""
    codes, unique = pd.factorize(values)
    text = pd.to_datetime(pd.Series(unique).astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    lookup = text.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)
    result = pd.Series(lookup.take(codes), index=values.index, dtype=object)
    result[codes == -1] = None
    return result.where(result.notna(), None)


def read_all(raw_dir, name):
    with open_raw(raw_dir, name) as stream:
        return pd.read_csv(io.BufferedReader(stream, 1 << 20))


def load_cohorts(conn, raw_dir, sample_size):
    labels = {cohort: read_all(raw_dir, name) for cohort, (name, _) in COHORTS.items()}
    feb_users = set(labels["feb"]["msno"])
    parts = []
    for cohort, (_, cutoff) in COHORTS.items():
        users = labels[cohort]
        part = users.sample(n=min(sample_size, len(users)), random_state=SEED)[["msno", "is_churn"]].copy()
        part.insert(0, "cohort", cohort)
        part["cutoff_date"] = cutoff
        part["in_feb_labels"] = part["msno"].isin(feb_users).astype(int)
        parts.append(part)
    cohorts = pd.concat(parts, ignore_index=True)
    cohorts.to_sql("cohorts", conn, index=False)
    return set(cohorts["msno"])


def load_chunks(conn, raw_dir, name, table, users, clean, max_rows=None):
    """Read a file in pieces, keep sampled users, and append the cleaned rows to a table."""
    started, last_print = time.time(), 0.0
    rows_read = rows_kept = 0
    with open_raw(raw_dir, name) as stream:
        reader = pd.read_csv(io.BufferedReader(stream, 1 << 20), chunksize=CHUNK_ROWS, nrows=max_rows)
        for chunk in reader:
            rows_read += len(chunk)
            kept = clean(chunk, users)
            kept.to_sql(table, conn, if_exists="append", index=False)
            rows_kept += len(kept)
            if time.time() - last_print > 5:
                last_print = time.time()
                print(
                    f"  {name}: {stream.bytes_read / stream.size:4.0%}  {rows_read:,} rows read, "
                    f"{rows_kept:,} kept, {(time.time() - started) / 60:.1f} min",
                    flush=True,
                )
        verified = stream.verified
    print(f"  {name}: done, {rows_read:,} rows read, {rows_kept:,} kept", flush=True)
    return rows_read, "yes" if verified else "not checked"


def clean_members(chunk, users):
    kept = chunk[chunk["msno"].isin(users)].copy()
    kept["registration_init_time"] = iso_dates(kept["registration_init_time"])
    return kept


def clean_transactions(source):
    def clean(chunk, users):
        kept = chunk[chunk["msno"].isin(users)].copy()
        for column in ("transaction_date", "membership_expire_date"):
            kept[column] = iso_dates(kept[column])
        kept.insert(1, "source", source)
        return kept

    return clean


class LogCleaner:
    """Keep sampled users in the date window, and count what was seen along the way."""

    def __init__(self):
        self.first_date, self.last_date, self.bad_seconds = 99999999, 0, 0

    def __call__(self, chunk, users):
        self.first_date = min(self.first_date, int(chunk["date"].min()))
        self.last_date = max(self.last_date, int(chunk["date"].max()))
        kept = chunk[chunk["date"].between(LOG_FROM, LOG_TO)]
        kept = kept[kept["msno"].isin(users)].copy()
        self.bad_seconds += int((~kept["total_secs"].between(0, MAX_SECONDS_PER_DAY)).sum())
        kept["total_secs"] = kept["total_secs"].clip(0, MAX_SECONDS_PER_DAY)
        kept["date"] = iso_dates(kept["date"])
        return kept


def build(raw_dir, db_path, summary_path, sample_size=SAMPLE_SIZE, trial=False):
    db_path, summary_path = Path(db_path), Path(summary_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Build under a temporary name so an interrupted run never looks like a finished one.
    building = db_path.with_suffix(".building")
    building.unlink(missing_ok=True)
    conn = sqlite3.connect(building)
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")

        print("1/4 Sampling subscribers", flush=True)
        users = load_cohorts(conn, raw_dir, sample_size)
        info = {"run type": "TRIAL (partial logs)" if trial else "full", "distinct sampled users": len(users)}

        print("2/4 Loading members and transactions", flush=True)
        load_chunks(conn, raw_dir, "members_v3.csv", "members", users, clean_members)
        for source, name in (("v1", "transactions.csv"), ("v2", "transactions_v2.csv")):
            load_chunks(conn, raw_dir, name, "raw_transactions", users, clean_transactions(source))

        print("3/4 Reading the listening log (the long step)", flush=True)
        cleaner = LogCleaner()
        rows, verified = load_chunks(
            conn, raw_dir, "user_logs.csv", "user_logs", users, cleaner, TRIAL_LOG_ROWS if trial else None
        )
        info["log rows read"] = f"{rows:,}"
        info["log file checksum ok"] = verified
        info["log dates in file"] = f"{cleaner.first_date} to {cleaner.last_date}"
        info["log rows with corrupt seconds (clipped)"] = f"{cleaner.bad_seconds:,}"
        pd.DataFrame(info.items(), columns=["item", "value"]).astype(str).to_sql("load_info", conn, index=False)

        print("4/4 Indexing and auditing", flush=True)
        conn.execute("CREATE INDEX ix_cohorts ON cohorts (msno)")
        conn.execute("CREATE INDEX ix_members ON members (msno)")
        conn.execute("CREATE INDEX ix_transactions ON raw_transactions (msno, transaction_date)")
        conn.execute("CREATE INDEX ix_logs ON user_logs (msno, date)")
        conn.execute("ANALYZE")
        conn.commit()
        write_report(conn, "01_audit.sql", "KKBox data audit", summary_path)
    finally:
        conn.close()
    os.replace(building, db_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", action="store_true", help="read only the first million log rows")
    trial = parser.parse_args().trial
    suffix = "_trial" if trial else ""
    db_path = ROOT / "data" / "processed" / f"retention{suffix}.db"
    summary_path = ROOT / "outputs" / f"audit_summary{suffix}.txt"
    started = time.time()
    build(ROOT / "data" / "raw", db_path, summary_path, trial=trial)
    print(f"\nFinished in {(time.time() - started) / 60:.1f} minutes")
    print(f"Database: {db_path}\nSummary:  {summary_path}")


if __name__ == "__main__":
    main()
