import lzma
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from load_data import build, iso_dates  # noqa: E402
from make_synthetic import make_synthetic  # noqa: E402
from raw_files import open_raw  # noqa: E402


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kkbox")
    make_synthetic(folder / "raw")
    build(folder / "raw", folder / "retention.db", folder / "audit.txt", sample_size=200)
    conn = sqlite3.connect(folder / "retention.db")
    yield folder, conn
    conn.close()


def one(conn, query):
    return conn.execute(query).fetchone()[0]


def write_7z(path, data):
    """Write a one-file archive with the same layout as the KKBox ones."""
    packed = lzma.compress(data, lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 24}])
    number = lambda n: b"\xff" + struct.pack("<Q", n)  # noqa: E731
    header = (b"\x01\x04\x06\x00\x01\x09" + number(len(packed)) + bytes.fromhex("00070b01000121210118")
              + b"\x0c" + number(len(data)) + b"\x00\x08\x0a\x01" + struct.pack("<I", zlib.crc32(data)) + b"\x00\x00")
    start = struct.pack("<QQI", len(packed), len(header), zlib.crc32(header))
    path.write_bytes(b"7z\xbc\xaf\x27\x1c\x00\x04" + struct.pack("<I", zlib.crc32(start)) + start + packed + header)


def test_dates_become_text():
    dates = iso_dates(pd.Series([20170331, 20170228, 20170331, 0]))
    assert dates.tolist() == ["2017-03-31", "2017-02-28", "2017-03-31", None]


def test_a_text_cutoff_really_removes_later_payments(loaded):
    _, conn = loaded
    kept = "SELECT COUNT(*) FROM raw_transactions WHERE transaction_date <= '2017-02-28'"
    assert 0 < one(conn, kept) < one(conn, "SELECT COUNT(*) FROM raw_transactions")


def test_one_row_per_user_in_each_group(loaded):
    _, conn = loaded
    assert one(conn, "SELECT COUNT(*) FROM cohorts") == 400
    assert one(conn, "SELECT COUNT(*) FROM (SELECT DISTINCT cohort, msno FROM cohorts)") == 400
    assert one(conn, "SELECT COUNT(*) FROM cohorts WHERE is_churn IS NULL") == 0


def test_rows_kept_match_the_raw_files(loaded):
    folder, conn = loaded
    users = {row[0] for row in conn.execute("SELECT msno FROM cohorts")}
    logs = pd.read_csv(folder / "raw" / "user_logs.csv")
    expected = logs[logs["msno"].isin(users) & logs["date"].between(20170101, 20170228)]
    assert one(conn, "SELECT COUNT(*) FROM user_logs") == len(expected)
    paid = pd.concat(pd.read_csv(folder / "raw" / f) for f in ("transactions.csv", "transactions_v2.csv"))
    assert one(conn, "SELECT COUNT(*) FROM raw_transactions") == paid["msno"].isin(users).sum()


def test_corrupt_listening_time_is_clipped(loaded):
    _, conn = loaded
    assert one(conn, "SELECT MIN(total_secs) FROM user_logs") >= 0
    assert one(conn, "SELECT MAX(total_secs) FROM user_logs") <= 86400


def test_summary_is_short_and_has_no_user_ids(loaded):
    text = (loaded[0] / "audit.txt").read_text()
    assert len(text.splitlines()) < 100
    assert "user0" not in text


def test_7z_gives_the_same_result_as_csv(loaded, tmp_path):
    folder, conn = loaded
    for source in (folder / "raw").glob("*.csv"):
        write_7z(tmp_path / f"{source.name}.7z", source.read_bytes())
    build(tmp_path, tmp_path / "retention.db", tmp_path / "audit.txt", sample_size=200)
    other = sqlite3.connect(tmp_path / "retention.db")
    for table in ("cohorts", "members", "raw_transactions", "user_logs"):
        assert conn.execute(f"SELECT * FROM {table}").fetchall() == other.execute(f"SELECT * FROM {table}").fetchall()
    assert one(other, "SELECT value FROM load_info WHERE item = 'log file checksum ok'") == "yes"
    other.close()


def test_damaged_7z_is_rejected(tmp_path):
    write_7z(tmp_path / "x.csv.7z", b"a,b\n" + b"1,2\n" * 5000)
    raw = bytearray((tmp_path / "x.csv.7z").read_bytes())
    raw[-6] ^= 1  # change the stored checksum
    (tmp_path / "x.csv.7z").write_bytes(raw)
    with open_raw(tmp_path, "x.csv") as stream, pytest.raises(OSError):
        stream.readall()
