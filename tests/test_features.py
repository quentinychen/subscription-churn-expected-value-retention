import shutil
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import write_report  # noqa: E402
from build_dataset import build_model_table, check  # noqa: E402
from load_data import build  # noqa: E402
from make_synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def db_file(tmp_path_factory):
    folder = tmp_path_factory.mktemp("features")
    build(make_synthetic(folder / "raw"), folder / "retention.db", folder / "audit.txt", sample_size=200)
    return folder / "retention.db"


@pytest.fixture
def conn(db_file, tmp_path):
    copy = tmp_path / "copy.db"
    shutil.copy(db_file, copy)
    connection = sqlite3.connect(copy)
    yield connection
    connection.close()


def add_payment(conn, msno, paid, expires, **changes):
    row = {"msno": msno, "source": "v2", "payment_method_id": 41, "payment_plan_days": 30, "plan_list_price": 149,
           "actual_amount_paid": 149, "is_auto_renew": 1, "transaction_date": paid,
           "membership_expire_date": expires, "is_cancel": 0, **changes}
    pd.DataFrame([row]).to_sql("raw_transactions", conn, if_exists="append", index=False)


def add_user(conn, msno, cohort="mar", cutoff="2017-02-28"):
    conn.execute("INSERT INTO cohorts VALUES (?, ?, 0, ?, 0)", (cohort, msno, cutoff))


def row_for(conn, msno):
    table = build_model_table(conn)
    return table[table["msno"] == msno].iloc[0]


def test_the_future_does_not_change_the_features(conn):
    before = build_model_table(conn)
    for cohort, msno, cutoff in conn.execute("SELECT cohort, msno, cutoff_date FROM cohorts").fetchall():
        if cohort == "mar":  # nobody may use March, so change it for everyone
            add_payment(conn, msno, "2017-03-01", "2017-12-31", is_cancel=1, plan_list_price=999)
            conn.execute("INSERT INTO user_logs VALUES (?, '2017-03-01', 99, 99, 99, 99, 99, 99, 80000)", (msno,))
    pd.testing.assert_frame_equal(before, build_model_table(conn))


def test_february_group_never_uses_february(conn):
    before = build_model_table(conn).query("cohort == 'feb'")
    conn.execute("DELETE FROM raw_transactions WHERE transaction_date > '2017-01-31'")
    conn.execute("DELETE FROM user_logs WHERE date > '2017-01-31'")
    add_payment(conn, "someone-else", "2017-03-05", "2017-04-05")
    add_user(conn, "someone-else")
    after = build_model_table(conn).query("cohort == 'feb'")
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True), check_dtype=False)


@pytest.mark.parametrize("expires, status", [
    ("2017-02-28", "already_expired"), ("2017-03-01", "due"), ("2017-03-31", "due"), ("2017-04-01", "paid_ahead"),
])
def test_status_uses_the_expiry_known_at_the_cutoff(conn, expires, status):
    add_user(conn, "new")
    add_payment(conn, "new", "2017-02-10", expires)
    assert row_for(conn, "new")["status_at_cutoff"] == status


def test_february_status_ends_on_february_28(conn):
    add_user(conn, "new", "feb", "2017-01-31")
    add_payment(conn, "new", "2017-01-10", "2017-03-01")
    assert row_for(conn, "new")["status_at_cutoff"] == "paid_ahead"


def test_person_with_no_history_is_kept(conn):
    add_user(conn, "new")
    row = row_for(conn, "new")
    assert row["status_at_cutoff"] == "no_history"
    assert row["has_usage_logs"] == 0 and row["days_since_last_listen"] == 30
    assert pd.isna(row["auto_renew_turned_off"])


def test_billing_features_by_hand(conn):
    add_user(conn, "new")
    add_payment(conn, "new", "2016-12-10", "2017-01-10", plan_list_price=99, actual_amount_paid=99)
    add_payment(conn, "new", "2017-01-10", "2017-02-10", plan_list_price=99, actual_amount_paid=99)
    add_payment(conn, "new", "2017-01-10", "2017-02-10", plan_list_price=99, actual_amount_paid=99)  # duplicate
    add_payment(conn, "new", "2017-02-10", "2017-03-10", is_auto_renew=0, actual_amount_paid=74.5)
    row = row_for(conn, "new")
    assert row["prior_paid_cycles"] == 3
    assert row["auto_renew_turned_off"] == 1
    assert row["monthly_list_price"] == 149 and row["plan_price_delta"] == 50
    assert row["discount_depth"] == 0.5
    assert row["days_to_expiry"] == 10
    assert row["tenure_days"] == 80  # from the first payment, because there is no member row


def test_usage_windows_by_hand(conn):
    add_user(conn, "new")
    add_payment(conn, "new", "2017-02-10", "2017-03-10")
    for day in ("2017-02-28", "2017-02-22", "2017-02-21", "2017-01-30", "2017-01-29"):  # the last one is too old
        conn.execute("INSERT INTO user_logs VALUES ('new', ?, 1, 0, 0, 0, 3, 4, 3600)", (day,))
    row = row_for(conn, "new")
    assert row["active_days_7d"] == 2 and row["active_days_30d"] == 4
    assert row["days_since_last_listen"] == 0
    assert row["total_secs_30d"] == 4 * 3600
    assert row["usage_momentum"] == 4.0  # (3 hours + 1) / (0 hours + 1); Jan 30 is outside both windows
    assert row["completion_rate"] == 0.75


def test_check_stops_on_late_data(conn):
    build_model_table(conn)
    conn.execute("UPDATE model_table SET last_log_used = '2017-03-05' WHERE rowid = 1")
    with pytest.raises(SystemExit, match="listening used"):
        check(conn)


def test_report_has_totals_only(conn, tmp_path):
    build_model_table(conn)
    write_report(conn, "05_group_check.sql", "Check", tmp_path / "check.txt")
    text = (tmp_path / "check.txt").read_text()
    assert "user0" not in text and len(text.splitlines()) < 100
