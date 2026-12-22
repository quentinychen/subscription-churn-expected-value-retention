"""Write small made-up files with the same names and columns as the KKBox data."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic(folder, users=400, seed=0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = np.array([f"user{i:05d}=" for i in range(users)])
    split = users // 4
    groups = {"train.csv": ids[: 3 * split], "train_v2.csv": ids[split:]}  # half the users are in both
    for name, members in groups.items():
        churn = (rng.random(len(members)) < 0.1).astype(int)
        pd.DataFrame({"msno": members, "is_churn": churn}).to_csv(folder / name, index=False)

    def numbers(start, end, size):
        days = pd.date_range(start, end).strftime("%Y%m%d").astype(int).to_numpy()
        return rng.choice(days, size)

    pd.DataFrame({
        "msno": ids, "city": 1, "bd": rng.integers(-5, 120, users),
        "gender": rng.choice(["male", "female", None], users), "registered_via": 7,
        "registration_init_time": numbers("2010-01-01", "2016-12-31", users),
    }).to_csv(folder / "members_v3.csv", index=False)

    for name, start, end, rows in (
        ("transactions.csv", "2016-06-01", "2017-02-28", users * 6),
        ("transactions_v2.csv", "2017-02-20", "2017-03-31", users),
    ):
        paid_on = numbers(start, end, rows)
        expires = pd.to_datetime(pd.Series(paid_on).astype(str)) + pd.Timedelta(days=30)
        price = rng.choice([99, 149], rows)
        pd.DataFrame({
            "msno": rng.choice(ids, rows), "payment_method_id": 41, "payment_plan_days": 30,
            "plan_list_price": price, "actual_amount_paid": price, "is_auto_renew": rng.integers(0, 2, rows),
            "transaction_date": paid_on, "membership_expire_date": expires.dt.strftime("%Y%m%d"),
            "is_cancel": (rng.random(rows) < 0.05).astype(int),
        }).to_csv(folder / name, index=False)

    rows = users * 30
    logs = pd.DataFrame({
        "msno": rng.choice(ids, rows), "date": numbers("2016-12-01", "2017-02-28", rows),
        **{c: rng.integers(0, 20, rows) for c in ("num_25", "num_50", "num_75", "num_985", "num_100", "num_unq")},
        "total_secs": rng.uniform(0, 20000, rows).round(3),
    }).drop_duplicates(["msno", "date"])
    logs.iloc[0, logs.columns.get_loc("date")] = 20170115
    logs.iloc[0, logs.columns.get_loc("total_secs")] = -9.2e15  # the real file has values like this
    logs.to_csv(folder / "user_logs.csv", index=False)
    return folder
