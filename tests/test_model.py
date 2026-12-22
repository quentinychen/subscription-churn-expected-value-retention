import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_and_evaluate as tae  # noqa: E402


def make_table(per_cohort=4000, seed=0):
    """Made-up people whose churn really does depend on auto-renew and listening."""
    rng = np.random.default_rng(seed)
    n = 2 * per_cohort
    t = pd.DataFrame({c: rng.integers(0, 30, n).astype(float) for c in tae.BILLING + tae.USAGE})
    t["auto_renew_latest"] = (rng.random(n) < 0.8).astype(float)
    t["cancelled_latest"] = (rng.random(n) < 0.03).astype(float)
    t["completion_rate"] = np.where(rng.random(n) < 0.2, np.nan, rng.random(n))
    t["age"] = np.where(rng.random(n) < 0.6, np.nan, rng.integers(15, 60, n))
    t["age_missing"] = t["age"].isna().astype(int)
    t["gender"] = rng.choice(["male", "female", None], n)
    t["city"], t["registered_via"] = rng.integers(1, 20, n).astype(float), rng.choice([3.0, 7.0, 9.0], n)
    odds = -1 - 2.5 * t["auto_renew_latest"] + 3 * t["cancelled_latest"] - 0.05 * t["active_days_30d"]
    t["is_churn"] = (rng.random(n) < 1 / (1 + np.exp(-odds))).astype(int)
    t["cohort"] = np.repeat(["feb", "mar"], per_cohort)
    t["msno"] = [f"user{i}" for i in range(n)]
    t["in_feb_labels"] = (rng.random(n) < 0.8).astype(int)
    t["status_at_cutoff"] = rng.choice(["due", "paid_ahead"], n, p=[0.9, 0.1])
    t["in_main_analysis"] = (t["status_at_cutoff"] == "due").astype(int)
    return t


@pytest.fixture(scope="module")
def results():
    table = make_table()
    return table, *tae.evaluate(table)


def test_clues_never_include_the_answer_or_the_person():
    assert not set(tae.ALL_FEATURES) & {"is_churn", "msno", "cohort", "cutoff_date", "in_feb_labels", "in_main_analysis"}


def test_february_parts_do_not_overlap():
    feb = make_table().query("cohort == 'feb'")
    learn, calibrate, choose = (set(part["msno"]) for part in tae.split_february(feb))
    assert len(learn) + len(calibrate) + len(choose) == len(feb)
    assert not (learn & calibrate or learn & choose or calibrate & choose)


def test_march_answers_do_not_change_the_guesses(results):
    table, _, saved = results
    changed = table.copy()
    march = changed["cohort"] == "mar"
    changed.loc[march, "is_churn"] = 1 - changed.loc[march, "is_churn"]
    again = tae.evaluate(changed)[1]
    pd.testing.assert_series_equal(saved["p_churn"], again["p_churn"])


def test_guesses_are_chances_and_cover_every_main_person(results):
    table, _, saved = results
    assert saved["p_churn"].between(0, 1).all()
    assert (saved["cohort"] == "mar").sum() == ((table["cohort"] == "mar") & (table["in_main_analysis"] == 1)).sum()


def test_calibrated_guesses_are_right_on_average(results):
    _, _, saved = results
    march = saved[saved["cohort"] == "mar"]  # made-up March behaves exactly like made-up February
    assert abs(march["p_churn"].mean() - march["is_churn"].mean()) < 0.03


def test_simple_rule():
    people = pd.DataFrame({"auto_renew_latest": [1, 0, 1, np.nan], "cancelled_latest": [0, 0, 1, np.nan]})
    assert tae.simple_rule(people).tolist() == [0, 1, 1, 0]


def test_caught_by_hand():
    result = tae.caught([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert result["people flagged"] == 3
    assert result["precision %"] == pytest.approx(200 / 3) and result["recall %"] == pytest.approx(200 / 3)


def test_top_flags_exactly_the_highest():
    assert tae.top(np.array([0.1, 0.9, 0.5, 0.5]), 2).tolist() == [False, True, True, False]


def test_report_has_no_user_ids(results, tmp_path):
    tae.write_results(results[1], tmp_path / "r.txt")
    text = (tmp_path / "r.txt").read_text()
    assert "user" not in text and len(text.splitlines()) < 170
