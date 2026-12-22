import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import optimize_targeting as money  # noqa: E402
from charts import draw_all  # noqa: E402

FREE, REMINDER = 1.0, 0.0


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(0)
    n = 6000
    p = rng.beta(0.3, 3, n)
    return pd.DataFrame({
        "cohort": np.repeat(["feb", "mar"], n // 2), "msno": [f"user{i}" for i in range(n)],
        "is_churn": (rng.random(n) < p).astype(int), "p_churn": p, "rule_flag": (p > 0.3).astype(int),
        "monthly_list_price": rng.choice([99.0, 149.0, 0.0, np.nan], n, p=[0.45, 0.45, 0.05, 0.05]),
        "plan_days": rng.choice([30.0, 90.0], n, p=[0.9, 0.1]), "auto_renew_latest": rng.integers(0, 2, n),
        "cancelled_latest": 0, "tenure_days": rng.integers(0, 3000, n), "in_feb_labels": 1})


def test_a_sure_stayer_costs_the_offer_and_the_message():
    assert money.expected_value(0, 149, FREE, 0.10) == pytest.approx(-149 - 15)


def test_a_sure_leaver_nobody_can_save_costs_only_the_message():
    assert money.expected_value(1, 149, FREE, 0) == pytest.approx(-15)


def test_a_sure_leaver_by_hand():
    # Worth 149 x 0.70 x 6 = 625.8. Saving 1 in 10, minus the free month for that one, minus the message.
    assert money.expected_value(1, 149, FREE, 0.10) == pytest.approx(0.10 * (625.8 - 149) - 15)


def test_value_rises_with_the_save_rate():
    values = [money.expected_value(0.5, 149, FREE, s) for s in (0.05, 0.10, 0.25)]
    assert values == sorted(values) and values[0] < values[-1]


@pytest.mark.parametrize("off", money.OFFERS.values())
@pytest.mark.parametrize("save", money.SAVE_RATES)
def test_value_is_zero_at_break_even(off, save):
    chance = money.break_even_chance(149, off, save)
    assert money.expected_value(chance, 149, off, save) == pytest.approx(0, abs=1e-9)


def test_break_even_chance_matches_the_blueprint():
    assert money.break_even_chance(149, FREE, 0.10) == pytest.approx(0.83, abs=0.005)
    assert money.break_even_chance(149, REMINDER, 0.10) == pytest.approx(0.24, abs=0.005)


def test_break_even_save_rate_makes_the_total_zero():
    left, price = np.array([1.0, 1, 0, 1]), np.array([149.0, 99, 149, 149])
    rate = money.break_even_save_rate(left, price, FREE)
    assert money.actual_value(left, price, FREE, rate).sum() == pytest.approx(0, abs=1e-9)


def test_rule_value_is_the_average_of_many_random_draws():
    rng = np.random.default_rng(0)
    value, flagged = rng.normal(size=50), np.arange(50) < 20
    draws = [value[np.r_[rng.permutation(20), 20 + rng.permutation(30)][:30]].sum() for _ in range(20000)]
    assert money.rule_value(value, flagged, 30) == pytest.approx(np.mean(draws), abs=0.05)


def test_only_paid_monthly_plans_are_used(scores):
    people, counts = money.keep_monthly_payers(scores)
    assert (people["monthly_list_price"] > 0).all() and people["plan_days"].between(28, 31).all()
    assert counts["people"].sum() == len(scores)


def test_choosing_never_uses_who_really_left(scores):
    people, _ = money.keep_monthly_payers(scores)
    flipped = people.assign(is_churn=1 - people["is_churn"])
    for off in money.OFFERS.values():
        assert money.worth_sending(people, off, 0.1)["people"] == money.worth_sending(flipped, off, 0.1)["people"]
        assert (money.compare_policies(people, off, 0.1)["overlap"]
                == money.compare_policies(flipped, off, 0.1)["overlap"]).all()


def test_report_charts_and_table(scores, tmp_path):
    people, counts = money.keep_monthly_payers(scores[scores["cohort"] == "mar"])
    text = "\n".join(t.to_string() for t in money.build_report(people, counts).values())
    assert "user" not in text
    table = money.scored_table(people)
    assert "msno" not in table and table["person_id"].is_unique and len(table) == len(people)
    draw_all(scores, people, tmp_path)
    assert len(list(tmp_path.glob("chart_*.png"))) == 3
