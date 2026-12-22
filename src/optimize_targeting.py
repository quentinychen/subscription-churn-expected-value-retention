"""Session 4: when is a retention offer worth sending?

    python src/optimize_targeting.py

Every business number below is an assumption, not a KKBox fact. Money is in New Taiwan dollars (NT$).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

MARGIN = 0.70             # share of the price the company keeps
MONTHS_KEPT = 6           # how long a saved customer stays
OUTREACH_COST = 15.0      # sending one message, roughly US$0.50
SAVE_RATE = 0.10          # share of leavers an offer keeps
OFFERS = {"One month free": 1.0, "Half a month off": 0.5, "Reminder only": 0.0}  # cost, in months of price

SAVE_RATES = [0.05, 0.10, 0.15, 0.25]
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.20]
REPEATS = 300


def customer_value(price, margin=MARGIN, months=MONTHS_KEPT):
    return price * margin * months


def expected_value(p, price, months_off, save_rate, outreach=OUTREACH_COST, margin=MARGIN, months=MONTHS_KEPT):
    """Average profit from sending one offer to someone with chance p of leaving."""
    offer = months_off * price
    return p * save_rate * (customer_value(price, margin, months) - offer) - (1 - p) * offer - outreach


def actual_value(left, price, months_off, save_rate, outreach=OUTREACH_COST, margin=MARGIN, months=MONTHS_KEPT):
    """The same sum once we know who left: use 1 for leavers and 0 for stayers in place of the chance."""
    return expected_value(left, price, months_off, save_rate, outreach, margin, months)


def break_even_chance(price, months_off, save_rate, outreach=OUTREACH_COST, margin=MARGIN, months=MONTHS_KEPT):
    """The chance of leaving at which an offer neither wins nor loses money. Above 1 means never."""
    offer = months_off * price
    return (offer + outreach) / (save_rate * (customer_value(price, margin, months) - offer) + offer)


def break_even_save_rate(left, price, months_off, outreach=OUTREACH_COST, margin=MARGIN, months=MONTHS_KEPT):
    """For a group of people, the share of leavers an offer must keep to pay for itself."""
    offer = months_off * price
    cost = np.sum((1 - left) * offer + outreach)
    gain = np.sum(left * (customer_value(price, margin, months) - offer))
    return cost / gain if gain > 0 else np.inf


def highest(score, count):
    return np.argsort(-score, kind="stable")[:count]


def rule_value(value, flagged, count):
    """Average total if we pick `count` people at random from those flagged, then from everyone else."""
    first = min(count, int(flagged.sum()))
    total = first * value[flagged].mean() if first else 0.0
    if count > first:
        total += (count - first) * value[~flagged].mean()
    return total


def compare_policies(people, months_off, save_rate, shares=BUDGETS):
    """Net value of each way of choosing people, marked on who really left."""
    p, price, left = (people[c].to_numpy(float) for c in ("p_churn", "monthly_list_price", "is_churn"))
    flagged = people["rule_flag"].to_numpy(bool)
    guess = expected_value(p, price, months_off, save_rate)
    value = actual_value(left, price, months_off, save_rate)
    rows = []
    for share in shares:
        count = int(round(share * len(people)))
        by_risk, by_value = highest(p, count), highest(guess, count)
        rows.append({
            "share": share, "people": count,
            "Random": count * value.mean(), "Simple rule": rule_value(value, flagged, count),
            "Highest churn risk": value[by_risk].sum(), "Highest expected value": value[by_value].sum(),
            "overlap": len(np.intersect1d(by_risk, by_value)) / count,
        })
    return pd.DataFrame(rows)


def gap_range(people, months_off, save_rate, share, repeats=REPEATS):
    """Expected-value list minus churn-risk list: re-draw the people to see how much the gap wobbles."""
    p, price, left = (people[c].to_numpy(float) for c in ("p_churn", "monthly_list_price", "is_churn"))
    guess = expected_value(p, price, months_off, save_rate)
    value = actual_value(left, price, months_off, save_rate)
    count, rng, gaps = int(round(share * len(p))), np.random.default_rng(SEED), []

    def total_of_top(score, worth):
        return worth[np.argpartition(-score, count)[:count]].sum()  # finds the top people without a full sort

    for _ in range(repeats):
        pick = rng.integers(0, len(p), len(p))
        gaps.append(total_of_top(guess[pick], value[pick]) - total_of_top(p[pick], value[pick]))
    return np.percentile(gaps, [2.5, 97.5])


def worth_sending(people, months_off, save_rate, **assumptions):
    """Send only when the expected value is above zero, then mark it on who really left."""
    price, left = people["monthly_list_price"].to_numpy(float), people["is_churn"].to_numpy(float)
    guess = expected_value(people["p_churn"].to_numpy(float), price, months_off, save_rate, **assumptions)
    chosen = guess > 0
    value = actual_value(left, price, months_off, save_rate, **assumptions)[chosen]
    return {"people": int(chosen.sum()), "% of group": 100 * chosen.mean(),
            "really left %": 100 * left[chosen].mean() if chosen.any() else np.nan,
            "expected NT$": guess[chosen].sum(), "actual NT$": value.sum()}


def keep_monthly_payers(march):
    """The headline covers paid plans of about a month, where 'one month free' has a clear meaning."""
    monthly = march["plan_days"].between(28, 31)
    paid = march["monthly_list_price"] > 0
    kind = np.select([monthly & paid, ~paid], ["Paid monthly plan (used here)", "Free or unknown price"],
                     "Shorter or longer plan")
    counts = march.assign(plan=kind).groupby("plan").agg(
        people=("is_churn", "size"), churn=("is_churn", "mean")).reset_index()
    counts["churn"] = (100 * counts["churn"]).round(1)
    return march[monthly & paid].reset_index(drop=True), counts.rename(columns={"churn": "really left %"})


def build_report(people, plan_counts):
    p, price, left = (people[c].to_numpy(float) for c in ("p_churn", "monthly_list_price", "is_churn"))
    sections = {"Who is included (March, main analysis)": plan_counts}
    sections["Assumptions (not KKBox facts)"] = pd.DataFrame({
        "item": ["margin", "months a saved customer stays", "outreach cost, NT$", "base save rate"],
        "value": [MARGIN, MONTHS_KEPT, OUTREACH_COST, SAVE_RATE]}).astype(str)

    sections["Chance of leaving needed to break even, % (over 100 = never worth it)"] = pd.DataFrame([
        {"offer": name, "price": cost, **{f"saves {s:.0%}": 100 * break_even_chance(cost, off, s) for s in SAVE_RATES}}
        for name, off in OFFERS.items() for cost in (149.0, 99.0)]).round(1)

    sections["Send only when expected value is above zero"] = pd.DataFrame([
        {"offer": name, "save rate": f"{s:.0%}", **worth_sending(people, off, s)}
        for name, off in OFFERS.items() for s in SAVE_RATES]).round(1)

    order = highest(p, len(p))
    sections["Save rate an offer needs to pay for itself, %, by how many of the riskiest people get it"] = pd.DataFrame([
        {"riskiest": f"{share:.0%}", "really left %": 100 * left[top].mean(),
         **{name: 100 * break_even_save_rate(left[top], price[top], off) for name, off in OFFERS.items()}}
        for share in BUDGETS for top in [order[:int(round(share * len(p)))]]]).round(1)

    for name, off in OFFERS.items():
        table = compare_policies(people, off, SAVE_RATE)
        ranges = [gap_range(people, off, SAVE_RATE, share) for share in table["share"]]
        table["value minus risk"] = table["Highest expected value"] - table["Highest churn risk"]
        table["low"], table["high"] = zip(*ranges)
        table["share"] = table["share"].map("{:.0%}".format)
        table["overlap"] = (100 * table["overlap"]).round(0)
        sections[f"Net value in NT$, {name.lower()}, saves {SAVE_RATE:.0%} (marked on who really left)"] = table.round(0)

    sections[f"If the assumptions change: people worth sending to, saves {SAVE_RATE:.0%}"] = pd.DataFrame([
        {"offer": name, "months kept": months, "outreach NT$": outreach,
         **{k: v for k, v in worth_sending(people, off, SAVE_RATE, months=months, outreach=outreach).items()
            if k in ("people", "actual NT$")}}
        for name, off in OFFERS.items() for months in (3, 6, 12) for outreach in (1.0, 5.0, 15.0)]).round(0)
    return sections


def scored_table(people):
    """One row per person for an optional dashboard, with new made-up IDs."""
    p, price = people["p_churn"].to_numpy(float), people["monthly_list_price"].to_numpy(float)
    off = OFFERS["One month free"]
    tenth = len(people) // 10
    table = pd.DataFrame({
        "tenure_bucket": pd.cut(people["tenure_days"], [-1, 180, 365, 730, np.inf],
                                labels=["under 6 months", "6-12 months", "1-2 years", "over 2 years"]),
        "monthly_price": price, "auto_renew_latest": people["auto_renew_latest"], "p_churn_calibrated": p.round(4),
        "value_at_risk": (p * customer_value(price)).round(1),
        "ev_low": expected_value(p, price, off, 0.05).round(1),
        "ev_base": expected_value(p, price, off, SAVE_RATE).round(1),
        "ev_high": expected_value(p, price, off, 0.25).round(1),
        "actual_is_churn": people["is_churn"], "rule_flag": people["rule_flag"],
    })
    for column, score in (("in_top10_prob", p), ("in_top10_ev", expected_value(p, price, off, SAVE_RATE))):
        table[column] = 0
        table.loc[highest(score, tenth), column] = 1
    table = table.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle, so order gives nothing away
    table.insert(0, "person_id", np.arange(1, len(table) + 1))
    return table


def main():
    source = ROOT / "data" / "processed" / "scores.parquet"
    if not source.exists():
        raise SystemExit("Run src/train_and_evaluate.py first.")
    from charts import draw_all
    from train_and_evaluate import write_results

    scores = pd.read_parquet(source)
    people, plan_counts = keep_monthly_payers(scores[scores["cohort"] == "mar"])
    outputs = ROOT / "outputs"
    write_results(build_report(people, plan_counts), outputs / "targeting_results.txt",
                  "Session 4: when is an offer worth sending?")
    scored_table(people).to_csv(outputs / "scored_test_accounts.csv", index=False)
    draw_all(scores, people, outputs)
    print("\nFinished. Charts are in the outputs folder.")


if __name__ == "__main__":
    main()
