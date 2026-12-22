"""Session 3: learn from February, then take one test on March.

    python src/train_and_evaluate.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

CATEGORIES = ["gender", "city", "registered_via"]
DEMOGRAPHICS = ["age", "age_missing", *CATEGORIES]
BILLING = ["days_to_expiry", "monthly_list_price", "plan_days", "auto_renew_latest", "auto_renew_turned_off",
           "cancelled_latest", "discount_depth", "plan_price_delta", "prior_paid_cycles", "cancel_count_90d",
           "tenure_days"]
USAGE = ["has_usage_logs", "active_days_7d", "active_days_30d", "days_since_last_listen", "total_secs_7d",
         "total_secs_30d", "usage_momentum", "completion_rate", "avg_daily_unique_songs_30d"]
ALL_FEATURES = DEMOGRAPHICS + BILLING + USAGE
LONG_TAILED = ["plan_days", "total_secs_7d", "total_secs_30d", "usage_momentum", "avg_daily_unique_songs_30d"]

TREE_SETTINGS = [
    {"learning_rate": rate, "max_leaf_nodes": leaves, "min_samples_leaf": 100}
    for rate in (0.03, 0.1) for leaves in (7, 15, 31)
]


def prepare(table):
    """Give the text and code columns a category type, which the tree model understands."""
    table = table.copy()
    for column in CATEGORIES:
        table[column] = table[column].astype("string").fillna("missing").astype("category")
    numbers = [c for c in ALL_FEATURES if c not in CATEGORIES]
    table[numbers] = table[numbers].astype(float)
    return table


def split_february(feb):
    """70% to learn from, 15% to calibrate, 15% to choose settings."""
    learn, rest = train_test_split(feb, train_size=0.70, stratify=feb["is_churn"], random_state=SEED)
    calibrate, choose = train_test_split(rest, train_size=0.50, stratify=rest["is_churn"], random_state=SEED)
    return learn, calibrate, choose


def simple_rule(table):
    """Flag anyone with auto-renew off, or whose last action was a cancel."""
    return ((table["auto_renew_latest"] == 0) | (table["cancelled_latest"] == 1)).astype(int).to_numpy()


def make_logistic():
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")  # squashes very large values
    tailed = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), log, StandardScaler())
    plain = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    columns = ColumnTransformer([
        ("tailed", tailed, LONG_TAILED),
        ("plain", plain, [c for c in ALL_FEATURES if c not in CATEGORIES + LONG_TAILED]),
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CATEGORIES),
    ], verbose_feature_names_out=False)
    return make_pipeline(columns, LogisticRegression(max_iter=2000))


def make_trees(**settings):
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype", early_stopping=True, max_iter=1000, random_state=SEED, **settings
    )


def chance(model, table, features=ALL_FEATURES):
    return model.predict_proba(table[features])[:, 1]


def calibrate_model(model, calibrate, choose, features=ALL_FEATURES):
    """Try two ways of correcting the probabilities (and none); keep the best on the 'choose' part."""
    options = {"none": model}
    for method in ("sigmoid", "isotonic"):
        fixed = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        options[method] = fixed.fit(calibrate[features], calibrate["is_churn"])
    losses = {name: log_loss(choose["is_churn"], chance(option, choose, features)) for name, option in options.items()}
    best = min(losses, key=losses.get)
    return options[best], best


def scores(truth, p):
    return {
        "PR-AUC": average_precision_score(truth, p), "ROC-AUC": roc_auc_score(truth, p),
        "Brier": brier_score_loss(truth, p), "log loss": log_loss(truth, p),
        "guessed %": 100 * np.mean(p), "actual %": 100 * np.mean(truth),
    }


def caught(truth, flagged):
    """Of the people flagged: how many left (precision)? Of those who left: how many were flagged (recall)?"""
    truth, flagged = np.asarray(truth), np.asarray(flagged).astype(bool)
    return {"people flagged": int(flagged.sum()), "precision %": 100 * truth[flagged].mean(),
            "recall %": 100 * truth[flagged].sum() / truth.sum()}


def top(p, count):
    """Flag the `count` people with the highest chances. Ties are broken by row order."""
    flagged = np.zeros(len(p), dtype=bool)
    flagged[np.argsort(-p, kind="stable")[:count]] = True
    return flagged


def pr_auc_gap(truth, p_a, p_b, repeats=200):
    """How much better is A than B? Re-draw the people many times to see how much the gap wobbles."""
    rng, truth = np.random.default_rng(SEED), np.asarray(truth)
    gaps = []
    for _ in range(repeats):
        pick = rng.integers(0, len(truth), len(truth))
        gaps.append(average_precision_score(truth[pick], p_a[pick]) - average_precision_score(truth[pick], p_b[pick]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    gap = average_precision_score(truth, p_a) - average_precision_score(truth, p_b)
    return pd.DataFrame([{"gap": gap, "low": low, "high": high}])


def reliability(truth, p):
    """Group people by the chance we gave them, then compare the guess with what happened."""
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    table = pd.DataFrame({"bin": pd.cut(p, edges, include_lowest=True), "guess": p, "left": np.asarray(truth)})
    table = table.groupby("bin", observed=True).agg(
        people=("left", "size"), guessed=("guess", "mean"), actual=("left", "mean")).reset_index()
    table["bin"] = table["bin"].map(lambda b: f"{max(b.left, 0):.0%}-{b.right:.0%}").astype(str)
    table[["guessed", "actual"]] *= 100
    return table.rename(columns={"bin": "chance given", "guessed": "guessed %", "actual": "actual %"})


def learn_from_february(feb):
    """Everything here uses February only. Returns the finished models and notes about the choices made."""
    learn, calibrate, choose = split_february(feb)
    y, y_choose = learn["is_churn"], choose["is_churn"]

    logistic = make_logistic().fit(learn[ALL_FEATURES], y)
    tried = []
    for settings in TREE_SETTINGS:
        model = make_trees(**settings).fit(learn[ALL_FEATURES], y)
        tried.append((log_loss(y_choose, chance(model, choose)), settings, model))
    tried.sort(key=lambda item: item[0])
    _, best_settings, trees = tried[0]

    raw = {"Logistic regression": logistic, "Boosted trees": trees}
    final, methods = {}, {}
    for name, model in raw.items():
        final[name], methods[name] = calibrate_model(model, calibrate, choose)

    groups = {"member details": DEMOGRAPHICS, "+ billing": DEMOGRAPHICS + BILLING, "+ listening": ALL_FEATURES}
    ladder = {}
    for name, features in groups.items():
        model = trees if features == ALL_FEATURES else make_trees(**best_settings).fit(learn[features], y)
        ladder[name] = (calibrate_model(model, calibrate, choose, features)[0], features)

    winner = min(final, key=lambda name: log_loss(y_choose, chance(final[name], choose)))
    notes = {"learn / calibrate / choose": f"{len(learn):,} / {len(calibrate):,} / {len(choose):,}",
             "tree settings chosen": ", ".join(f"{k}={v}" for k, v in best_settings.items()),
             **{f"probability fix, {name}": method for name, method in methods.items()},
             "winner (lowest log loss on February)": winner}
    return {"raw": raw, "final": final, "ladder": ladder, "winner": winner, "notes": notes, "choose": choose}


def clue_tables(trained):
    """Which clues mattered? Measured on February's 'choose' part."""
    choose = trained["choose"]
    shuffled = permutation_importance(
        trained["raw"]["Boosted trees"], choose[ALL_FEATURES], choose["is_churn"],
        scoring="neg_log_loss", n_repeats=5, random_state=SEED)
    importance = pd.DataFrame({"clue": ALL_FEATURES, "harm when shuffled": shuffled.importances_mean})
    logistic = trained["raw"]["Logistic regression"]
    weights = pd.DataFrame({"clue": logistic[0].get_feature_names_out(), "odds ratio": np.exp(logistic[1].coef_[0])})
    weights = weights[~weights["clue"].str.startswith(tuple(CATEGORIES))]
    order = np.log(weights["odds ratio"]).abs().sort_values(ascending=False).index
    return importance.sort_values("harm when shuffled", ascending=False).head(10), weights.loc[order].head(10)


def rows(items):
    return pd.DataFrame(items).round(4)


def evaluate(table):
    """Return the report sections and the March scores that Session 4 needs."""
    table = prepare(table)
    main = table[table["in_main_analysis"] == 1]
    feb, mar = main[main["cohort"] == "feb"], main[main["cohort"] == "mar"]
    trained = learn_from_february(feb)
    winner, choose = trained["winner"], trained["choose"]
    importance, weights = clue_tables(trained)

    # From here on, March is used only for marking.
    truth = mar["is_churn"].to_numpy()
    p = {name: chance(model, mar) for name, model in trained["final"].items()}
    best = p[winner]
    rule = simple_rule(mar)
    no_renew = (mar["auto_renew_latest"] == 0).to_numpy()
    unseen = (mar["in_feb_labels"] == 0).to_numpy()

    sections = {
        "Choices made on February only": pd.DataFrame(trained["notes"].items(), columns=["item", "value"]),
        "February check (the 'choose' part, so slightly flattering)": rows(
            {"model": name, **scores(choose["is_churn"], chance(model, choose))}
            for name, model in trained["final"].items()),
        "March test": rows({"model": name, **scores(truth, values)} for name, values in p.items()),
        "March test before the probability fix": rows(
            {"model": name, **scores(truth, chance(model, mar))} for name, model in trained["raw"].items()),
        "Same number of people flagged as the simple rule, March": rows(
            [{"method": "Simple rule", **caught(truth, rule)}]
            + [{"method": name, **caught(truth, top(values, rule.sum()))} for name, values in p.items()]),
        "PR-AUC gap on March: boosted trees minus logistic regression (95% range)":
            pr_auc_gap(truth, p["Boosted trees"], p["Logistic regression"]).round(4),
        f"Does the chance mean what it says? {winner}, March": reliability(truth, best).round(1),
        "Adding clues in groups (boosted trees, March)": rows(
            {"clues": name, **{k: v for k, v in scores(truth, chance(m, mar, f)).items() if "%" not in k}}
            for name, (m, f) in trained["ladder"].items()),
        "The same, only people without auto-renew": rows(
            {"clues": name, **{k: v for k, v in scores(truth[no_renew], chance(m, mar[no_renew], f)).items()
                               if "%" not in k}}
            for name, (m, f) in trained["ladder"].items()),
        f"March people who were not in KKBox's February list, {winner}": rows(
            [{"people": int(unseen.sum()), **scores(truth[unseen], best[unseen])}]),
    }

    # What would fresh labels buy? Correct the chances on 20,000 March people, mark on the others.
    fix, test = train_test_split(np.arange(len(mar)), train_size=min(20_000, len(mar) // 4),
                                 stratify=truth, random_state=SEED)
    fresh = CalibratedClassifierCV(FrozenEstimator(trained["raw"][winner]), method="isotonic")
    fresh.fit(mar.iloc[fix][ALL_FEATURES], truth[fix])
    sections["Extra: chances corrected with 20,000 March answers, marked on the rest"] = rows([
        {"version": "February correction", **scores(truth[test], best[test])},
        {"version": "March correction", **scores(truth[test], chance(fresh, mar.iloc[test]))}])

    others = table[(table["cohort"] == "mar") & (table["in_main_analysis"] == 0)]
    others = others.assign(guess=chance(trained["final"][winner], others))
    sections["People outside the main analysis, March"] = others.groupby("status_at_cutoff").agg(
        people=("is_churn", "size"), guessed=("guess", "mean"), actual=("is_churn", "mean")).round(3).reset_index()
    sections["Clues that matter most to the trees (February)"] = importance.round(5)
    sections["Strongest logistic clues (odds ratio above 1 = more likely to leave)"] = weights.round(3)

    keep = ["cohort", "msno", "is_churn", "monthly_list_price", "plan_days", "auto_renew_latest", "cancelled_latest",
            "tenure_days", "in_feb_labels"]
    # February's 'choose' people are saved too, so Session 4 can draw both calibration curves.
    saved = pd.concat([part[keep].assign(p_churn=chance(trained["final"][winner], part), rule_flag=simple_rule(part))
                       for part in (choose, mar)], ignore_index=True)
    return sections, saved


def write_results(sections, path, title="Session 3 model results"):
    lines = [title]
    for heading, table in sections.items():
        lines += ["", f"[{heading}]", table.to_string(index=False)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    source = ROOT / "data" / "processed" / "model_table.parquet"
    if not source.exists():
        raise SystemExit("Run src/build_dataset.py first.")
    started = time.time()
    print("Learning from February, then testing on March (a few minutes)", flush=True)
    sections, saved = evaluate(pd.read_parquet(source))
    saved.to_parquet(source.with_name("scores.parquet"), index=False)
    write_results(sections, ROOT / "outputs" / "model_results.txt")
    print(f"\nFinished in {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
