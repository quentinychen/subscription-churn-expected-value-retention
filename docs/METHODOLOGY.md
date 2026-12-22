# Methodology

The [README](../README.md) gives the answer in plain language. This file records the technical choices.

## Cohorts and cutoffs

| Cohort | Labels | Target month | Features use data up to | Role |
|---|---|---|---|---|
| `feb` | `train.csv` | February 2017 | 2017-01-31 | Train and calibrate |
| `mar` | `train_v2.csv` | March 2017 | 2017-02-28 | Final test |

- 100,000 users are sampled from each label file (`random_state=42`).
- Payments come from both transaction files and are filtered by transaction date. `transactions.csv` holds no payment that expires after 2017-03-31; those are in `transactions_v2.csv`, whatever date they were made.
- Listening comes from `user_logs.csv` only, filtered to `date <= cutoff_date`. `user_logs_v2.csv` covers March 2017 and is not loaded.
- If someone cancels and pays on the same day, the later expiry date is used.

## Who is in the main analysis

People whose latest membership known at the cutoff ends in the target month (`status_at_cutoff = 'due'`). Everyone else is reported separately.

| Status at cutoff | feb users | feb churn | mar users | mar churn |
|---|---|---|---|---|
| Due in target month (main analysis) | 88,818 | 5.53% | 89,225 | 7.29% |
| Already paid past target month | 9,483 | 7.12% | 8,777 | 17.33% |
| Already expired | 1,490 | 51.28% | 1,730 | 48.09% |
| No payment on record | 209 | 34.93% | 268 | 51.87% |

### Selection bias in the excluded group

> Among users who had already paid past March by February 28, KKBox's March label file appears to include people partly because of what they did after that date: about 92% of those included had payment activity in March, against about 6% of those left out. We therefore exclude them from the main results and report their 17.3% churn separately.

The evidence is from the full KKBox files. It does not show why this happens, and mid-March cancellation is not the main cause: 237 of the 8,777 sampled users (2.7%) cancelled in March. In contrast, about 97% of users due to expire in March appear in the label file.

## Feature notes

- `usage_momentum` = (seconds in last 14 days + 3600) / (seconds in the 14 days before + 3600). The extra hour stops near-zero listening from producing extreme ratios.
- `days_since_last_listen` is capped at 30.
- `tenure_days` uses the registration date, or the first payment if there is none.
- Ages outside 1 to 100 are treated as missing, with an `age_missing` flag.

## Checks that stop the build

One row per person and cohort, no missing labels, no payment or listening used from after the cutoff, dates stored as text, and a non-empty set of later payments that the filter had to remove. `tests/test_features.py` also adds fake future data and requires identical features.

## Models (Session 3)

- **Split:** the February main-analysis group is divided 70% learn / 15% calibrate / 15% choose, stratified on churn. All choices (tree settings, calibration method, winning model) use February only. March is used once, for marking.
- **Simple rule:** auto-renew is off, or the last transaction was a cancellation.
- **Logistic regression:** median imputation with missing-value flags, log of long-tailed features, scaling, and one-hot categories.
- **Boosted trees:** `HistGradientBoostingClassifier`, six settings compared by log loss on the choose part.
- **Calibration:** none, sigmoid and isotonic are compared by log loss on the choose part.
- **Comparison with the rule:** each model flags the same number of people as the rule, so precision and recall are comparable.
- **Ablation:** member details, then billing, then listening, also shown for people without auto-renew.
- **Extra test:** the winner is recalibrated on 20,000 March users and scored on the rest. This shows what fresh labels would add and is not the headline result.

The February "choose" scores are slightly flattering because that part was used to make choices. Before the first real run, the script was tried with a held-back slice of February standing in for March, so nothing was adjusted after seeing March results.

### March results (89,225 people, 7.29% churn)

| Model | PR-AUC | ROC-AUC | Brier | Log loss | Mean guess |
|---|---|---|---|---|---|
| Logistic regression | 0.503 | 0.844 | 0.0489 | 0.1825 | 5.65% |
| Boosted trees (winner on February) | 0.513 | 0.872 | 0.0482 | 0.1771 | 5.58% |

- **Against the simple rule:** with 11,223 people flagged by each, precision is 39.4% for the rule and 39.7% for both models; recall is 68.0% and 68.5%. The model's advantage is that it ranks people, not that it finds many more leavers.
- **Calibration:** chances run low on March (5.6% guessed, 7.3% actual) because February churn was lower. Correcting with 20,000 March answers brings the mean guess to 7.4% on the remaining people, with almost no change in log loss (0.1765 to 0.1766).
- **Ablation (PR-AUC):** member details 0.183, plus billing 0.510, plus listening 0.513. Without auto-renew: 0.353, 0.651, 0.639. Listening adds little beyond billing.
- **High-risk group:** 168 people have a chance of 80% or more.
- **People not in the February label file** (8,046) churn far more (39.2%), and the model guesses 27.5% for them.

## Offer economics (Session 4)

For a person with chance `p` of leaving, save rate `s`, offer cost `Cd` and outreach cost `Cc`:

- `V = monthly price x margin x months kept`
- `EV = p x s x (V - Cd) - (1 - p) x Cd - Cc`
- Break-even `p = (Cd + Cc) / (s x (V - Cd) + Cd)`

**Assumptions, not KKBox facts:** 70% margin, 6 months kept, NT$15 outreach, save rates of 5% to 25%. The data contains no offers, so these results are scenarios. Only an A/B test can measure a real save rate.

**Scope:** March main-analysis people on paid plans of 28 to 31 days (86,953 people, 5.3% churn). Shorter or longer plans (2,215 people, 81.7% churn) and free or unknown prices (57 people) are left out, because "one month free" means something different for them.

**Marking:** people are chosen with predicted chances only, then valued on who really left. The rule and random policies use the exact average over all random picks rather than 100 draws.

| Offer (saves 10%) | People with EV above zero | Really left | Net value, NT$ |
|---|---|---|---|
| One month free | 29 | 79.3% | -277 |
| Half a month off | 257 | 80.2% | 3,828 |
| Reminder only | 4,964 | 36.9% | 48,463 |

These rows use the same save rate to isolate the effect of cost. A reminder would probably save fewer people than a free month. For the riskiest 1% of people to pay for themselves, a free month must save 26.5% of leavers, half a month 13.6% and a reminder 3.8%.

**EV ranking against churn ranking:** for a reminder the two lists give nearly the same value. For a free month, EV ranking loses less at large budgets, mainly by choosing cheaper plans, but both lose money, so the useful decision is when to stop.

**Break-even for the reminder group:** the 4,964 reminders cost NT$74,460 and bring in NT$122,923 at a 10% save rate, so they break even at a save rate of about 6.1% (74,460 / 122,923 x 10%). These people were chosen assuming 10%; at 5%, only 1,258 people would be worth a reminder.

### Sizing an experiment

Take people the model marks as worth a reminder and send it to a random half. If 36.9% leave without a message and the reminder keeps 1 in 10 of them, 33.2% leave with it. With a 5% two-sided test and 80% power, the number needed in each half is:

`n = (1.96 + 0.84)^2 x (0.369 x 0.631 + 0.332 x 0.668) / (0.369 - 0.332)^2`, which is about 2,600 when the unrounded rates are used.

A weaker reminder needs a much bigger test: about 10,600 people in each half to detect one that keeps 1 in 20.

## Limits

- The save rates, margin, months kept and outreach cost are assumptions. The data holds no offers.
- There is one test month. A single month can't show how stable the model is over time.
- The chances run low on March, so the "send only when EV is above zero" lists are smaller than they would be with well-matched chances.
- It is not known why KKBox's March label file includes some paid-ahead people and not others.

## Tests

Each step has its own tests on made-up data, and `tests/test_whole_project.py` runs all the steps in order, from raw files to the final report and charts.
