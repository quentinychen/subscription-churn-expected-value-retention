# When is a retention offer worth sending?

A music subscription company can guess who is about to cancel. The harder question is whether sending those people an offer makes money. This project predicts who will leave, then works out who is worth contacting, using public data from the KKBox music service.

## The answer

**Don't send free months. Test a cheap reminder on the people most likely to leave.**

Most people were going to renew anyway, so a free month is mostly given to people who didn't need one. A reminder gives nothing away, so it can be worth sending even when the guess is wrong. This is what happens if each offer keeps 1 in 10 people who were about to leave:

| Offer | People worth sending to (of 86,953) | Share who really left | Net value |
| --- | --- | --- | --- |
| One month free | 29 | 79.3% | about NT$0 (-277) |
| Half a month off | 257 | 80.2% | NT$3,828 |
| Reminder only | 4,964 | 36.9% | NT$48,463 |

![Net value by offer](outputs/chart_net_value.png)

**These are scenarios, not measured savings.** The data has no real offers in it, so how many people an offer keeps is an assumption. Other assumptions are a 70% margin, 6 more months from each person kept, and NT$15 per message.

## What would change the answer

- **How well the reminder works.** Those 4,964 reminders pay for themselves only if they keep about 6 in 100 of the people who were leaving. At 5 in 100 they would lose money.
- **How well a free month works.** Sent to the riskiest 1%, it needs to keep 26.5 in 100 leavers. A reminder needs 3.8.
- **How long people stay.** If each person kept stays 12 more months instead of 6, a free month is worth sending to 391 people instead of 29.

## What to do next

Run an experiment before spending on a full campaign. Take people the model marks as worth a reminder, send it to a random half, and compare how many leave. About 2,600 people in each half is enough to detect a reminder that keeps 1 in 10 leavers. The [method notes](docs/METHODOLOGY.md#sizing-an-experiment) show the sum.

## How good are the predictions?

The model learned from February 2017 and was tested once on March 2017. It uses only what was known before each month began.

- **It ranks people well.** With reminders for the riskiest 5%, the model's list is worth NT$48,246, against NT$17,711 for a simple rule (auto-renew is off, or the last action was a cancellation).
- **It is no better than the rule at a yes-or-no answer.** When both flag the same number of people, 39.7% of the model's picks left, against 39.4% of the rule's.
- **Its chances run low.** It guessed that 5.6% would leave, and 7.3% did, because fewer people left in February than in March.
- **Payment history does nearly all the work.** Listening habits add very little.

## Limits

- The money results cover paid monthly plans only. The 2,215 people on shorter or longer plans left far more often (81.7%) and need their own analysis.
- About 11% of the March sample is outside the main analysis, because those people were not due to renew that month or had no payment on record. Their results are reported separately.
- This is one test month from 2017, for one company. The model would need checking on newer data before real use.

## What is in this repository

| Folder | What it holds |
| --- | --- |
| `src/` | The Python scripts, run in the order below |
| `sql/` | The data checks and the features |
| `tests/` | Tests on made-up data |
| `docs/` | The [method notes](docs/METHODOLOGY.md) and the [project plan](docs/blueprint-revision-2.pdf) |
| `outputs/` | Result summaries (group totals only) and charts |

The KKBox data is not included. Get it from the [Kaggle competition page](https://www.kaggle.com/c/kkbox-churn-prediction-challenge).

## Run it yourself (Windows, VS Code)

1. Put these files from Kaggle in `data/raw/`: `train`, `train_v2`, `members_v3`, `transactions`, `transactions_v2` and `user_logs`. They can stay as `.7z` files.
2. Open this folder in VS Code, then open a terminal (**Terminal > New Terminal**).
3. Set up once:
   ```
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
4. Check that everything works. The tests use made-up data, so they don't need the Kaggle files:
   ```
   .venv\Scripts\python -m pytest
   ```
5. Run the steps in order:
   ```
   .venv\Scripts\python src\load_data.py --trial
   .venv\Scripts\python src\load_data.py
   .venv\Scripts\python src\build_dataset.py
   .venv\Scripts\python src\train_and_evaluate.py
   .venv\Scripts\python src\optimize_targeting.py
   ```

| Script | What it does | What it writes |
| --- | --- | --- |
| `load_data.py` | Samples 100,000 people for each month and loads their history. `--trial` is a quick check first; the full run reads 392 million listening rows. | `outputs/audit_summary.txt` |
| `build_dataset.py` | Builds one row per person, using nothing from after the cutoff date | `outputs/group_check.txt` |
| `train_and_evaluate.py` | Learns from February and tests on March | `outputs/model_results.txt` |
| `optimize_targeting.py` | Works out which offers are worth sending | `outputs/targeting_results.txt` and three charts |

The scripts also write files with one row per person (in `data/processed/`, and `outputs/scored_test_accounts.csv`). Those are not included here.
