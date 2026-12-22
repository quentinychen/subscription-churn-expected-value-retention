# Subscription Retention Targeting

When is a retention offer worth sending? Work in progress: the data is loaded (Session 1) and turned into one row per person (Session 2), a model learns from February and is tested on March (Session 3), and the results are turned into a money decision (Session 4). Method and data notes are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## What it found so far

If each offer keeps 1 in 10 people who were about to leave, a free month is worth sending to almost nobody. A cheap, well-aimed reminder can pay.

| Offer | People worth sending to (of 86,953) | Net value |
| --- | --- | --- |
| One month free | 29 | about NT$0 (-277) |
| Half a month off | 257 | NT$3,828 |
| Reminder only | 4,964 | NT$48,463 |

![Net value by offer](outputs/chart_net_value.png)

These are scenarios, not measured savings: the data has no real offers in it. They assume a 70% margin, 6 more months from each person kept and NT$15 per message. The same save rate is used for every offer, though a reminder would probably keep fewer people than a free month.

## What is in this repository

| Folder | What it holds |
| --- | --- |
| `src/` | The Python scripts, run in the order below |
| `sql/` | The data checks and the features |
| `tests/` | Tests on made-up data |
| `docs/` | The method, the decisions and the limits, plus the [project plan](docs/blueprint-revision-2.pdf) |
| `outputs/` | Result summaries (group totals only) and charts |

The KKBox data is not included. Get it from the [Kaggle competition page](https://www.kaggle.com/c/kkbox-churn-prediction-challenge).

## Run it (Windows, VS Code)

1. Put the KKBox files from Kaggle in `data/raw/`. The `.7z` files can stay compressed.
2. Open this folder in VS Code, then open a terminal (**Terminal > New Terminal**).
3. Set up once:
   ```
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
4. Do a trial run, then the full run:
   ```
   .venv\Scripts\python src\load_data.py --trial
   .venv\Scripts\python src\load_data.py
   ```
5. Build the model table:
   ```
   .venv\Scripts\python src\build_dataset.py
   ```
6. Train and test the model:
   ```
   .venv\Scripts\python src\train_and_evaluate.py
   ```
7. Work out when an offer is worth sending, and draw the charts:
   ```
   .venv\Scripts\python src\optimize_targeting.py
   ```

The full run writes `data/processed/retention.db` and a short `outputs/audit_summary.txt`. It is safe to stop and run again. The build writes `data/processed/model_table.parquet` and `outputs/group_check.txt`. Training writes `data/processed/scores.parquet` and `outputs/model_results.txt`. The last step writes `outputs/targeting_results.txt`, three charts and `outputs/scored_test_accounts.csv` (one row per person, so it is not committed).

Tests use made-up data and don't need the Kaggle files: `.venv\Scripts\python -m pytest`
