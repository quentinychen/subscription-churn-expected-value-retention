# When is a Retention Offer Worth Sending?

Subscription companies often send a discount or a free month to people who might cancel. This project asks when that makes money and when it wastes it, using real, anonymous records from KKBox, a music streaming service based in Taiwan.

**The short answer: if every offer works equally well, a free month isn't worth sending. Test a cheap reminder on the people most likely to leave.** That could flip if free months work much better than reminders ([see how](#what-would-change-the-answer)).

**Built with:** Python (pandas, scikit-learn), SQL (SQLite) and pytest. The model is gradient-boosted trees, trained on one month and tested on the next. ROC-AUC is 0.87 and PR-AUC is 0.51, where random guessing would score 0.50 and 0.07.

New to this topic? Read on from here. If you know the business side, skip to [the results](#the-results) or [how to run it](#run-it-yourself-windows-vs-code).

## The Idea in Plain Words

A subscription business earns money each time a customer renews. When a customer stops renewing, that is called **churn**. To prevent it, the company can send a **retention offer**, such as a free month.

The catch is that nobody knows for sure who is about to leave, so some offers go to people who would have paid anyway. Each of those gives money away for nothing.

**An example with 1,000 customers.** Say each one pays NT$149 a month (New Taiwan dollars, about US$5). About 53 are going to leave and 947 will stay. The company sends an offer that changes the mind of 1 in 10 leavers, so it keeps about 5 people. Each person kept is worth about NT$626 in future profit.

| What the company does | Gained from people kept | Cost of free months | Cost of sending messages | Result |
| --- | --- | --- | --- | --- |
| Gives all 1,000 a free month | NT$3,317 | NT$141,893 | NT$15,000 | **loses NT$153,576** |
| Sends all 1,000 a reminder with no discount | NT$3,317 | nothing | NT$15,000 | **loses NT$11,683** |
| Sends a reminder to 1,000 higher-risk people, of whom 369 are leaving | NT$23,092 | nothing | NT$15,000 | **makes NT$8,092** |

So two things matter: **what the offer costs** and **how well you pick who gets it**. A computer model does the picking, and this project works out where the line is.

<details>
<summary>Where the example's numbers come from</summary>

- 5.3% of the paid monthly customers in this project left in March 2017, which is 53 in 1,000. In the group the model picked for a reminder, 36.9% left, which is 369 in 1,000.
- A person kept is worth NT$149 x 70% profit x 6 more months = NT$626. The 70%, the 6 months, the 1 in 10 and the NT$15 per message are assumptions, not KKBox facts.
- Free months are paid for by the 947 who would have stayed and the 5 or so who were kept. People who leave anyway don't use theirs.
- The example gives everyone the same price. The real results below use each person's own price.

</details>

### Words used on this page

| Word | What it means |
| --- | --- |
| Churn | A customer stops renewing. Here, they did not renew within 30 days of their membership ending. |
| Retention offer | Something sent to make a customer stay |
| Model | A program that learns patterns from past customers and gives each new one a chance of leaving, such as 40% |
| Save rate | Of the people who were leaving, the share an offer keeps |
| Break-even | The point where an offer neither makes nor loses money |
| Net value | Money gained from the people kept, minus the cost of the offers and messages |
| Auto-renew | The membership is charged again automatically unless the customer turns it off |

## How the Project Works

1. **Collect** each customer's payments, listening and basic details.
2. **Freeze time** just before the month begins. The model may use only what was known that day, so it can't peek at the answer.
3. **Learn** from February 2017: which kinds of customers left?
4. **Test** on March 2017: give each customer a chance of leaving, then compare with who really left.
5. **Do the money math** for each customer and offer, and send only when the expected gain is more than the cost.

## Where the Data comes from

I downloaded the data from Kaggle, a website that hosts data science competitions. KKBox provided it for the [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge), part of the WSDM Cup 2018, a contest run alongside an academic conference on web search and data mining.

Customers appear as scrambled ID codes, with no names. These are the files I used:

| File | What it holds |
| --- | --- |
| `train` | Who left, among memberships ending in February 2017 |
| `train_v2` | Who left, among memberships ending in March 2017 |
| `members_v3` | City, age, gender, sign-up method and sign-up date |
| `transactions`, `transactions_v2` | Each payment: date, price, plan length, auto-renew and cancellations |
| `user_logs` | Daily listening: songs played and time spent (392 million rows, January 2015 to February 2017) |

The full files are too big to work with comfortably on a laptop, so I took a random sample of 100,000 people for each month.

**What the data doesn't have:** any record of offers being sent. It shows who left, but not who an offer would have kept. That is why the money results are "what if" scenarios.

**The data is not in this repository.** To get it, sign in to Kaggle, open the [competition page](https://www.kaggle.com/c/kkbox-churn-prediction-challenge) and accept the rules.

## The Results

This is what happens with KKBox's customers if each offer keeps 1 in 10 people who were about to leave, and is sent only to people it is expected to make money on:

| Offer | People worth sending to (of 86,953) | Share of them who really left | Net value |
| --- | --- | --- | --- |
| One month free | 29 | 79.3% | about NT$0 (-277) |
| Half a month off | 257 | 80.2% | NT$3,828 |
| Reminder only | 4,964 | 36.9% | NT$48,463 |

A free month costs so much that it only makes sense for someone almost certain to leave, and very few people are. A reminder gives nothing away, so it can be worth sending even when the guess is wrong.

![Net value by offer](outputs/chart_net_value.png)

**How to read the chart:** moving right means sending the offer to more people. Above the black zero line the company makes money, and below it the company loses money. Each colour is a different way of choosing who gets the offer. The two panels use different scales.

**These are scenarios, not measured savings.** They assume a 70% margin (the share of the price kept as profit), 6 more months from each person kept, and NT$15 (about US$0.50) per message. They also use the same save rate for every offer, though a reminder would probably keep fewer people than a free month.

## What would change the answer

- **How well the reminder works.** Those 4,964 reminders pay for themselves only if they keep about 6 in 100 of the people who were leaving. At 5 in 100 they would lose money.
- **Whether a free month works much better than a reminder.** The table above gives both the same save rate. If a free month kept 25 in 100 leavers and a reminder only 5, the free month would win: NT$11,978 against NT$4,251.
- **How well a free month works on its own.** Sent to the 1% of people most likely to leave, it needs to keep 26.5 in 100 leavers to pay for itself. A reminder needs 3.8.
- **How long people stay.** If each person kept stays 12 more months instead of 6, a free month is worth sending to 391 people instead of 29.

## What to do next

Run an experiment before spending on a full campaign. Take people the model marks as worth a reminder, send it to a random half, and compare how many leave. About 2,600 people in each half is enough to detect a reminder that keeps 1 in 10 leavers. This would replace the assumed save rate with a measured one. The [method notes](docs/METHODOLOGY.md#sizing-an-experiment) show the sum.

## How good are the Predictions?

The model learned from February 2017 and was tested once on March 2017. It uses only what was known before each month began.

- **It ranks people well.** I compared it with a simple rule: auto-renew is off, or the last action was a cancellation. With reminders for 5% of people, the model's list is worth NT$48,246 against NT$17,711. The rule does better with a bigger list, reaching NT$35,417 at 10% of people, but that's still below the model's NT$48,246 at 5%.
- **It is no better than the rule at a yes-or-no answer.** When both flag the same number of people, 39.7% of the model's picks left, against 39.4% of the rule's.
- **Its chances run low.** It guessed that 5.6% would leave, and 7.3% did, because fewer people left in February than in March.
- **Payment history does nearly all the work.** Listening habits add very little.

Three churn rates appear on this page, and they cover different groups:

| Rate | What it is | Who it covers |
| --- | --- | --- |
| 5.3% | Really left in March | The 86,953 people on paid monthly plans, used for the money results |
| 7.3% | Really left in March | All 89,225 people due to renew, used to test the model |
| 5.6% | The model's guess for March | The same 89,225 people |

## Limits

- The money results cover paid monthly plans only. The 2,215 people on shorter or longer plans left far more often (81.7%) and need their own analysis.
- About 11% of the March sample is outside the main analysis, because those people were not due to renew that month or had no payment on record. Their results are reported separately.
- This is one test month from 2017, for one company. The model would need checking on newer data before real use.

## What is in this Repository

| Folder | What it holds |
| --- | --- |
| `src/` | The Python scripts, run in the order below |
| `sql/` | The data checks and the features |
| `tests/` | Tests on made-up data |
| `docs/` | The [method notes](docs/METHODOLOGY.md) |
| `outputs/` | Result summaries (group totals only) and charts |

## How I built this

I wanted to learn how to apply Python and SQL to a realistic problem, and to test how well I could analyze data the way I might have to on the job.

I'm still learning, so I built this with Claude's help. It helped write and fix the code and the documentation, and taught me the parts I didn't know yet.

## Run it yourself (Windows, VS Code)

1. Download the six files listed under [Where the data comes from](#where-the-data-comes-from) and put them in `data/raw/`. They can stay as `.7z` files.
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
