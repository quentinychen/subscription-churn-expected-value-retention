-- One row per (cohort, msno): what each person's payments looked like at their cutoff date.

DROP TABLE IF EXISTS billing_features;

CREATE TABLE billing_features AS
WITH payments AS (          -- DISTINCT drops the exact duplicates found in the audit
    SELECT DISTINCT
        msno, transaction_date, membership_expire_date, is_auto_renew, is_cancel,
        payment_plan_days, plan_list_price, actual_amount_paid, payment_method_id,
        plan_list_price * 30.0 / NULLIF(payment_plan_days, 0) AS monthly_list_price
    FROM raw_transactions
),
history AS (                -- only payments made on or before the cutoff
    SELECT
        c.cohort, c.cutoff_date, p.*,
        LAG(p.is_auto_renew) OVER oldest_first AS prev_auto_renew,
        LAG(p.monthly_list_price) OVER oldest_first AS prev_monthly_price,
        -- If someone cancels and pays on the same day, the later expiry wins (a plan switch).
        ROW_NUMBER() OVER (
            PARTITION BY c.cohort, c.msno
            ORDER BY p.transaction_date DESC, p.membership_expire_date DESC, p.is_cancel DESC,
                     p.plan_list_price DESC, p.payment_method_id DESC
        ) AS newest
    FROM cohorts c
    JOIN payments p
      ON p.msno = c.msno
     AND p.transaction_date <= c.cutoff_date
    WINDOW oldest_first AS (
        PARTITION BY c.cohort, c.msno
        ORDER BY p.transaction_date, p.membership_expire_date, p.is_cancel,
                 p.plan_list_price, p.payment_method_id
    )
),
latest AS (
    SELECT * FROM history WHERE newest = 1
),
totals AS (
    SELECT
        cohort, msno,
        SUM(is_cancel = 0 AND actual_amount_paid > 0) AS prior_paid_cycles,
        SUM(is_cancel = 1 AND transaction_date > date(cutoff_date, '-90 days')) AS cancel_count_90d,
        MIN(transaction_date) AS first_txn_date
    FROM history
    GROUP BY cohort, msno
)
SELECT
    c.cohort,
    c.msno,
    CASE
        WHEN l.msno IS NULL THEN 'no_history'
        WHEN l.membership_expire_date <= c.cutoff_date THEN 'already_expired'
        -- The target month is the calendar month right after the cutoff.
        WHEN l.membership_expire_date <= date(c.cutoff_date, '+1 day', '+1 month', '-1 day') THEN 'due'
        ELSE 'paid_ahead'
    END AS status_at_cutoff,
    julianday(l.membership_expire_date) - julianday(c.cutoff_date) AS days_to_expiry,
    l.monthly_list_price,
    l.payment_plan_days AS plan_days,
    l.is_auto_renew AS auto_renew_latest,
    CASE WHEN l.msno IS NULL THEN NULL
         WHEN l.prev_auto_renew = 1 AND l.is_auto_renew = 0 THEN 1
         ELSE 0 END AS auto_renew_turned_off,
    l.is_cancel AS cancelled_latest,
    1.0 - l.actual_amount_paid * 1.0 / NULLIF(l.plan_list_price, 0) AS discount_depth,
    l.monthly_list_price - l.prev_monthly_price AS plan_price_delta,
    COALESCE(t.prior_paid_cycles, 0) AS prior_paid_cycles,
    COALESCE(t.cancel_count_90d, 0) AS cancel_count_90d,
    t.first_txn_date,
    l.transaction_date AS last_txn_used
FROM cohorts c
LEFT JOIN latest l ON l.cohort = c.cohort AND l.msno = c.msno
LEFT JOIN totals t ON t.cohort = c.cohort AND t.msno = c.msno;

CREATE UNIQUE INDEX ix_billing ON billing_features (cohort, msno);
