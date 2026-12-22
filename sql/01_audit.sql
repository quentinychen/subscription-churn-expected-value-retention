-- Data-quality counts for the loaded sample. Results contain totals only, no user IDs.
-- "pct" columns are percentages of the group on that row.

-- name: Load details
SELECT item, value FROM load_info;

-- name: Row counts
SELECT 'cohorts' AS table_name, COUNT(*) AS row_count FROM cohorts
UNION ALL SELECT 'members', COUNT(*) FROM members
UNION ALL SELECT 'raw_transactions', COUNT(*) FROM raw_transactions
UNION ALL SELECT 'user_logs', COUNT(*) FROM user_logs;

-- name: Groups
SELECT cohort, cutoff_date, COUNT(*) AS users, COUNT(DISTINCT msno) AS distinct_users,
       SUM(is_churn IS NULL) AS missing_labels,
       ROUND(100.0 * AVG(is_churn), 2) AS churn_pct,
       ROUND(100.0 * AVG(in_feb_labels), 1) AS in_feb_labels_pct
FROM cohorts
GROUP BY cohort, cutoff_date;

-- name: Transaction dates by file
SELECT source, COUNT(*) AS row_count,
       MIN(transaction_date) AS first_txn, MAX(transaction_date) AS last_txn,
       MIN(membership_expire_date) AS first_expiry, MAX(membership_expire_date) AS last_expiry
FROM raw_transactions
GROUP BY source;

-- name: Log dates kept
SELECT MIN(date) AS first_log, MAX(date) AS last_log, COUNT(DISTINCT date) AS days FROM user_logs;

-- name: Dates not stored as YYYY-MM-DD text (should be 0)
SELECT
    (SELECT COUNT(*) FROM raw_transactions
     WHERE transaction_date IS NULL OR typeof(transaction_date) <> 'text'
        OR transaction_date NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]') AS bad_txn_dates,
    (SELECT COUNT(*) FROM raw_transactions
     WHERE membership_expire_date IS NULL OR typeof(membership_expire_date) <> 'text'
        OR membership_expire_date NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]') AS bad_expiry_dates,
    (SELECT COUNT(*) FROM user_logs
     WHERE date IS NULL OR typeof(date) <> 'text'
        OR date NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]') AS bad_log_dates;

-- name: Transactions before and after each cutoff
SELECT c.cohort,
       SUM(t.transaction_date <= c.cutoff_date) AS usable,
       SUM(t.transaction_date > c.cutoff_date) AS after_cutoff_to_exclude
FROM cohorts c
JOIN raw_transactions t ON t.msno = c.msno
GROUP BY c.cohort;

-- name: Billing oddities
SELECT
    (SELECT SUM(n - 1) FROM (
        SELECT COUNT(*) AS n FROM raw_transactions
        GROUP BY msno, transaction_date, membership_expire_date, payment_method_id, payment_plan_days,
                 plan_list_price, actual_amount_paid, is_auto_renew, is_cancel)) AS exact_duplicates,
    (SELECT COUNT(*) FROM (
        SELECT 1 FROM raw_transactions GROUP BY msno, transaction_date
        HAVING MAX(is_cancel) = 1 AND MIN(is_cancel) = 0)) AS same_day_cancel_and_pay,
    SUM(actual_amount_paid = 0 AND plan_list_price > 0) AS free_despite_list_price,
    SUM(plan_list_price = 0) AS zero_list_price,
    SUM(payment_plan_days = 0) AS zero_day_plans
FROM raw_transactions;

-- name: Most common monthly plan prices (28 to 31 days, NT$)
SELECT plan_list_price, COUNT(*) AS row_count,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM raw_transactions
WHERE payment_plan_days BETWEEN 28 AND 31
GROUP BY plan_list_price
ORDER BY row_count DESC
LIMIT 6;

-- name: Member details
SELECT c.cohort,
       ROUND(100.0 * AVG(m.msno IS NULL), 1) AS no_member_row_pct,
       ROUND(100.0 * AVG(CASE WHEN m.msno IS NOT NULL THEN m.bd IS NULL OR m.bd NOT BETWEEN 1 AND 100 END), 1)
           AS unusable_age_pct,
       ROUND(100.0 * AVG(CASE WHEN m.msno IS NOT NULL THEN m.gender IS NULL END), 1) AS missing_gender_pct
FROM cohorts c
LEFT JOIN members m ON m.msno = c.msno
GROUP BY c.cohort;

-- name: Users with and without listening in the 30 days up to the cutoff
WITH flagged AS (
    SELECT c.cohort, c.is_churn, EXISTS (
        SELECT 1 FROM user_logs u
        WHERE u.msno = c.msno AND u.date <= c.cutoff_date AND u.date > date(c.cutoff_date, '-30 days')
    ) AS listened
    FROM cohorts c
)
SELECT cohort, listened, COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 2) AS churn_pct
FROM flagged
GROUP BY cohort, listened;

-- name: Repeated user-days in the log (should be 0)
SELECT COUNT(*) AS repeated_user_days
FROM (SELECT 1 FROM user_logs GROUP BY msno, date HAVING COUNT(*) > 1);

-- name: Users with and without a payment before the cutoff
-- The February group uses transactions.csv only, as the feature query will.
WITH flagged AS (
    SELECT c.cohort, c.is_churn, EXISTS (
        SELECT 1 FROM raw_transactions t
        WHERE t.msno = c.msno AND t.transaction_date <= c.cutoff_date
          AND (c.cohort = 'mar' OR t.source = 'v1')
    ) AS has_history
    FROM cohorts c
)
SELECT cohort, has_history, COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 2) AS churn_pct
FROM flagged
GROUP BY cohort, has_history;

-- name: March group with and without pre-March rows in transactions_v2 (a big gap is a warning)
WITH flagged AS (
    SELECT c.is_churn, EXISTS (
        SELECT 1 FROM raw_transactions t
        WHERE t.msno = c.msno AND t.source = 'v2' AND t.transaction_date <= c.cutoff_date
    ) AS has_late_rows
    FROM cohorts c
    WHERE c.cohort = 'mar'
)
SELECT has_late_rows, COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 2) AS churn_pct
FROM flagged
GROUP BY has_late_rows;
