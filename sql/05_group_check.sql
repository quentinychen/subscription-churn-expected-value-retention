-- Totals only, no user IDs. Checks who is in the main analysis and that no later data was used.

-- name: Churn by what we knew at the cutoff ("due" is the main analysis)
SELECT cohort, status_at_cutoff, COUNT(*) AS users,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY cohort), 1) AS pct_of_group,
       SUM(is_churn) AS churners, ROUND(100.0 * AVG(is_churn), 2) AS churn_pct
FROM model_table
GROUP BY cohort, status_at_cutoff
ORDER BY cohort, users DESC;

-- name: What paid-ahead people did in the target month
WITH later AS (
    SELECT m.cohort, m.msno, m.is_churn, MAX(t.is_cancel) AS cancelled
    FROM model_table m
    LEFT JOIN raw_transactions t
      ON t.msno = m.msno AND t.transaction_date > m.cutoff_date
     AND t.transaction_date <= date(m.cutoff_date, '+1 day', '+1 month', '-1 day')
    WHERE m.status_at_cutoff = 'paid_ahead'
    GROUP BY m.cohort, m.msno, m.is_churn
)
SELECT cohort,
       CASE WHEN cancelled IS NULL THEN 'no payment activity'
            WHEN cancelled = 1 THEN 'cancelled' ELSE 'paid, no cancel' END AS next_month,
       COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 1) AS churn_pct
FROM later
GROUP BY cohort, next_month;

-- name: Latest dates used (must not be after the cutoff)
SELECT cohort, cutoff_date, MAX(last_txn_used) AS last_payment_used, MAX(last_log_used) AS last_listen_used
FROM model_table
GROUP BY cohort, cutoff_date;

-- name: Rows after the cutoff that were left out
SELECT c.cohort,
       (SELECT COUNT(*) FROM raw_transactions t JOIN cohorts x ON x.msno = t.msno
        WHERE x.cohort = c.cohort AND t.transaction_date > x.cutoff_date) AS later_payments,
       (SELECT COUNT(*) FROM user_logs u JOIN cohorts x ON x.msno = u.msno
        WHERE x.cohort = c.cohort AND u.date > x.cutoff_date) AS later_listening_days
FROM (SELECT DISTINCT cohort FROM cohorts) c;

-- name: Main analysis, churn by auto-renew
SELECT cohort, auto_renew_latest, COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 2) AS churn_pct
FROM model_table WHERE in_main_analysis = 1
GROUP BY cohort, auto_renew_latest;

-- name: Main analysis, churn by days active in the last 30
SELECT cohort, auto_renew_latest,
       CASE WHEN active_days_30d = 0 THEN 'a: none' WHEN active_days_30d <= 15 THEN 'b: 1-15'
            ELSE 'c: 16-30' END AS active_days,
       COUNT(*) AS users, ROUND(100.0 * AVG(is_churn), 1) AS churn_pct
FROM model_table WHERE in_main_analysis = 1
GROUP BY cohort, auto_renew_latest, active_days;
