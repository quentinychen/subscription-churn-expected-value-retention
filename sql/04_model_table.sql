-- Put everything side by side: one row per (cohort, msno), ready for the model.

DROP TABLE IF EXISTS model_table;

CREATE TABLE model_table AS
SELECT
    c.cohort, c.msno, c.cutoff_date, c.is_churn, c.in_feb_labels,
    b.status_at_cutoff,
    b.status_at_cutoff = 'due' AS in_main_analysis,

    -- Billing
    b.days_to_expiry, b.monthly_list_price, b.plan_days, b.auto_renew_latest, b.auto_renew_turned_off,
    b.cancelled_latest, b.discount_depth, b.plan_price_delta, b.prior_paid_cycles, b.cancel_count_90d,
    -- Payment history starts in 2015, so prefer the sign-up date.
    julianday(c.cutoff_date) - julianday(
        CASE WHEN m.registration_init_time <= c.cutoff_date THEN m.registration_init_time
             ELSE b.first_txn_date END) AS tenure_days,

    -- Listening
    u.has_usage_logs, u.active_days_7d, u.active_days_30d, u.days_since_last_listen,
    u.total_secs_7d, u.total_secs_30d, u.usage_momentum, u.completion_rate, u.avg_daily_unique_songs_30d,

    -- Member details
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd END AS age,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS age_missing,
    m.gender, m.city, m.registered_via,

    -- Kept only so the build can prove nothing after the cutoff was used
    b.last_txn_used, u.last_log_used
FROM cohorts c
JOIN billing_features b ON b.cohort = c.cohort AND b.msno = c.msno
JOIN usage_features u ON u.cohort = c.cohort AND u.msno = c.msno
LEFT JOIN members m ON m.msno = c.msno;
