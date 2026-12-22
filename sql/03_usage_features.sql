-- One row per (cohort, msno): listening in the 30 days up to and including the cutoff.

DROP TABLE IF EXISTS usage_features;

CREATE TABLE usage_features AS
WITH recent AS (
    SELECT
        c.cohort, c.msno, u.*,
        julianday(c.cutoff_date) - julianday(u.date) AS days_ago    -- 0 = the cutoff day itself
    FROM cohorts c
    JOIN user_logs u
      ON u.msno = c.msno
     AND u.date <= c.cutoff_date                       -- never look past the cutoff
     AND u.date > date(c.cutoff_date, '-30 days')
)
SELECT
    c.cohort,
    c.msno,
    MAX(r.date IS NOT NULL) AS has_usage_logs,
    COUNT(CASE WHEN r.days_ago < 7 THEN 1 END) AS active_days_7d,
    COUNT(r.date) AS active_days_30d,
    COALESCE(MIN(r.days_ago), 30) AS days_since_last_listen,        -- 30 means "30 or more"
    COALESCE(SUM(CASE WHEN r.days_ago < 7 THEN r.total_secs END), 0) AS total_secs_7d,
    COALESCE(SUM(r.total_secs), 0) AS total_secs_30d,
    -- Last 14 days against the 14 before. Adding an hour to both keeps tiny numbers calm.
    (COALESCE(SUM(CASE WHEN r.days_ago < 14 THEN r.total_secs END), 0) + 3600.0)
      / (COALESCE(SUM(CASE WHEN r.days_ago >= 14 AND r.days_ago < 28 THEN r.total_secs END), 0) + 3600.0)
      AS usage_momentum,
    SUM(r.num_100) * 1.0 / NULLIF(SUM(r.num_25 + r.num_50 + r.num_75 + r.num_985 + r.num_100), 0)
      AS completion_rate,
    AVG(r.num_unq) AS avg_daily_unique_songs_30d,
    MAX(r.date) AS last_log_used
FROM cohorts c
LEFT JOIN recent r ON r.cohort = c.cohort AND r.msno = c.msno
GROUP BY c.cohort, c.msno;

CREATE UNIQUE INDEX ix_usage ON usage_features (cohort, msno);
