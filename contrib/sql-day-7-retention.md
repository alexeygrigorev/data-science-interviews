# SQL interview question about day-7 retention

A product records one row for every activity in `events(user_id, activity_day)`. The same user can have multiple events on one day. Activity days are ISO dates in an agreed reporting timezone.

Calculate exact day-7 retention for users whose first recorded activity was January 1, 2026. This is the cohort for the denominator. Count a cohort member in the numerator if they had any activity exactly seven calendar days later. Assume the available history includes each user's first activity and the full return day. With truncated history, the query measures retention for users first observed within that history.

<details>
<summary>Worked answer in SQLite</summary>

Find each user's first day before filtering for the cohort date. Use `EXISTS` to give each cohort member a single yes-or-no return value, even if they logged multiple events on the return day.

```sql
CREATE TABLE events (user_id TEXT NOT NULL, activity_day TEXT NOT NULL);
INSERT INTO events VALUES
  ('a', '2026-01-01'), ('a', '2026-01-01'),
  ('a', '2026-01-08'), ('a', '2026-01-08'),
  ('b', '2026-01-01'), ('b', '2026-01-07'),
  ('c', '2026-01-01'), ('c', '2026-01-09'),
  ('d', '2025-12-31'), ('d', '2026-01-01'), ('d', '2026-01-08');

WITH first_days AS (
  SELECT user_id, MIN(activity_day) AS first_day
  FROM events
  GROUP BY user_id
),
cohort AS (
  SELECT user_id, first_day
  FROM first_days
  WHERE first_day = '2026-01-01'
),
counts AS (
  SELECT COUNT(*) AS cohort_size,
         COUNT(CASE WHEN EXISTS (
           SELECT 1
           FROM events AS e
           WHERE e.user_id = cohort.user_id
             AND e.activity_day = DATE(cohort.first_day, '+7 days')
         ) THEN 1 END) AS returned
  FROM cohort
)
SELECT cohort_size, returned,
       ROUND(100.0 * returned / NULLIF(cohort_size, 0), 2) AS retention_pct
FROM counts;
```

Three users qualify and one returns on day seven, yielding **33.33%**. Users b and c remain in the denominator even though they return on days six and eight. User d joined the recorded activity stream earlier. An empty cohort yields `NULL` for the rate.

</details>

For another fixture, try [Israel Diego Guerra’s free browser exercise](https://israeldi.github.io/practice/sql-day-7-retention/#predict-and-check-the-answer).
