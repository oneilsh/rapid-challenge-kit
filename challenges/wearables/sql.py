"""SQL for the wearables challenge's derived tables: cohort diagnoses, Fitbit wear days and
acute-care episodes, one row per person (the pooled `ALL` row of the audits).

Ported from rapid-challenges audits/wearables_timing.py (`timing_ctes`, daily summaries
only) and audits/wearables_events.py (`events_ctes`, without the EHR-site join), commit
eb75d84. Persons are restricted by JOINs to the `cohort` CTE (BigQuery rejects the
correlated IN form). Only cohort-sized rows come back; prediction dates and labels are
computed in pandas (`derive.py`).

Params (`cohort_params`): @mondo ARRAY<STRING>, @cid ARRAY<INT64> (the rare map),
@min_dx_dates INT64, @washout INT64 (visit starts this many days apart or fewer share an
episode), @ip_overnight BOOL (an episode is inpatient only with a stay), @limit_persons
INT64 (0 = everyone; else the lowest N person_ids among diagnosed persons with a Fitbit
day, for smoke runs).
"""
from __future__ import annotations

import pandas as pd

ALL = "ALL"
# (table, candidate date columns): the Fitbit daily summaries. A Fitbit day is a day with
# a row in any of them.
FITBIT_DAILY = (("activity_summary", ("date",)),
                ("heart_rate_summary", ("date",)),
                ("sleep_daily_summary", ("sleep_date", "date")))
ED, INPATIENT, ED_AND_INPATIENT = 9203, 9201, 262
ED_ROOTS = (ED, ED_AND_INPATIENT, 8870)          # + CMS place-of-service ED
IP_ROOTS = (INPATIENT, ED_AND_INPATIENT, 8717)   # + CMS inpatient hospital


def _ids(ids) -> str:
    return ", ".join(str(i) for i in ids)


def wear_union_sql(cdr: str, columns_by_table: dict) -> str:
    """UNION ALL of (person_id, d) over the Fitbit daily tables present in the CDR
    (`columns_by_table`: table -> set of its columns), joined to the diagnosed persons
    (the `dx_persons` CTE)."""
    parts = []
    for t, cols in FITBIT_DAILY:
        have = columns_by_table.get(t) or set()
        dc = next((c for c in cols if c in have), None)
        if dc is None:
            print(f"[sql] {t}: not in this CDR or no date column; skipped", flush=True)
            continue
        parts.append(f"SELECT t.person_id, CAST(t.{dc} AS DATE) AS d "
                     f"FROM `{cdr}.{t}` t JOIN dx_persons c ON t.person_id = c.person_id")
    if not parts:
        raise SystemExit("[sql] no Fitbit daily-summary table found in this CDR")
    return "\n    UNION ALL\n    ".join(parts)


COLUMNS_SELECT = """
SELECT table_name, column_name FROM `{cdr}.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name IN UNNEST(@tables)"""


def cohort_ctes(cdr: str, wear_sql: str) -> str:
    """WITH clause: `cohort` (diagnosed persons with a Fitbit day; with @limit_persons,
    the lowest N of them), `dx` (person, disease, first_dx), `dx_all` (+ one ALL row per
    person), `wear_days` / `wp` (the cohort's Fitbit days / persons) and `ev` (episodes
    per person and disease row)."""
    return f"""
WITH rmap AS (
  SELECT m AS mondo_id, @cid[OFFSET(i)] AS standard_concept_id
  FROM UNNEST(@mondo) AS m WITH OFFSET i),
node_concepts AS (
  SELECT DISTINCT r.mondo_id, ca.descendant_concept_id AS cid
  FROM rmap r
  JOIN `{cdr}.concept_ancestor` ca ON ca.ancestor_concept_id = r.standard_concept_id),
dx_any AS (
  SELECT co.person_id, nc.mondo_id, MIN(CAST(co.condition_start_date AS DATE)) AS first_dx
  FROM `{cdr}.condition_occurrence` co
  JOIN node_concepts nc ON co.condition_concept_id = nc.cid
  GROUP BY 1, 2
  HAVING COUNT(DISTINCT CAST(co.condition_start_date AS DATE)) >= @min_dx_dates),
dx_persons AS (SELECT DISTINCT person_id FROM dx_any),
wear_all AS (
  SELECT DISTINCT person_id, d FROM (
    {wear_sql})
  WHERE d IS NOT NULL),
cohort AS (
  SELECT person_id FROM (
    SELECT person_id, ROW_NUMBER() OVER (ORDER BY person_id) AS rn
    FROM (SELECT DISTINCT person_id FROM wear_all))
  WHERE @limit_persons = 0 OR rn <= @limit_persons),
dx AS (SELECT d.* FROM dx_any d JOIN cohort c ON d.person_id = c.person_id),
dx_all AS (
  SELECT person_id, mondo_id, first_dx FROM dx
  UNION ALL
  SELECT person_id, '{ALL}' AS mondo_id, MIN(first_dx) AS first_dx FROM dx GROUP BY person_id),
wear_days AS (
  SELECT w.person_id, w.d FROM wear_all w JOIN cohort c ON w.person_id = c.person_id),
wp AS (SELECT person_id FROM cohort),
vt AS (
  SELECT descendant_concept_id AS cid,
         LOGICAL_OR(ancestor_concept_id IN ({_ids(ED_ROOTS)})) AS is_ed,
         LOGICAL_OR(ancestor_concept_id IN ({_ids(IP_ROOTS)})) AS is_ip
  FROM `{cdr}.concept_ancestor`
  WHERE ancestor_concept_id IN ({_ids(ED_ROOTS + IP_ROOTS)})
  GROUP BY descendant_concept_id),
vis AS (
  SELECT v.person_id, CAST(v.visit_start_date AS DATE) AS vd,
         CAST(v.visit_end_date AS DATE) AS ved, vt.is_ed, vt.is_ip
  FROM `{cdr}.visit_occurrence` v
  JOIN vt ON v.visit_concept_id = vt.cid
  JOIN wp ON v.person_id = wp.person_id),
ip_days AS (
  SELECT person_id, vd, LOGICAL_OR(IFNULL(ved > vd, FALSE)) AS row_night
  FROM vis WHERE is_ip GROUP BY person_id, vd),
ip_stay AS (
  SELECT person_id, vd,
         row_night
         OR IFNULL(DATE_DIFF(vd, LAG(vd) OVER w, DAY) = 1, FALSE)
         OR IFNULL(DATE_DIFF(LEAD(vd) OVER w, vd, DAY) = 1, FALSE) AS stay
  FROM ip_days
  WINDOW w AS (PARTITION BY person_id ORDER BY vd)),
acute AS (SELECT DISTINCT person_id, vd FROM vis),
acute_new AS (
  SELECT person_id, vd,
         IFNULL(DATE_DIFF(vd, LAG(vd) OVER (PARTITION BY person_id ORDER BY vd), DAY)
                > @washout, TRUE) AS new_ep
  FROM acute),
acute_ep AS (
  SELECT person_id, vd,
         COUNTIF(new_ep) OVER (PARTITION BY person_id ORDER BY vd) AS ep
  FROM acute_new),
ev_day AS (
  SELECT x.person_id, x.mondo_id, x.first_dx, v.vd,
         LOGICAL_OR(v.is_ed) AS is_ed, LOGICAL_OR(v.is_ip) AS is_ip,
         LOGICAL_OR(IFNULL(s.stay, FALSE)) AS ip_stay
  FROM dx_all x
  JOIN vis v ON v.person_id = x.person_id
  LEFT JOIN ip_stay s ON s.person_id = v.person_id AND s.vd = v.vd
  GROUP BY x.person_id, x.mondo_id, x.first_dx, v.vd),
ev AS (
  SELECT e.person_id, e.mondo_id, e.first_dx, MIN(e.vd) AS vd,
         LOGICAL_OR(e.is_ed) AS is_ed,
         LOGICAL_OR(e.is_ip) AND (NOT @ip_overnight OR LOGICAL_OR(e.ip_stay)) AS is_ip
  FROM ev_day e
  JOIN acute_ep a ON a.person_id = e.person_id AND a.vd = e.vd
  GROUP BY e.person_id, e.mondo_id, e.first_dx, a.ep)
"""


# Per (person, disease): the first diagnosis, for persons with a Fitbit day.
DX_SELECT = """
SELECT d.person_id, d.mondo_id, d.first_dx
FROM dx d JOIN wp ON d.person_id = wp.person_id"""

# Per (person, Fitbit day).
WEAR_SELECT = """
SELECT person_id, d FROM wear_days"""

# Per person and episode (pooled row): start date and kind. Episodes that are neither ED
# nor inpatient once the stay rule applies are dropped.
EPISODES_SELECT = f"""
SELECT person_id, vd AS episode_start, is_ed, is_ip AS is_inpatient
FROM ev
WHERE mondo_id = '{ALL}' AND (is_ed OR is_ip)"""

# Per person-day heart rate from the minute-level table, for persons in @pids
# ARRAY<INT64>. heart_rate_intraday is clustered on person_id: a filter with a constant
# list (not a JOIN) lets BigQuery read only those persons' blocks (~0.2 TB for the
# whole cohort, against 2.85 TB for the table; the dry run still reports the latter).
#   hr_p05         5th percentile of the day's minute readings (a resting-rate stand-in)
#   hr_day_median  median of readings 08:00-19:59
#   hr_minutes     minutes with a reading
DAILY_HR_SELECT = """
SELECT person_id, CAST(datetime AS DATE) AS date,
       APPROX_QUANTILES(heart_rate_value, 20)[OFFSET(1)] AS hr_p05,
       APPROX_QUANTILES(IF(EXTRACT(HOUR FROM datetime) BETWEEN 8 AND 19,
                           heart_rate_value, NULL), 2)[SAFE_OFFSET(1)] AS hr_day_median,
       COUNT(*) AS hr_minutes
FROM `{cdr}.heart_rate_intraday`
WHERE person_id IN UNNEST(@pids) AND heart_rate_value > 0
GROUP BY 1, 2"""

# The last real visit date in the CDR (the data's end), ignoring future-dated rows.
DATA_END_SELECT = """
SELECT MAX(CAST(visit_start_date AS DATE)) AS data_end
FROM `{cdr}.visit_occurrence`
WHERE CAST(visit_start_date AS DATE) <= CURRENT_DATE()"""


def cohort_params(rmap: pd.DataFrame, limit_persons: int = 0) -> dict:
    return {"mondo": ("STRING", rmap["mondo_id"].tolist()),
            "cid": ("INT64", [int(c) for c in rmap["standard_concept_id"]]),
            "min_dx_dates": ("INT64", 1),
            "washout": ("INT64", 7),
            "ip_overnight": ("BOOL", True),
            "limit_persons": ("INT64", int(limit_persons))}
