# Derived tables (wearables challenge)

Built by `challenges/wearables/notebooks/01_derive.py` (`make derive`, `make
derive-holdout`), logic in `challenges/wearables/derive.py` and `sql.py`.

## Folders and versions

| side | folder | who reads it |
|---|---|---|
| train | `RUNS_DIR/challenge/derived/<cdr dataset>/<version>/` | teams |
| holdout | `RUNS_DIR/organizer/derived/<cdr dataset>/<version>/` | organizers only |
| holdout inputs | `.../<version>/inputs/` | the submission, at scoring time |

Each version folder holds one `<table>.parquet` per table (a holdout keeps the tables a
submission may see in `inputs/`) and a `manifest.json`: side, version, the train version
a holdout extends, cutoff, CDR, data end, commit, Mondo release, disease scope, person
limit (smoke runs), rule constants, table list, creation time. A version is never overwritten: a
build refuses an existing name before querying, and a failed build removes its own
folder. A holdout build needs a train version with the same cutoff.

The derive runs in two steps, as the real challenge will: the train side first (what V9
would show teams), the holdout later (what V10 would add).

## Definitions

- **Cohort.** A diagnosis under the Mondo autoimmune subtree (`MONDO:0007179`) tagged rare
  by Orphanet, GARD, NORD or Mondo, mapped by the node's own standard SNOMED concept and
  its OMOP descendants (the audits' `--exact`), and at least one Fitbit day. Mondo release
  `2026-06-02`.
- **Fitbit day.** A day with a row in any Fitbit daily summary (`activity_summary`,
  `heart_rate_summary`, `sleep_daily_summary`).
- **First diagnosis.** Per disease, the earliest condition date; pooled, the earliest
  across the person's diseases.
- **Episode.** ED or inpatient visit starts no more than 7 days apart. An inpatient visit
  counts only as part of a stay: a visit ending after the day it starts, or inpatient
  visits on consecutive days. Episodes that are then neither ED nor inpatient are dropped.
  The episode's date is its first day.
- **Prediction date.** A day strictly after the first diagnosis with at least 14 Fitbit
  days in the 30 days before it (d−30 … d−1). Dates inside an ongoing episode are kept.
- **Label.** 1 if an episode starts on days d … d+29.
- **Daily heart rate.** From the minute-level `heart_rate_intraday` (called
  `heart_rate_minute_level` before V9; readings above 0), per person and day:
  `hr_p05`, the 5th percentile of the day's readings (a stand-in for resting heart rate,
  which the CDR's Fitbit tables don't have); `hr_day_median`, the median of readings
  from 08:00 to 19:59; `hr_minutes`, minutes with a reading. Both percentiles are
  BigQuery's approximate quantiles (`APPROX_QUANTILES`).
  The table is 2.85 TB but clustered on person_id; filtering on the cohort's ids reads
  0.23 TB (V9), so organizers build this once per version and teams need not scan it.
- **Cutoff.** 2023-10-01, the V8 data cutoff.
  - Train: rows dated before the cutoff only; persons diagnosed and wearing before it;
    prediction dates up to cutoff − 30 days, so no label looks past it.
  - Holdout: every person and row; prediction dates from the cutoff to data end − 29
    days, where data end is the last visit date in the CDR (not in the future).

## Tables

| table | side | one row per | columns |
|---|---|---|---|
| `cohort` | train | person | person_id, first_dx_date, first_fitbit_date |
| `diseases` | train | person × disease | person_id, mondo_id, disease_name, first_dx_date |
| `episodes` | train | episode | person_id, episode_start, is_ed, is_inpatient |
| `prediction_dates` | train | person-day | person_id, prediction_date, wear_days_30 |
| `labels` | train | person-day | person_id, prediction_date, label |
| `daily_heart_rate` | train | person-day | person_id, date, hr_p05, hr_day_median, hr_minutes (days before the cutoff) |
| `cohort` | holdout | person | person_id, first_dx_date, first_fitbit_date, known |
| `diseases` | holdout | person × disease | as train |
| `labels` | holdout | person-day | person_id, prediction_date, label, wear_days_30 |
| `inputs/prediction_dates` | holdout | person-day | person_id, prediction_date |
| `inputs/daily_heart_rate` | holdout | person-day | as train, all days |

`known` = diagnosed and wearing before the cutoff (would have been in the earlier
release). Dates are Parquet `date32`; person_id is int64.

## Known limitations

- Episodes are built from all of a person's visits, then the train side keeps those
  starting before the cutoff. A visit after the cutoff can therefore join a pre-cutoff
  episode and change whether it counts (or counts as inpatient), which V9-only data
  could not. This touches a few train labels near the cutoff.
- The holdout has no EHR-site column yet; the proposal's per-site results need one.

## Smoke runs

`make smoke` builds both sides for the lowest 50 person ids among diagnosed persons with
Fitbit data, under `RUNS_DIR/smoke/`, with versions named `smoke-<time>` and
`smoke-<time>-holdout`.
