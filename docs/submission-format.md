# Submission format (proof of concept)

What a team hands in, as rehearsed by the baseline in
`challenges/wearables/notebooks/02_baseline_submission.py`. Phase 0 will settle the final
format; this is the first cut.

## A submission is

- **An entry notebook** (jupytext `.py` or `.ipynb`) with a `parameters` cell taking:
  - `mode`: `"predict"` at scoring time (the baseline also has `"train"`);
  - `inputs`: a folder with `prediction_dates.parquet` (person_id, prediction_date) and
    the organizer tables a submission may use (`daily_heart_rate.parquet`);
  - `output`: path to write the predictions;
  - `model_dir`: the folder holding its model files;
  - `cdr`: the CDR to query (default: the workspace's);
  - `max_tb`: the hard cap per BigQuery query, in TB;
  - `run_dir`: the folder it runs in.
- **`requirements.txt`**, installed with `pip install --user -r` before it runs.
- **`declaration.json`**: the data combination, VM type, GPU (or null), expected runtime
  in minutes, memory in GB. The baseline's:

  ```json
  {"combination": "wearables", "vm": "n1-standard-4", "gpu": null,
   "expected_runtime_min": 30, "memory_gb": 15}
  ```
- **Model files** in its own bucket folder (the baseline writes `model.json`: coefficients,
  intercept, features; no pickles).

A submission may read only data dated before each prediction date, and only its declared
data types.

## The baseline's inputs

- Steps: `activity_summary.steps`, summed per person-day (the submission queries these,
  filtered to its persons).
- Resting heart rate: `daily_heart_rate.hr_p05` from the organizers' tables (train
  version folder when training, `inputs/` when scoring). The CDR's Fitbit tables have no
  resting-heart-rate column, and `heart_rate_summary`'s min and max are Fitbit zone
  limits, not measured rates.

## Output

Parquet with exactly three columns: `person_id` (integer), `prediction_date` (date),
`probability` (float in [0, 1]).

`kit/validate.py` rejects the table, listing every problem at once, if it has:

- missing or extra columns;
- duplicate (person_id, prediction_date) keys;
- a prediction date it was asked for with no prediction, or a prediction for a date it
  was not asked for;
- null values;
- probabilities outside [0, 1].

Dates given as strings or timestamps are accepted and normalized.

## Scoring

`03_score.py` (`make score HOLDOUT=<version>`, clean clone only):

1. installs the submission's requirements;
2. runs it in predict mode with the holdout's `inputs/` folder (never the labels) into
   `run_dir/submission/`;
3. validates `run_dir/predictions.parquet`;
4. writes `run_dir/score-report.md` and prints it. The report holds:
   - pooled AUPRC with a 95% interval from 1,000 resamples of persons, and the Brier
     score;
   - a table of persons, person-days and positive person-days with AUPRC, for all and by
     recent wear (14–20 vs 21+ Fitbit days in the 30 before the date). When one wear
     bin's count is masked, the other bin's count in that column shows "—";
   - AUPRC per disease, for diseases with at least 20 persons only, and with no counts
     (disease rows nearly split the pooled row).

   AUPRC appears only where a row has at least 20 persons and 20 positives; counts are
   masked (1–19 → `<20`).
