# Submission format (proof of concept)

What a team hands in, as rehearsed by the baseline in
`challenges/wearables/notebooks/02_baseline_submission.py`. Phase 0 will settle the final
format; this is the first cut.

## A submission is

- **An entry notebook** (jupytext `.py` or `.ipynb`) with a `parameters` cell taking:
  - `mode`: `"predict"` at scoring time (the baseline also has `"train"`);
  - `prediction_dates`: path to a Parquet table of person_id, prediction_date;
  - `output`: path to write the predictions;
  - `model_dir`: the folder holding its model files;
  - `cdr`: the CDR to query (default: the workspace's);
  - `max_tb`: per-query BigQuery budget;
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

- Steps: `activity_summary.steps`, summed per person-day.
- Resting heart rate: the first of `activity_summary.resting_heart_rate` and
  `heart_rate_summary.resting_heart_rate` that exists in the CDR (values above 0),
  averaged per person-day. If neither exists the baseline runs on steps alone, and
  `make baseline` prints `[baseline] resting heart rate: none (steps only)`. Note that
  `heart_rate_summary`'s min and max columns are Fitbit zone limits, not measured heart
  rates, so they can't stand in. The proposal's fallback, a median daytime heart rate
  from `heart_rate_minute_level`, is large to scan and waits until the first run shows
  whether it's needed.
- The column chosen at training is saved in `model.json` and reused at scoring.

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
2. runs it in predict mode on the holdout `prediction_dates` into `run_dir/submission/`;
3. validates `run_dir/predictions.parquet`;
4. writes `run_dir/score-report.md`, which contains:
   - pooled AUPRC with a 95% interval from 1,000 resamples of persons;
   - the Brier score;
   - AUPRC per named disease and by recent wear (14–20 vs 21+ days in the last 30), where
     a row has at least 20 persons and 20 positives.

   Counts are masked.
