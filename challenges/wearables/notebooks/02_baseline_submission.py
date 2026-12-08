# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Baseline submission (a fake team)
#
# The personal-baseline heuristic, written the way a team would submit it. It reads the
# tables organizers give it and the CDR (daily steps).
#
# * `mode="train"`: fit the calibration on a train version folder (`derived`: its
#   labels and daily_heart_rate) and save `model.json` to `model_dir`.
# * `mode="predict"`: for each row of `inputs/prediction_dates.parquet`, write `output`
#   with exactly person_id, prediction_date, probability, using `inputs/daily_heart_rate`.
#   This is what the organizers run at scoring time.
#
# The interface is in `docs/submission-format.md`. Only masked counts are printed.

# %% tags=["parameters"]
# mode: "train" or "predict"
mode = "predict"
# derived: a train version folder (train mode)
derived = ""
# inputs: folder with prediction_dates.parquet and daily_heart_rate.parquet (predict mode)
inputs = ""
model_dir = ""
# output: the predictions Parquet to write (predict mode)
output = ""
# cdr: blank for WORKSPACE_CDR
cdr = ""
# max_tb: hard cap per BigQuery query, in TB
max_tb = 1.0
run_dir = ""

# %%
from pathlib import Path

import pandas as pd

from challenges.wearables import baseline
from kit.aou import bq_client, workspace_env
from kit.egress import cell
from kit.runs import note

env_cdr, billing = workspace_env()
cdr = cdr or env_cdr
client = bq_client(billing)
assert mode in ("train", "predict"), mode
assert model_dir, "set model_dir"

# %%
if mode == "train":
    assert derived, "set derived (a train version folder)"
    labels = pd.read_parquet(Path(derived) / "labels.parquet")
    hr = pd.read_parquet(Path(derived) / "daily_heart_rate.parquet")
    steps = baseline.fetch_steps(client, cdr, labels["person_id"], max_tb)
    feats = baseline.features(baseline.daily_inputs(steps, hr), labels)
    model = baseline.fit(feats, labels)
    baseline.save_model(model, Path(model_dir), {"rhr": "daily_heart_rate.hr_p05",
                                                 "derived": str(derived)})
    note(run_dir, f"[baseline] fit on {cell(len(labels))} person-days, "
                  f"{cell(int(labels['label'].sum()))} positive")
    coefs = ", ".join(f"{f} {c:+.3f}" for f, c in zip(baseline.FEATURES, model.coef_[0]))
    note(run_dir, f"[baseline] coefficients: {coefs}; intercept {model.intercept_[0]:+.3f}")
    note(run_dir, f"[baseline] model in {model_dir}")

# %%
if mode == "predict":
    assert inputs and output, "set inputs and output"
    dates = pd.read_parquet(Path(inputs) / "prediction_dates.parquet")
    hr = pd.read_parquet(Path(inputs) / "daily_heart_rate.parquet")
    model, meta = baseline.load_model(Path(model_dir))
    steps = baseline.fetch_steps(client, cdr, dates["person_id"], max_tb)
    pred = baseline.predict(model, baseline.features(baseline.daily_inputs(steps, hr), dates))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(output, index=False)
    note(run_dir, f"[baseline] wrote {cell(len(pred))} predictions to {output}")
