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
# The personal-baseline heuristic, written the way a team would submit it. It reads only
# the train-side tables and the CDR.
#
# * `mode="train"`: fit the calibration on the train labels (`derived` = a train version
#   folder) and save `model.json` to `model_dir`.
# * `mode="predict"`: for each row of `prediction_dates` (person_id, prediction_date),
#   write `output` with exactly person_id, prediction_date, probability. This is what the
#   organizers run at scoring time.
#
# The interface is in `docs/submission-format.md`. Only masked counts are printed.

# %% tags=["parameters"]
mode = "predict"
derived = ""            # train version folder (train mode)
model_dir = ""
prediction_dates = ""   # Parquet: person_id, prediction_date (predict mode)
output = ""             # Parquet to write (predict mode)
cdr = ""                # default: WORKSPACE_CDR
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
    rhr = baseline.find_rhr(client, cdr, max_tb)
    note(run_dir, f"[baseline] resting heart rate: {'.'.join(rhr) if rhr else 'none (steps only)'}")
    daily = baseline.fetch_daily(client, cdr, labels["person_id"], rhr, max_tb)
    feats = baseline.features(daily, labels)
    model = baseline.fit(feats, labels)
    baseline.save_model(model, Path(model_dir), {"rhr": list(rhr) if rhr else None,
                                                 "derived": str(derived)})
    note(run_dir, f"[baseline] fit on {cell(len(labels))} person-days, "
          f"{cell(labels['person_id'].nunique())} persons, "
          f"{cell(int(labels['label'].sum()))} positive")
    note(run_dir, f"[baseline] coefficients {dict(zip(baseline.FEATURES, model.coef_[0].round(3)))}, "
          f"intercept {model.intercept_[0]:.3f}; model in {model_dir}")

# %%
if mode == "predict":
    assert prediction_dates and output, "set prediction_dates and output"
    dates = pd.read_parquet(prediction_dates)
    model, meta = baseline.load_model(Path(model_dir))
    rhr = tuple(meta["rhr"]) if meta.get("rhr") else None
    daily = baseline.fetch_daily(client, cdr, dates["person_id"], rhr, max_tb)
    pred = baseline.predict(model, baseline.features(daily, dates))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(output, index=False)
    note(run_dir, f"[baseline] wrote {cell(len(pred))} predictions to {output}")
