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
# # 03 · Score a submission (organizer)
#
# Runs a submission on the holdout prediction dates, checks its output, and scores it
# against the holdout labels:
#
# 1. install the submission's `requirements.txt` (`pip install --user`);
# 2. run its notebook in predict mode into `run_dir/submission/`, handing it only the
#    holdout's `inputs/` folder, and writing `run_dir/predictions.parquet`;
# 3. validate the predictions (`kit.validate`);
# 4. write `run_dir/score-report.md` (counts masked) and print it.
#
# `make score` runs this only from a clean clone.

# %% tags=["parameters"]
# holdout: a holdout version folder, RUNS_DIR/organizer/derived/<cdr>/<version>
holdout = ""
# submission_nb: blank for the repo's baseline submission notebook
submission_nb = ""
# requirements: blank for the baseline's requirements.txt
requirements = ""
# model_dir: blank for RUNS_DIR/teams/baseline/<train version>/model
model_dir = ""
# max_tb: hard cap per BigQuery query, in TB
max_tb = 1.0
run_dir = ""

# %%
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from challenges.wearables import score
from kit.aou import workspace_env
from kit.notebooks import REPO, run_notebook
from kit.runs import note, read_manifest
from kit.validate import validate_predictions

assert holdout and run_dir, "set holdout and run_dir"
workspace_env()                       # loads RUNS_DIR from .workspace_env if needed
holdout, run_dir = Path(holdout), Path(run_dir)
wear = REPO / "challenges" / "wearables"
submission_nb = Path(submission_nb or wear / "notebooks" / "02_baseline_submission.py")
requirements = Path(requirements or wear / "submission" / "requirements.txt")
manifest = read_manifest(holdout)
assert manifest["side"] == "holdout", f"{holdout} is not a holdout version"
model_dir = Path(model_dir or Path(os.environ["RUNS_DIR"]) / "teams" / "baseline"
                 / manifest["train_version"] / "model")

# %%
subprocess.run([sys.executable, "-m", "pip", "install", "--user", "-q", "-r",
                str(requirements)], check=True)
predictions = run_dir / "predictions.parquet"
run_notebook(submission_nb, run_dir / "submission", {
    "mode": "predict", "model_dir": str(model_dir), "inputs": str(holdout / "inputs"),
    "output": str(predictions), "max_tb": max_tb,
    "run_dir": str(run_dir / "submission")})

# %%
pred = validate_predictions(pd.read_parquet(predictions),
                            pd.read_parquet(holdout / "inputs" / "prediction_dates.parquet"))
report = score.score_report(pred, pd.read_parquet(holdout / "labels.parquet"),
                            pd.read_parquet(holdout / "diseases.parquet"))
run = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
header = (f"# Score report\n\n- holdout: `{manifest['version']}` (train "
          f"`{manifest['train_version']}`, cutoff {manifest['cutoff']}, CDR "
          f"`{manifest['cdr'].split('.')[-1]}`)\n- submission: `{submission_nb.name}`, model "
          f"`{Path(model_dir).parent.name}/{Path(model_dir).name}`\n- commit: `{run.get('commit', '?')}`\n\n")
(run_dir / "score-report.md").write_text(header + report)
note(run_dir, header + report)
