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
# # 01 · Derive the challenge tables (organizer)
#
# Builds one side of the wearables challenge's derived tables as a new, never-overwritten
# version folder of Parquet files in the workspace bucket:
#
# * `side="train"`: what teams get (rows before the cutoff), in
#   `RUNS_DIR/challenge/derived/<cdr>/<version>/`;
# * `side="holdout"`: the holdout (organizers only), in
#   `RUNS_DIR/organizer/derived/<cdr>/<version>/`, extending `train_version`; what a
#   submission may see at scoring time is in its `inputs/` subfolder.
#
# Definitions are in `docs/derived-tables.md`. Only masked counts are printed.

# %% tags=["parameters"]
side = "train"
version = ""
train_version = ""
cutoff = "2023-10-01"
# limit_persons: 0 for everyone, or only the lowest N person ids (smoke runs)
limit_persons = 0
# max_tb: hard cap per BigQuery query, in TB
max_tb = 1.0
# runs_dir: blank for RUNS_DIR from .workspace_env
runs_dir = ""
run_dir = ""

# %%
import os
from datetime import date
from pathlib import Path

import pandas as pd

from challenges.wearables import derive
from kit.aou import bq_client, workspace_env
from kit.runs import note

cdr, billing = workspace_env()
runs_dir = Path(runs_dir or os.environ["RUNS_DIR"])
assert version, "set the version parameter (e.g. poc-20261208)"
out = derive.build_side(
    bq_client(billing), cdr, side=side, cutoff=date.fromisoformat(cutoff),
    runs_dir=runs_dir, version=version, train_version=train_version or None,
    limit_persons=limit_persons or None, max_tb=max_tb,
    cache_dir=runs_dir / "cache" / "mondo")
note(run_dir, f"[derive] {side} tables in {out}")

# %%
tables = {str(p.relative_to(out).with_suffix("")): pd.read_parquet(p)
          for p in sorted(out.rglob("*.parquet"))}
for line in derive.summary_lines(tables):
    note(run_dir, line)
