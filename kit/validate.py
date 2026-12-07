"""Check a submission's predictions table against the prediction dates it was given.

A table passes when it has exactly the columns person_id, prediction_date, probability;
one row per expected (person_id, prediction_date) and no others; no nulls; and every
probability in [0, 1]. Every problem is listed in one ValueError, with counts masked.
"""
from __future__ import annotations

import pandas as pd

from kit.egress import cell

PRED_COLUMNS = ("person_id", "prediction_date", "probability")
KEYS = ["person_id", "prediction_date"]


def _norm_keys(df: pd.DataFrame, problems: list) -> pd.DataFrame:
    df = df.copy()
    try:
        df["person_id"] = df["person_id"].astype("int64")
    except (TypeError, ValueError):
        problems.append("person_id is not an integer column")
    try:
        df["prediction_date"] = pd.to_datetime(df["prediction_date"]).dt.date
    except (TypeError, ValueError):
        problems.append("prediction_date is not a date column")
    return df


def validate_predictions(pred: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """The normalized table (person_id int64, prediction_date date, sorted by key), or
    ValueError listing every problem."""
    problems = []
    cols = list(pred.columns)
    missing = [c for c in PRED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in PRED_COLUMNS]
    if missing:
        problems.append(f"missing columns: {', '.join(missing)}")
    if extra:
        problems.append(f"extra columns: {', '.join(map(str, extra))}")
    if any(k not in cols for k in KEYS):
        raise ValueError("predictions rejected:\n- " + "\n- ".join(problems))
    p = _norm_keys(pred, problems)
    e = _norm_keys(expected[KEYS], problems)
    nulls = int(p[[c for c in PRED_COLUMNS if c in cols]].isna().any(axis=1).sum())
    if nulls:
        problems.append(f"null values: {cell(nulls)} rows")
    dups = int(p.duplicated(KEYS).sum())
    if dups:
        problems.append(f"duplicate keys: {cell(dups)} rows")
    got = set(map(tuple, p[KEYS].itertuples(index=False)))
    want = set(map(tuple, e[KEYS].itertuples(index=False)))
    if want - got:
        problems.append(f"missing rows: {cell(len(want - got))} expected prediction dates "
                        "have no prediction")
    if got - want:
        problems.append(f"extra rows: {cell(len(got - want))} predictions for dates not "
                        "asked for")
    if "probability" in cols:
        prob = pd.to_numeric(p["probability"], errors="coerce")
        bad = int(((prob < 0) | (prob > 1)).sum())
        if bad:
            problems.append(f"probabilities outside [0, 1]: {cell(bad)} rows")
    if problems:
        raise ValueError("predictions rejected:\n- " + "\n- ".join(problems))
    return (p[list(PRED_COLUMNS)].astype({"probability": float})
            .sort_values(KEYS).reset_index(drop=True))
