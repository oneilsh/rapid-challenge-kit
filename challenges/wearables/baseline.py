"""The personal-baseline heuristic (the proposal's wearables-only baseline), packaged as a
team submission would be.

For each prediction date d, two features compare the past week (d-7 .. d-1) with the
person's own previous two months (d-67 .. d-8): the change in resting heart rate and in
daily steps, each as (week mean - baseline mean) / baseline sd. A feature is 0.0 when the
week has fewer than 3 days of data, the baseline fewer than 14, or the baseline sd is 0,
so it is never NaN. A logistic regression on the two features, fit on the train labels,
turns them into probabilities. Only days before d are ever read.

Resting heart rate: the first of RHR_CANDIDATES present in the CDR, else none (steps
only); `find_rhr` says which.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from kit.aou import guarded_query

FEATURES = ["rhr_delta", "steps_delta"]
KEYS = ["person_id", "prediction_date"]
RHR_CANDIDATES = (("activity_summary", "resting_heart_rate"),
                  ("heart_rate_summary", "resting_heart_rate"))
WEEK = (7, 1)        # days before d: d-7 .. d-1
BASE = (67, 8)       # d-67 .. d-8
MIN_WEEK, MIN_BASE = 3, 14


def find_rhr(client, cdr: str, max_tb: float = 1.0):
    """(table, column) of the first resting-heart-rate candidate in the CDR, or None."""
    found = guarded_query(client, f"""
SELECT table_name, column_name FROM `{cdr}.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name IN UNNEST(@tables) AND column_name IN UNNEST(@cols)""",
                          {"tables": ("STRING", [t for t, _ in RHR_CANDIDATES]),
                           "cols": ("STRING", sorted({c for _, c in RHR_CANDIDATES}))},
                          max_tb=max_tb)
    have = set(zip(found["table_name"], found["column_name"]))
    rhr = next((c for c in RHR_CANDIDATES if c in have), None)
    print(f"[baseline] resting heart rate: {'.'.join(rhr) if rhr else 'none (steps only)'}",
          flush=True)
    return rhr


def daily_sql(cdr: str, rhr) -> str:
    """(person_id, d, steps, rhr) per day for the persons in @pids ARRAY<INT64>."""
    st = f"""
WITH p AS (SELECT pid AS person_id FROM UNNEST(@pids) AS pid),
st AS (
  SELECT a.person_id, CAST(a.date AS DATE) AS d, SUM(a.steps) AS steps
  FROM `{cdr}.activity_summary` a JOIN p ON a.person_id = p.person_id
  GROUP BY 1, 2)"""
    if rhr is None:
        return st + "\nSELECT person_id, d, steps, CAST(NULL AS FLOAT64) AS rhr FROM st"
    table, col = rhr
    return st + f""",
hr AS (
  SELECT t.person_id, CAST(t.date AS DATE) AS d, AVG(t.{col}) AS rhr
  FROM `{cdr}.{table}` t JOIN p ON t.person_id = p.person_id
  WHERE t.{col} > 0
  GROUP BY 1, 2)
SELECT COALESCE(st.person_id, hr.person_id) AS person_id, COALESCE(st.d, hr.d) AS d,
       st.steps, hr.rhr
FROM st FULL OUTER JOIN hr ON st.person_id = hr.person_id AND st.d = hr.d"""


def fetch_daily(client, cdr: str, person_ids, rhr, max_tb: float = 1.0) -> pd.DataFrame:
    return guarded_query(client, daily_sql(cdr, rhr),
                         {"pids": ("INT64", sorted(int(p) for p in set(person_ids)))},
                         max_tb=max_tb)


def _deltas(x: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Week-vs-baseline delta of series `x` (one value per calendar day, NaN = missing)
    at calendar indices `i`."""
    v = np.nan_to_num(x)
    c = (~np.isnan(x)).astype(float)
    cs = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    S, S2, C = cs(v), cs(v * v), cs(c)
    win = lambda arr, lo, hi: arr[i - hi + 1] - arr[i - lo]   # days d-lo .. d-hi
    sw, cw = win(S, *WEEK), win(C, *WEEK)
    sb, sb2, cb = win(S, *BASE), win(S2, *BASE), win(C, *BASE)
    with np.errstate(divide="ignore", invalid="ignore"):
        mw, mb = sw / cw, sb / cb
        sd = np.sqrt(np.clip(sb2 / cb - mb * mb, 0, None))
        ok = (cw >= MIN_WEEK) & (cb >= MIN_BASE) & (sd > 1e-9)
        return np.where(ok, (mw - mb) / np.where(ok, sd, 1.0), 0.0)


def features(daily: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """(person_id, prediction_date, rhr_delta, steps_delta), one row per row of `dates`,
    in the same order."""
    out = dates[KEYS].reset_index(drop=True).copy()
    out["prediction_date"] = pd.to_datetime(out["prediction_date"]).dt.date
    for f in FEATURES:
        out[f] = 0.0
    daily = daily.assign(d=pd.to_datetime(daily["d"]))
    by_person = dict(tuple(daily.groupby("person_id")))
    pd_ts = pd.to_datetime(out["prediction_date"])
    for pid, ix in out.groupby("person_id").indices.items():
        g = by_person.get(pid)
        if g is None or g.empty:
            continue
        start = min(g["d"].min(), pd_ts.iloc[ix].min()) - pd.Timedelta(days=BASE[0])
        end = max(g["d"].max(), pd_ts.iloc[ix].max())
        cal = pd.date_range(start, end, freq="D")
        i = ((pd_ts.iloc[ix] - start).dt.days).to_numpy()
        num = pd.DataFrame({c: g[c].to_numpy(dtype="float64", na_value=np.nan)
                            for c in ("steps", "rhr")}, index=g["d"].to_numpy())
        day = num.groupby(level=0).mean().reindex(cal)
        out.loc[ix, "steps_delta"] = _deltas(day["steps"].to_numpy(float), i)
        out.loc[ix, "rhr_delta"] = _deltas(day["rhr"].to_numpy(float), i)
    return out[KEYS + FEATURES]


def _model(coef, intercept) -> LogisticRegression:
    m = LogisticRegression()
    m.classes_ = np.array([0, 1])
    m.coef_ = np.asarray(coef, dtype=float).reshape(1, -1)
    m.intercept_ = np.asarray(intercept, dtype=float).reshape(1)
    m.n_features_in_ = m.coef_.shape[1]
    return m


def fit(feats: pd.DataFrame, labels: pd.DataFrame) -> LogisticRegression:
    """Logistic regression of the label on FEATURES. With only one class in the labels,
    a constant model at the (clipped) base rate."""
    df = feats.merge(labels[KEYS + ["label"]], on=KEYS, how="inner")
    y = df["label"].to_numpy(int)
    if len(np.unique(y)) < 2:
        p = float(np.clip(y.mean() if len(y) else 0.0, 1e-4, 1 - 1e-4))
        return _model(np.zeros(len(FEATURES)), np.log(p / (1 - p)))
    return LogisticRegression().fit(df[FEATURES].to_numpy(float), y)


def predict(model: LogisticRegression, feats: pd.DataFrame) -> pd.DataFrame:
    p = model.predict_proba(feats[FEATURES].to_numpy(float))[:, 1]
    return feats[KEYS].assign(probability=p).reset_index(drop=True)


def save_model(model: LogisticRegression, d: Path, meta: dict) -> None:
    """model.json: coefficients, intercept, feature names and `meta` (no pickle)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.json").write_text(json.dumps({
        "features": FEATURES, "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]), "meta": meta}, indent=2))


def load_model(d: Path):
    m = json.loads((Path(d) / "model.json").read_text())
    if m["features"] != FEATURES:
        raise SystemExit(f"model features {m['features']} differ from {FEATURES}")
    return _model(m["coef"], m["intercept"]), m["meta"]
