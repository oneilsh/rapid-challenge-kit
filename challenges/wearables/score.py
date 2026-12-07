"""Scoring for the wearables challenge (proposal, Evaluation Framework), the
proof-of-concept subset: pooled AUPRC with a 95% interval from resampling persons, the
Brier score, and AUPRC per named disease and by recent wear (14–20 vs 21+ days in the 30
before the prediction date).

The report masks every count (1–19 -> "<20"). A row shows AUPRC only with >= MIN_PERSONS
persons and >= MIN_POS positives. The two wear bins split the pooled person-days, so when
one bin's count is masked the other bin's count in that column is shown as "—" (it would
back out the masked one). Disease rows show AUPRC only, no counts, for the same reason, and only diseases with
>= MIN_PERSONS persons are named at all (naming one says someone has it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from kit.egress import cell

KEYS = ["person_id", "prediction_date"]
MIN_PERSONS = 20
MIN_POS = 20
N_BOOT = 1000
WEAR_BINS = (("wear 14–20", 14, 20), ("wear 21+", 21, 10_000))


def auprc(y, p) -> float:
    return float(average_precision_score(np.asarray(y), np.asarray(p)))


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def bootstrap_ci(df: pd.DataFrame, n: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """2.5th and 97.5th percentiles of AUPRC over `n` resamples of persons (with
    replacement; each drawn person brings all their rows). Resamples without a positive
    are skipped; (nan, nan) if none is left."""
    y = df["label"].to_numpy(int)
    p = df["probability"].to_numpy(float)
    groups = list(df.groupby("person_id").indices.values())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        rows = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if y[rows].sum() == 0:
            continue
        vals.append(average_precision_score(y[rows], p[rows]))
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def _counts(df: pd.DataFrame) -> dict:
    return {"persons": df["person_id"].nunique(), "days": len(df),
            "pos": int(df["label"].sum())}


def _auprc_cell(df: pd.DataFrame, c: dict) -> str:
    if c["persons"] < MIN_PERSONS or c["pos"] < MIN_POS:
        return "—"
    return f"{auprc(df['label'], df['probability']):.3f}"


def _row(name: str, c: dict, auprc_txt: str, hide=()) -> str:
    cells = ["—" if k in hide else cell(c[k]) for k in ("persons", "days", "pos")]
    return f"| {name} | {' | '.join(cells)} | {auprc_txt} |"


def score_report(pred: pd.DataFrame, labels: pd.DataFrame, diseases: pd.DataFrame,
                 n_boot: int = N_BOOT, seed: int = 0) -> str:
    """Markdown score report for validated `pred` against the holdout `labels`
    (person_id, prediction_date, label, wear_days_30) and `diseases` (person_id,
    disease_name)."""
    df = labels.merge(pred, on=KEYS, how="inner")
    c = _counts(df)
    lines = ["## Score", ""]
    if c["persons"] >= MIN_PERSONS and c["pos"] >= MIN_POS:
        lo, hi = bootstrap_ci(df, n_boot, seed)
        lines.append(f"Pooled AUPRC **{auprc(df['label'], df['probability']):.3f}** "
                     f"(95% CI {lo:.3f}–{hi:.3f}, {n_boot:,} person resamples); "
                     f"Brier {brier(df['label'], df['probability']):.4f}.")
    else:
        lines.append(f"Too few persons or positives for metrics (need {MIN_PERSONS} "
                     f"of each).")
    lines += ["", "| group | persons | person-days | positive | AUPRC |",
              "|---|---|---|---|---|", _row("all", c, _auprc_cell(df, c))]
    bins = []
    for name, lo_, hi_ in WEAR_BINS:
        sub = df[(df["wear_days_30"] >= lo_) & (df["wear_days_30"] <= hi_)]
        bins.append((name, sub, _counts(sub)))
    small = lambda v: 0 < v < 20
    for name, sub, bc in bins:
        hide = {k for k in ("days", "pos")
                if not small(bc[k]) and any(small(o[k]) for _, _, o in bins)}
        lines.append(_row(name, bc, _auprc_cell(sub, bc), hide))
    lines += ["", "| disease | AUPRC |", "|---|---|"]
    for name, pids in (diseases.groupby("disease_name")["person_id"]
                       .apply(set).sort_index().items()):
        sub = df[df["person_id"].isin(pids)]
        c = _counts(sub)
        if c["persons"] >= MIN_PERSONS:          # naming a disease says someone has it
            lines.append(f"| {name} | {_auprc_cell(sub, c)} |")
    lines += ["", f"Counts 1–19 show as <20. AUPRC needs ≥ {MIN_PERSONS} persons and "
              f"≥ {MIN_POS} positives. Only diseases with ≥ {MIN_PERSONS} persons here are "
              "listed, and without counts: they nearly split the pooled row, so their "
              "counts could back out a masked one."]
    return "\n".join(lines) + "\n"
