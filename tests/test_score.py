"""challenges.wearables.score: metrics, the person bootstrap, the masked report."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from challenges.wearables import score


def _holdout(n_persons=60, days=40, seed=0, small_disease=3):
    """Persons with `days` prediction dates each; ~10% positives; probabilities that carry
    signal. Persons 0..small_disease-1 also have 'Small disease'; everyone has 'Big'."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_persons):
        for k in range(days):
            y = int(rng.random() < 0.1)
            rows.append((pid, date(2024, 1, 1) + timedelta(k), y,
                         float(np.clip(0.1 + 0.4 * y + rng.normal(0, 0.15), 0, 1)),
                         14 + (k % 17)))
    df = pd.DataFrame(rows, columns=["person_id", "prediction_date", "label", "probability",
                                     "wear_days_30"])
    labels = df[["person_id", "prediction_date", "label", "wear_days_30"]]
    pred = df[["person_id", "prediction_date", "probability"]]
    dis = pd.DataFrame([(p, "MONDO:BIG", "Big disease") for p in range(n_persons)]
                       + [(p, "MONDO:S", "Small disease") for p in range(small_disease)],
                       columns=["person_id", "mondo_id", "disease_name"])
    return pred, labels, dis


def test_auprc_and_brier_on_a_known_case():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert score.auprc(y, p) == pytest.approx(0.8333, abs=1e-3)
    assert score.brier(y, p) == pytest.approx(np.mean((p - y) ** 2))


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    pred, labels, _ = _holdout()
    df = labels.merge(pred, on=["person_id", "prediction_date"])
    lo, hi = score.bootstrap_ci(df, n=200, seed=1)
    assert (lo, hi) == score.bootstrap_ci(df, n=200, seed=1)
    assert lo < score.auprc(df.label, df.probability) < hi


def test_bootstrap_resamples_persons_not_rows():
    """With one person, every person-resample is that person's rows, so the interval
    collapses to the point estimate (resampling rows would not)."""
    pred, labels, _ = _holdout(n_persons=1, days=200)
    df = labels.merge(pred, on=["person_id", "prediction_date"])
    est = score.auprc(df.label, df.probability)
    assert score.bootstrap_ci(df, n=50, seed=0) == pytest.approx((est, est))


def test_report_has_pooled_metrics_and_masks_small_disease_rows():
    pred, labels, dis = _holdout()
    rep = score.score_report(pred, labels, dis)
    assert "AUPRC" in rep and "Brier" in rep and "95% CI" in rep
    assert "Small disease" not in rep        # 3 persons: not even named
    big_row = next(l for l in rep.splitlines() if "Big disease" in l)
    assert "—" not in big_row and big_row.count("|") == 3


def test_disease_rows_carry_no_counts():
    """Disease rows nearly partition the pooled row, so their counts could back out a
    masked one: they show AUPRC only."""
    pred, labels, dis = _holdout()
    rep = score.score_report(pred, labels, dis)
    rows = [l for l in rep.splitlines() if "disease |" in l]
    assert rows and all(l.count("|") == 3 for l in rows)


def test_report_suppresses_both_wear_bins_when_one_is_small():
    pred, labels, dis = _holdout()
    labels = labels.copy()
    labels["wear_days_30"] = 25
    labels.loc[labels.index[:5], "wear_days_30"] = 15        # 5 person-days in 14–20
    rep = score.score_report(pred, labels, dis)
    b1 = next(l for l in rep.splitlines() if l.startswith("| wear 14–20"))
    b2 = next(l for l in rep.splitlines() if l.startswith("| wear 21+"))
    assert "<20" in b1
    pooled_days = len(labels)
    assert f"{pooled_days - 5:,}" not in b2                   # would back out the small bin


def test_diseases_with_fewer_than_20_persons_are_not_named():
    """Naming a disease present in the scored set says at least one person has it."""
    pred, labels, dis = _holdout(small_disease=19)
    assert "Small disease" not in score.score_report(pred, labels, dis)
    pred, labels, dis = _holdout(small_disease=20)
    assert "| Small disease | " in score.score_report(pred, labels, dis)
