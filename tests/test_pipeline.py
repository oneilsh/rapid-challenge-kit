"""End to end on fake BigQuery: derive train + holdout -> baseline fit and predict ->
validate -> score report. Checks that the stages' tables fit together (types read back
from Parquet included); the notebooks run the same calls on the Workbench."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from challenges.wearables import baseline, cohort, derive, score
from kit.validate import validate_predictions
from tests import fakes
from tests.test_derive_build import CUT, FakeBQ


def _daily(person_ids):
    rows = []
    for pid in person_ids:
        for i in range(500):
            d = date(2023, 1, 1) + timedelta(i)
            rows.append((pid, d, 1000.0 + 100 * (-1) ** i, 60.0 + (-1) ** i))
    return pd.DataFrame(rows, columns=["person_id", "d", "steps", "rhr"])


def test_derive_baseline_validate_score(tmp_path, monkeypatch):
    bq = FakeBQ()
    files = fakes.mondo_files(tmp_path)
    monkeypatch.setattr(derive, "guarded_query", bq)
    monkeypatch.setattr(cohort, "guarded_query", bq)
    monkeypatch.setattr(cohort, "download_cached", lambda v, f, c: files[f])
    kw = dict(cutoff=CUT, runs_dir=tmp_path / "runs", cache_dir=tmp_path, scope=fakes.AI_SCOPE)
    train = derive.build_side(object(), "p.ds", side="train", version="t1", **kw)
    hold = derive.build_side(object(), "p.ds", side="holdout", version="h1",
                             train_version="t1", **kw)

    labels = pd.read_parquet(train / "labels.parquet")
    steps = _daily([1, 2]).drop(columns="rhr")
    daily = baseline.daily_inputs(steps, pd.read_parquet(train / "daily_heart_rate.parquet"))
    assert daily["rhr"].notna().any()
    model = baseline.fit(baseline.features(daily, labels), labels)
    baseline.save_model(model, tmp_path / "model", {"rhr": None})

    dates = pd.read_parquet(hold / "inputs" / "prediction_dates.parquet")
    m, _ = baseline.load_model(tmp_path / "model")
    hr = pd.read_parquet(hold / "inputs" / "daily_heart_rate.parquet")
    pred = baseline.predict(m, baseline.features(baseline.daily_inputs(steps, hr), dates))
    pred.to_parquet(tmp_path / "pred.parquet", index=False)

    ok = validate_predictions(pd.read_parquet(tmp_path / "pred.parquet"), dates)
    assert len(ok) == len(dates) and np.isfinite(ok["probability"]).all()
    rep = score.score_report(ok, pd.read_parquet(hold / "labels.parquet"),
                             pd.read_parquet(hold / "diseases.parquet"), n_boot=10)
    assert "| all | <20 |" in rep and "disease A" not in rep   # 2 persons: not named
