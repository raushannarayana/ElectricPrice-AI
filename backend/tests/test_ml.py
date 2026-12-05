import numpy as np
import pandas as pd
import pytest

from app.ml.metrics import interval_coverage, psi, regression_metrics, smape
from app.services import features as F
from app.services.demo import generate_demo
from app.services.sources import _parse_entsoe
from app.services.training import baseline_predictions, train_regression


@pytest.fixture(scope="module")
def demo():
    return generate_demo(days=90, seed=1)


@pytest.mark.parametrize("h", F.HORIZONS)
def test_no_future_leakage_in_features(demo, h):
    """Corrupting everything after the forecast origin must not change history-derived features of any target in (T, T+h]."""
    cov = [c for c in F.candidate_covariates("price", demo) if c != "load"]
    T = demo.index[-300]
    bad = demo.copy()
    bad.loc[bad.index > T, ["price", "load"]] += 1e6
    ch = F.seq_channels("price", demo)
    a = F.build_features(demo, "price", h, cov, "DE", True, ch)
    b = F.build_features(bad, "price", h, cov, "DE", True, ch)
    tgt = demo.index[(demo.index > T) & (demo.index <= T + pd.Timedelta(hours=h))]
    cols = [c for c in a.columns if "lag" in c or "roll_" in c or c.startswith("seq_")]
    assert np.allclose(a.loc[tgt, cols].fillna(-9), b.loc[tgt, cols].fillna(-9))


def test_min_lag_respects_horizon():
    for h in F.HORIZONS:
        assert min(F.lag_hours(h)) >= h


def test_metrics_mape_only_when_meaningful():
    pos = regression_metrics([10, 20, 30], [11, 19, 33])
    assert pos["mape"] == pytest.approx(100 * np.mean([0.1, 0.05, 0.1]))
    neg = regression_metrics([-5, 10, 20], [-4, 9, 21])
    assert neg["mape"] is None and neg["mape_note"]
    assert smape([0, 0], [0, 0]) == 0
    assert regression_metrics([1, 2, 3, 4], [1, 2, 3, 4])["r2"] == 1.0


def test_interval_coverage_and_psi():
    assert interval_coverage([1, 2, 3], [0, 0, 5], [2, 2, 6]) == pytest.approx(2 / 3)
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 2000), rng.normal(0, 1, 500)) < 0.1
    assert psi(rng.normal(0, 1, 2000), rng.normal(3, 1, 500)) > 0.25


def test_baselines_use_only_past(demo):
    s = demo["price"]
    idx = s.index[400:410]
    b = baseline_predictions(s, idx, 48)
    assert np.allclose(b["persistence"], s.shift(48).reindex(idx))
    assert np.allclose(b["seasonal_naive_weekly"], s.shift(168).reindex(idx))


def test_training_is_chronological_reproducible_and_beats_or_reports_baseline():
    df = generate_demo(days=200, seed=2)
    kw = dict(task="price", horizon=24, algos=["lightgbm"], n_iter=1, seed=5, country="DE")
    r1, r2 = train_regression(df, **kw), train_regression(df, **kw)
    assert r1["results"]["lightgbm"]["test"]["mae"] == pytest.approx(r2["results"]["lightgbm"]["test"]["mae"])  # reproducible
    assert r1["train_end"] < r1["test_start"]  # chronological split with purge gap
    assert r1["results"]["lightgbm"]["interval"]["test_coverage"] is not None
    assert set(r1["baselines"]) == {"persistence", "seasonal_naive_daily", "seasonal_naive_weekly"}


def test_entsoe_parser_fixture():
    xml = """<?xml version="1.0"?><Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
    <TimeSeries><Period><timeInterval><start>2024-01-01T00:00Z</start><end>2024-01-01T03:00Z</end></timeInterval><resolution>PT60M</resolution>
    <Point><position>1</position><price.amount>50.5</price.amount></Point><Point><position>2</position><price.amount>-3.0</price.amount></Point>
    <Point><position>3</position><price.amount>70</price.amount></Point></Period></TimeSeries></Publication_MarketDocument>"""
    df = _parse_entsoe(xml, "price")
    assert df["price"].tolist() == [50.5, -3.0, 70.0] and df.index[0] == pd.Timestamp("2024-01-01 00:00")
