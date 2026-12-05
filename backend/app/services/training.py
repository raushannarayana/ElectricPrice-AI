"""Model training: baselines, time-series CV, hyper-parameter search, interval calibration, diagnostics.

Selection rule: the algorithm with the lowest mean *cross-validated* MAE (expanding-window TimeSeriesSplit with a
purge gap equal to the horizon) wins. The chronological hold-out test block (last 15% of rows) is evaluated once per
algorithm for reporting and is never used for selection or tuning. Imputation/scaling live inside the estimator
pipelines so they are fitted on training folds only.
"""
from __future__ import annotations

import logging
import math
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from ..ml.lstm import TORCH_AVAILABLE, LSTMRegressor
from ..ml.metrics import interval_coverage, regression_metrics
from ..ml.transformers import DropPrefix, LevelAdjusted
from .features import SEQ_LEN, TASK_TARGET, WARMUP, build_features, candidate_covariates, seq_channels

log = logging.getLogger("training")
ALGOS = ["random_forest", "xgboost", "lightgbm", "lstm"]
SPACES: dict[str, dict] = {
    "random_forest": {"n_estimators": [100, 150], "max_depth": [8, 12, 16], "min_samples_leaf": [3, 8], "max_features": [0.5, 0.8]},
    "xgboost": {"n_estimators": [200, 350], "learning_rate": [0.03, 0.06, 0.1], "max_depth": [3, 5, 7], "subsample": [0.7, 0.9],
                "colsample_bytree": [0.6, 0.9], "min_child_weight": [1, 5], "reg_lambda": [1.0, 5.0]},
    "lightgbm": {"n_estimators": [200, 400], "learning_rate": [0.03, 0.06, 0.1], "num_leaves": [15, 31, 63],
                 "min_child_samples": [10, 30, 60], "subsample": [0.7, 0.9], "colsample_bytree": [0.6, 0.9]},
    "lstm": {"hidden": [32, 64], "lr": [1e-3, 2e-3], "epochs": [10]},
}


def algorithms_available() -> dict[str, dict]:
    return {a: {"available": a != "lstm" or TORCH_AVAILABLE,
                "reason": None if (a != "lstm" or TORCH_AVAILABLE) else "PyTorch is not installed (pip install torch)"} for a in ALGOS}


def build_estimator(algo: str, params: dict, seed: int, channels: tuple[str, ...] = (), base_col: str | None = None):
    """base_col set -> predict deviation from that leakage-safe level feature (target transform 'level_adjusted')."""
    est = _raw_estimator(algo, params, seed, channels)
    return LevelAdjusted(est, base_col) if base_col else est


def _raw_estimator(algo: str, params: dict, seed: int, channels: tuple[str, ...] = ()):
    if algo == "lstm":
        return LSTMRegressor(channels=channels, seq_len=SEQ_LEN, seed=seed, **params)
    if algo == "random_forest":
        model = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    elif algo == "xgboost":
        model = xgb.XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", objective="reg:squarederror", **params)
    elif algo == "lightgbm":
        model = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, subsample_freq=1, **params)
    else:
        raise ValueError(f"Unknown algorithm {algo}")
    return Pipeline([("drop", DropPrefix()), ("imp", SimpleImputer(strategy="median").set_output(transform="pandas")), ("model", model)])


def baseline_predictions(series: pd.Series, index: pd.DatetimeIndex, horizon: int) -> dict[str, np.ndarray]:
    daily_lag = 24 * math.ceil(horizon / 24)
    return {
        "persistence": series.shift(horizon).reindex(index).to_numpy(),
        "seasonal_naive_daily": series.shift(daily_lag).reindex(index).to_numpy(),
        "seasonal_naive_weekly": series.shift(max(168, horizon)).reindex(index).to_numpy(),
    }


def _cv(make: Callable, X: pd.DataFrame, y: np.ndarray, splits: list):
    folds, oof = [], np.full(len(y), np.nan)
    for tr, va in splits:
        est = make()
        est.fit(X.iloc[tr], y[tr])
        p = est.predict(X.iloc[va])
        oof[va] = p
        folds.append(regression_metrics(y[va], p))
    return folds, oof


def _diagnostics(ts: pd.DatetimeIndex, y, yhat, lo, hi) -> dict:
    res = y - yhat
    hist, edges = np.histogram(res, bins=30)
    acf = [float(np.corrcoef(res[:-k], res[k:])[0, 1]) for k in range(1, 49)] if len(res) > 100 else []
    dw = float(np.sum(np.diff(res) ** 2) / np.sum(res ** 2)) if np.sum(res ** 2) > 0 else None
    by_hour = pd.Series(np.abs(res), index=ts).groupby(ts.hour).mean()
    keep = slice(-1000, None)
    return {
        "residual": {"mean": float(res.mean()), "std": float(res.std()), "skew": float(stats.skew(res)),
                     "kurtosis": float(stats.kurtosis(res)), "durbin_watson": dw,
                     "hist_counts": hist.tolist(), "hist_edges": [float(e) for e in edges], "acf_1_48": acf},
        "mae_by_hour": {int(h): float(v) for h, v in by_hour.items()},
        "holdout_series": {"ts": [t.isoformat() for t in ts[keep]], "actual": np.round(y[keep], 2).tolist(),
                           "pred": np.round(yhat[keep], 2).tolist(), "lo": np.round(lo[keep], 2).tolist(),
                           "hi": np.round(hi[keep], 2).tolist()},
    }


def train_regression(df: pd.DataFrame, task: str, horizon: int, algos: list[str], n_iter: int, seed: int,
                     country: str | None, covariate_mode: str = "full", interval_level: float = 0.9,
                     progress: Callable[[float, str], None] | None = None, target_transform: str = "level_adjusted") -> dict:
    progress = progress or (lambda p, m: None)
    target = TASK_TARGET[task]
    if target not in df or df[target].notna().sum() < 24 * 45:
        raise ValueError(f"Not enough '{target}' data to train (need at least 45 days of hourly values).")
    covs = candidate_covariates(task, df)
    if covariate_mode == "weather_only":
        covs = [c for c in covs if c in ("temperature", "wind_speed", "solar_radiation", "cloud_cover")]
    elif covariate_mode == "none":
        covs = []
    use_lstm = "lstm" in algos
    base_col = f"{target}_roll_mean_168" if target_transform == "level_adjusted" else None
    channels = seq_channels(task, df)
    X_all = build_features(df, task, horizon, covs, country, with_seq=use_lstm, channels=channels).iloc[WARMUP:]
    y_all = df[target].iloc[WARMUP:]
    keep = y_all.notna().to_numpy()
    X, y, ts = X_all[keep], y_all[keep].to_numpy(float), X_all.index[keep]
    n = len(y)
    n_test = max(int(0.15 * n), 24 * 14)
    test_start = n - n_test
    n_train = test_start - horizon  # purge gap between train and test
    if n_train < 24 * 30:
        raise ValueError("Not enough data after reserving the hold-out block; provide more history.")
    Xtr, ytr, Xte, yte, ts_te = X.iloc[:n_train], y[:n_train], X.iloc[test_start:], y[test_start:], ts[test_start:]
    splits = list(TimeSeriesSplit(n_splits=3, gap=horizon).split(Xtr))
    val_idx = np.concatenate([v for _, v in splits])
    series = df[target]
    base_cv = baseline_predictions(series, ts[:n_train][val_idx], horizon)
    base_te = baseline_predictions(series, ts_te, horizon)
    baselines = {k: {"cv": regression_metrics(ytr[val_idx], base_cv[k]), "test": regression_metrics(yte, base_te[k])} for k in base_cv}
    best_base = min(baselines, key=lambda k: baselines[k]["cv"].get("mae", np.inf) if baselines[k]["cv"].get("n") else np.inf)

    algos = [a for a in algos if a in ALGOS]
    results: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    steps = sum((1 if a == "lstm" else n_iter) * 3 + 2 for a in algos if a != "lstm" or (TORCH_AVAILABLE and n >= 5000)) + 1
    done = 0

    def tick(msg):
        nonlocal done
        done += 1
        progress(min(0.95, done / steps), msg)

    for algo in algos:
        if algo == "lstm" and not TORCH_AVAILABLE:
            skipped[algo] = "PyTorch is not installed"
            continue
        if algo == "lstm" and n < 5000:
            skipped[algo] = "Fewer than 5,000 rows: a recurrent network is not appropriate"
            continue
        n_cand = 1 if algo == "lstm" else n_iter
        cands = list(ParameterSampler(SPACES[algo], n_iter=min(n_cand, int(np.prod([len(v) for v in SPACES[algo].values()]))),
                                      random_state=seed))
        search = []
        for params in cands:
            make = lambda p=params: build_estimator(algo, p, seed, channels, base_col)
            folds, oof = _cv(make, Xtr, ytr, splits)
            for _ in range(3):
                tick(f"{algo}: CV candidate")
            search.append({"params": params, "cv_mae": float(np.mean([f["mae"] for f in folds])), "folds": folds, "oof": oof})
        bi = int(np.argmin([s["cv_mae"] for s in search]))
        bs = search[bi]
        est = build_estimator(algo, bs["params"], seed, channels, base_col).fit(Xtr, ytr)
        pte = est.predict(Xte)
        tick(f"{algo}: hold-out evaluation")
        resid = (ytr[val_idx] - bs["oof"][val_idx])
        a = (1 - interval_level) / 2
        qlo, qhi = float(np.quantile(resid, a)), float(np.quantile(resid, 1 - a))
        cov = interval_coverage(yte, pte + qlo, pte + qhi)
        pooled = regression_metrics(ytr[val_idx], bs["oof"][val_idx])
        test_m = regression_metrics(yte, pte)
        results[algo] = {
            "params": bs["params"],
            "search": [{"params": s["params"], "cv_mae": s["cv_mae"]} for s in search],
            "cv": {"mae_mean": bs["cv_mae"], "folds": bs["folds"], "pooled": pooled},
            "test": test_m, "interval": {"lo": qlo, "hi": qhi, "level": interval_level, "test_coverage": cov},
            "skill_vs_best_baseline_cv": 1 - bs["cv_mae"] / baselines[best_base]["cv"]["mae"],
            "skill_vs_best_baseline_test": 1 - test_m["mae"] / baselines[best_base]["test"]["mae"],
            "_pte": pte,
        }
        # production refit on ALL labelled rows with the selected params
        final = build_estimator(algo, bs["params"], seed, channels, base_col).fit(X, y)
        results[algo]["_bundle"] = {
            "estimator": final, "features": list(X.columns), "algorithm": algo, "task": task, "horizon": horizon,
            "covariates": covs, "channels": list(channels), "country": country, "target": target,
            "interval": results[algo]["interval"], "seed": seed, "target_transform": target_transform, "base_col": base_col,
        }
        tick(f"{algo}: final refit")
    if not results:
        raise ValueError("No algorithm could be trained: " + "; ".join(f"{k}: {v}" for k, v in skipped.items()))
    best = min(results, key=lambda a: results[a]["cv"]["mae_mean"])  # selection on validation (CV), never test
    r = results[best]
    diag = _diagnostics(ts_te, yte, r["_pte"], r["_pte"] + r["interval"]["lo"], r["_pte"] + r["interval"]["hi"])
    progress(0.97, "diagnostics done")
    return {"results": results, "best": best, "baselines": baselines, "best_baseline": best_base, "skipped": skipped,
            "diagnostics": diag, "covariates": covs, "n_rows": int(n), "n_train": int(n_train), "n_test": int(n_test),
            "train_end": ts[n_train - 1], "test_start": ts[test_start], "trained_until": ts[-1]}


def train_spike(df: pd.DataFrame, horizon: int, seed: int, country: str | None, quantile: float = 0.95,
                covariate_mode: str = "full") -> dict:
    if "price" not in df or df["price"].notna().sum() < 24 * 90:
        raise ValueError("Spike model needs at least 90 days of price data.")
    covs = candidate_covariates("spike", df)
    if covariate_mode == "weather_only":
        covs = [c for c in covs if c in ("temperature", "wind_speed", "solar_radiation", "cloud_cover")]
    elif covariate_mode == "none":
        covs = []
    X_all = build_features(df, "spike", horizon, covs, country).iloc[WARMUP:]
    y_all = df["price"].iloc[WARMUP:]
    keep = y_all.notna().to_numpy()
    X, price, ts = X_all[keep], y_all[keep].to_numpy(float), X_all.index[keep]
    n = len(price)
    n_test = max(int(0.15 * n), 24 * 14)
    test_start = n - n_test
    n_train = test_start - horizon
    base = X["price_roll_mean_168"].to_numpy(float)
    base = np.where(np.isnan(base), np.nanmedian(base), base)
    dev = price - base  # deviation from trailing 7-day mean known at the forecast origin
    thr = float(np.quantile(dev[:n_train], quantile))  # defined from the training window only
    yb = (dev > thr).astype(int)
    Xtr, ytr, Xte, yte = X.iloc[:n_train], yb[:n_train], X.iloc[test_start:], yb[test_start:]
    splits = list(TimeSeriesSplit(n_splits=3, gap=horizon).split(Xtr))
    mk = lambda: Pipeline([("imp", SimpleImputer(strategy="median").set_output(transform="pandas")),
                           ("model", lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                                        verbose=-1, n_jobs=-1))])
    oof = np.full(len(ytr), np.nan)
    for tr, va in splits:
        m = mk().fit(Xtr.iloc[tr], ytr[tr])
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
    vm = ~np.isnan(oof)
    prec, rec, thrs = __import__("sklearn.metrics", fromlist=["precision_recall_curve"]).precision_recall_curve(ytr[vm], oof[vm])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    cutoff = float(thrs[int(np.nanargmax(f1[:-1]))]) if len(thrs) else 0.5  # chosen on validation only
    est = mk().fit(Xtr, ytr)
    p = est.predict_proba(Xte)[:, 1]
    pred = (p >= cutoff).astype(int)
    tp = int(((pred == 1) & (yte == 1)).sum())
    metrics = {
        "threshold_deviation": thr, "quantile": quantile, "cutoff_prob": cutoff, "base_rate_test": float(yte.mean()),
        "pr_auc": float(average_precision_score(yte, p)) if yte.sum() else None,
        "roc_auc": float(roc_auc_score(yte, p)) if 0 < yte.sum() < len(yte) else None,
        "brier": float(brier_score_loss(yte, p)), "precision": tp / max(1, int(pred.sum())), "recall": tp / max(1, int(yte.sum())),
        "n_test": int(len(yte)), "n_test_spikes": int(yte.sum()),
    }
    pers = pd.Series(yb, index=ts).shift(horizon).reindex(ts[test_start:]).fillna(0).to_numpy().astype(int)
    tpb = int(((pers == 1) & (yte == 1)).sum())
    baselines = {"base_rate": {"pr_auc": float(yte.mean())},
                 "persistence_label": {"precision": tpb / max(1, int(pers.sum())), "recall": tpb / max(1, int(yte.sum()))}}
    final = mk().fit(X, yb)
    bundle = {"estimator": final, "features": list(X.columns), "algorithm": "lightgbm_clf", "task": "spike", "horizon": horizon,
              "covariates": covs, "channels": [], "country": country, "target": "price", "threshold_deviation": thr,
              "cutoff_prob": cutoff, "interval": {}, "seed": seed}
    return {"bundle": bundle, "metrics": metrics, "baselines": baselines, "trained_until": ts[-1], "n_rows": int(n),
            "covariates": covs}
