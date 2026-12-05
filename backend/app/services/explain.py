"""SHAP explanations (tree models) with natural-language summaries built only from the computed numbers."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import shap
from sqlalchemy.orm import Session

from ..errors import AppError
from ..orm import Dataset, ModelVersion
from . import features as F
from . import forecasting, ingestion, registry

_expl: dict[int, tuple] = {}
_lock = threading.Lock()


def _inner(bundle: dict):
    est = bundle["estimator"]
    est = getattr(est, "model_", est)  # unwrap LevelAdjusted
    if not hasattr(est, "steps"):
        raise AppError("SHAP explanations are available for tree models (RF/XGBoost/LightGBM); this model is a neural network.",
                       422, "explain_unsupported")
    return est


def _explainer(mv: ModelVersion, bundle: dict):
    with _lock:
        if mv.id in _expl:
            return _expl[mv.id]
    pipe = _inner(bundle)
    model = pipe.steps[-1][1]
    ex = shap.TreeExplainer(model)
    with _lock:
        _expl[mv.id] = (pipe, ex)
    return pipe, ex


def _shap(pipe, ex, X: pd.DataFrame):
    Xt = pipe[:-1].transform(X)
    sv = ex.shap_values(Xt)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    base = float(np.ravel(ex.expected_value)[0])
    return Xt, sv, base


def _level(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    col = bundle.get("base_col")
    if not col:
        return np.zeros(len(X))
    est = bundle["estimator"]
    lv = X[col].to_numpy(float)
    return np.where(np.isnan(lv), getattr(est, "fallback_", 0.0), lv)


def _hist_X(db: Session, ds: Dataset, bundle: dict, n: int) -> pd.DataFrame:
    df = ingestion.load_dataset_df(db, ds.id)
    X = F.build_features(df, bundle["task"], bundle["horizon"], bundle["covariates"], bundle["country"],
                         with_seq=forecasting._needs_seq(bundle), channels=tuple(bundle["channels"]))
    X = X.reindex(columns=bundle["features"]).iloc[F.WARMUP:].dropna(subset=[c for c in bundle["features"] if "lag_" in c][:1])
    return X.iloc[-n:]


def global_importance(db: Session, mv: ModelVersion, n: int = 400) -> dict:
    ds = db.get(Dataset, mv.dataset_id)
    bundle = registry.load_bundle(mv)
    pipe, ex = _explainer(mv, bundle)
    X = _hist_X(db, ds, bundle, 3000)
    X = X.iloc[np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)]  # evenly spaced across the last ~125 days
    Xt, sv, base = _shap(pipe, ex, X)
    imp = np.abs(sv).mean(0)
    order = np.argsort(-imp)[:20]
    feats = []
    for i in order:
        c = Xt.columns[i]
        v = Xt[c].to_numpy(float)
        corr = float(np.corrcoef(v, sv[:, i])[0, 1]) if np.std(v) > 0 and np.std(sv[:, i]) > 0 else 0.0
        feats.append({"feature": c, "mean_abs_shap": float(imp[i]), "direction_corr": corr})
    unit = "deviation from trailing 7-day level" if bundle.get("base_col") else "model output units"
    top = feats[:3]
    summary = (f"Across {len(X)} sampled hours, the most influential inputs for the {mv.algorithm} model were "
               + ", ".join(f"{f['feature']} (mean |SHAP| {f['mean_abs_shap']:.2f})" for f in top)
               + f". SHAP values are expressed as {unit}. These describe how the model uses its inputs, not causal effects in the market.")
    return {"model": {"id": mv.id, "version": mv.version, "algorithm": mv.algorithm}, "n_samples": int(len(X)), "unit_note": unit,
            "features": feats, "summary": summary, "is_demo": ds.is_demo}


def _rows_for(db: Session, ds: Dataset, bundle: dict, stamps: list[pd.Timestamp]) -> pd.DataFrame:
    df = ingestion.load_dataset_df(db, ds.id)
    last = df[bundle["target"]].last_valid_index()
    if max(stamps) <= last:
        X = F.build_features(df, bundle["task"], bundle["horizon"], bundle["covariates"], bundle["country"],
                             with_seq=forecasting._needs_seq(bundle), channels=tuple(bundle["channels"]))
        X = X.reindex(columns=bundle["features"])
        missing = [t for t in stamps if t not in X.index]
        if missing:
            raise AppError(f"Timestamp {missing[0]} is outside the dataset range", 422, "bad_timestamp")
        return X.loc[stamps]
    h = int(np.ceil((max(stamps) - last) / pd.Timedelta(hours=1)))
    if h > bundle["horizon"]:
        raise AppError(f"Timestamp is {h}h ahead; this model covers {bundle['horizon']}h", 422, "bad_timestamp")
    prep = forecasting.prepare(db, ds, bundle, h, None, None, df)
    hist = F.build_features(prep.frame, bundle["task"], bundle["horizon"], bundle["covariates"], bundle["country"],
                            with_seq=forecasting._needs_seq(bundle), channels=tuple(bundle["channels"])).reindex(columns=bundle["features"])
    return hist.loc[stamps]


def local_explanation(db: Session, mv: ModelVersion, ts: pd.Timestamp, compare_ts: pd.Timestamp | None = None, top: int = 8) -> dict:
    ds = db.get(Dataset, mv.dataset_id)
    bundle = registry.load_bundle(mv)
    pipe, ex = _explainer(mv, bundle)
    compare_ts = compare_ts if compare_ts is not None else ts - pd.Timedelta(hours=24)
    X = _rows_for(db, ds, bundle, [ts, compare_ts])
    Xt, sv, base = _shap(pipe, ex, X)
    lvl = _level(bundle, X)
    pred = bundle["estimator"].predict(X)
    unit = forecasting.COL_UNITS["load"] if bundle["task"] == "load" else "price units"

    def contribs(i):
        order = np.argsort(-np.abs(sv[i]))[:top]
        return [{"feature": Xt.columns[j], "value": float(Xt.iloc[i, j]), "shap": float(sv[i, j])} for j in order]

    cur, prv = contribs(0), contribs(1)
    diff = sv[0] - sv[1]
    dorder = np.argsort(-np.abs(diff))[:top]
    changes = [{"feature": Xt.columns[j], "value_now": float(Xt.iloc[0, j]), "value_before": float(Xt.iloc[1, j]),
                "shap_change": float(diff[j])} for j in dorder]
    d_pred, d_level = float(pred[0] - pred[1]), float(lvl[0] - lvl[1])
    up = [c for c in changes if c["shap_change"] > 0][:3]
    dn = [c for c in changes if c["shap_change"] < 0][:3]
    word = "higher" if d_pred > 0 else "lower"
    fmt = lambda c: f"{c['feature']} ({c['value_before']:.1f} -> {c['value_now']:.1f}, {c['shap_change']:+.1f})"
    parts = [f"The model predicts {pred[0]:.1f} at {ts:%Y-%m-%d %H:%M} UTC, {abs(d_pred):.1f} {word} than at {compare_ts:%Y-%m-%d %H:%M} ({pred[1]:.1f})."]
    if bundle.get("base_col"):
        parts.append(f"The trailing 7-day level moved by {d_level:+.1f}; the remaining {d_pred - d_level:+.1f} comes from the learned adjustments.")
    if up:
        parts.append("Inputs pushing the prediction up relative to the comparison hour: " + "; ".join(map(fmt, up)) + ".")
    if dn:
        parts.append("Inputs pushing it down: " + "; ".join(map(fmt, dn)) + ".")
    parts.append("This describes the model's learned associations, not a causal market explanation.")
    return {"model": {"id": mv.id, "version": mv.version, "algorithm": mv.algorithm}, "ts": ts.isoformat(), "compare_ts": compare_ts.isoformat(),
            "prediction": float(pred[0]), "prediction_compare": float(pred[1]), "level": float(lvl[0]), "level_compare": float(lvl[1]),
            "expected_adjustment": base, "contributions": cur, "contributions_compare": prv, "changes": changes,
            "summary": " ".join(parts), "unit_note": unit, "is_demo": ds.is_demo}
