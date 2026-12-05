"""Overview KPIs, market intelligence and model drift monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..errors import AppError
from ..markets import get_market
from ..ml.metrics import psi, regression_metrics
from ..orm import AnomalyEvent, Dataset, ModelVersion
from . import anomaly, features as F, forecasting, ingestion, registry


def _ds(db: Session, ds_id: int) -> Dataset:
    ds = db.get(Dataset, ds_id)
    if ds is None:
        raise AppError("Dataset not found", 404, "not_found")
    return ds


def overview(db: Session, ds_id: int) -> dict:
    ds = _ds(db, ds_id)
    df = ingestion.load_dataset_df(db, ds_id, ["price", "load"] if "load" in ds.columns else ["price"]) if "price" in ds.columns else None
    mkt = get_market(ds.market_id)
    out: dict = {"dataset": {"id": ds.id, "name": ds.name, "market": mkt["name"], "is_demo": ds.is_demo, "source": ds.source,
                             "start": ds.start_ts.isoformat(), "end": ds.end_ts.isoformat(), "rows": ds.n_rows},
                 "unit": mkt["price_unit"], "kpis": {}, "forecast": None, "spike": None, "load_forecast": None, "warnings": []}
    now = pd.Timestamp.now("UTC").tz_localize(None)
    out["kpis"]["data_age_hours"] = float((now - pd.Timestamp(ds.end_ts)) / pd.Timedelta(hours=1))
    if ds.is_demo:
        out["warnings"].append("DEMO DATA - synthetic, not real market data.")
    if df is not None and df["price"].notna().any():
        p = df["price"].dropna()
        last_ts = p.index[-1]
        out["kpis"].update(latest_price=float(p.iloc[-1]), latest_ts=last_ts.isoformat(),
                           avg_24h=float(p.iloc[-24:].mean()), avg_prev_24h=float(p.iloc[-48:-24].mean()) if len(p) >= 48 else None,
                           avg_7d=float(p.iloc[-168:].mean()), max_7d=float(p.iloc[-168:].max()), min_7d=float(p.iloc[-168:].min()),
                           volatility_7d=float(p.iloc[-168:].std()), volatility_30d=float(p.iloc[-720:].std()))
        a = out["kpis"]
        a["change_24h_pct"] = (100 * (a["avg_24h"] - a["avg_prev_24h"]) / abs(a["avg_prev_24h"])) if a.get("avg_prev_24h") else None
        out["kpis"]["anomalies_30d"] = db.scalar(select(func.count()).select_from(AnomalyEvent).where(
            AnomalyEvent.dataset_id == ds_id, AnomalyEvent.ts > last_ts.to_pydatetime() - pd.Timedelta(days=30).to_pytimedelta()))
        out["kpis"]["anomalies_30d_available"] = db.scalar(select(func.count()).select_from(AnomalyEvent).where(AnomalyEvent.dataset_id == ds_id)) > 0
    for key, task in (("forecast", "price"), ("load_forecast", "load")):
        try:
            f = forecasting.make_forecast(db, ds_id, task, 24, persist=False)
            y = np.array([pt["yhat"] for pt in f["points"]])
            ts = [pt["ts"] for pt in f["points"]]
            out[key] = {"mean": float(y.mean()), "peak": float(y.max()), "peak_ts": ts[int(y.argmax())], "min": float(y.min()),
                        "min_ts": ts[int(y.argmin())], "confidence": f["confidence"]["level"], "model": f["model"]["version"]}
        except AppError as e:
            out[key] = {"unavailable": e.message}
    try:
        sp = forecasting.spike_risk(db, ds_id, 24)
        probs = [pt["prob"] for pt in sp["points"]]
        out["spike"] = {"max_prob": max(probs), "n_flagged": sum(pt["flag"] for pt in sp["points"]), "cutoff": sp["cutoff_prob"],
                        "base_rate": sp["base_rate_test"]}
    except AppError as e:
        out["spike"] = {"unavailable": e.message}
    out["models"] = [{"id": m.id, "task": m.task, "horizon": m.horizon, "algorithm": m.algorithm, "version": m.version,
                      "trained_until": m.trained_until.isoformat() if m.trained_until else None}
                     for m in db.scalars(select(ModelVersion).where(ModelVersion.dataset_id == ds_id, ModelVersion.is_active.is_(True)))]
    return out


def intelligence(db: Session, ds_id: int) -> dict:
    ds = _ds(db, ds_id)
    df = ingestion.load_dataset_df(db, ds_id)
    if "price" not in df:
        raise AppError("Market intelligence needs a price column", 422, "no_price")
    p = df["price"].dropna()
    out: dict = {"is_demo": ds.is_demo, "unit": get_market(ds.market_id)["price_unit"]}
    out["stats"] = {"mean": float(p.mean()), "median": float(p.median()), "std": float(p.std()), "p5": float(p.quantile(.05)),
                    "p95": float(p.quantile(.95)), "min": float(p.min()), "max": float(p.max()),
                    "negative_hours_pct": float((p < 0).mean() * 100), "n": int(len(p))}
    prof = p.groupby([p.index.dayofweek, p.index.hour]).mean().unstack()
    out["heatmap"] = {"z": np.round(prof.reindex(index=range(7), columns=range(24)).values, 2).tolist(),
                      "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "hours": list(range(24))}
    m = p.resample("MS").mean()
    out["monthly"] = {"month": [d.strftime("%Y-%m") for d in m.index], "mean": np.round(m.values, 2).tolist()}
    drivers = df.copy()
    if {"load", "wind_generation", "solar_generation"} <= set(df.columns):
        drivers["residual_load"] = df["load"] - df["wind_generation"] - df["solar_generation"]
        drivers["renewable_share_pct"] = 100 * (df["wind_generation"] + df["solar_generation"]) / df["load"].replace(0, np.nan)
    corr = []
    for c in drivers.columns:
        if c == "price":
            continue
        pair = pd.concat([drivers["price"], drivers[c]], axis=1).dropna()
        if len(pair) > 200 and pair.iloc[:, 1].std() > 0:
            r, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            corr.append({"driver": c, "spearman": float(r), "n": int(len(pair))})
    out["correlations"] = sorted(corr, key=lambda d: -abs(d["spearman"]))
    if "residual_load" in drivers:
        pair = pd.concat([drivers["residual_load"], drivers["price"]], axis=1).dropna()
        pair["bin"] = pd.qcut(pair["residual_load"], 12, duplicates="drop")
        g = pair.groupby("bin", observed=True).agg(x=("residual_load", "mean"), p50=("price", "median"),
                                                   p10=("price", lambda s: s.quantile(.1)), p90=("price", lambda s: s.quantile(.9)))
        out["merit_curve"] = {"x": np.round(g["x"].values, 1).tolist(), "p50": np.round(g["p50"].values, 2).tolist(),
                              "p10": np.round(g["p10"].values, 2).tolist(), "p90": np.round(g["p90"].values, 2).tolist()}
        rs = drivers["renewable_share_pct"]
        pair2 = pd.concat([rs, drivers["price"]], axis=1).dropna()
        pair2["q"] = pd.qcut(pair2.iloc[:, 0], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], duplicates="drop")
        t = pair2.groupby("q", observed=True).agg(share=(pair2.columns[0], "mean"), price=("price", "mean"), std=("price", "std"))
        out["renewable_quartiles"] = [{"quartile": str(i), "avg_share_pct": float(r.share), "avg_price": float(r.price), "price_std": float(r["std"])}
                                      for i, r in t.iterrows()]
        by_h = drivers.groupby(drivers.index.hour)[["wind_generation", "solar_generation", "load"]].mean()
        out["renewables_by_hour"] = {c: np.round(by_h[c].values, 0).tolist() for c in by_h.columns}
    out["regimes"] = anomaly.regimes(df)
    out["notes"] = ["Correlations are descriptive (Spearman) and do not establish causation.",
                    "Residual load = load - wind - solar generation; the merit-order curve shows the historical association with price."]
    return out


def drift(db: Session, mv: ModelVersion) -> dict:
    ds = _ds(db, mv.dataset_id)
    bundle = registry.load_bundle(mv)
    df = ingestion.load_dataset_df(db, ds.id)
    end = df.index.max()
    recent = df[df.index > end - pd.Timedelta(days=28)]
    # reference spans up to two years so that all seasons are represented
    ref = df[(df.index <= end - pd.Timedelta(days=28)) & (df.index > end - pd.Timedelta(days=28 + 730))]
    feats = []
    for c in [bundle["target"], *bundle["covariates"]]:
        if c in df:
            v = psi(ref[c], recent[c])
            feats.append({"feature": c, "psi": None if np.isnan(v) else v,
                          "status": "n/a" if np.isnan(v) else ("stable" if v < 0.1 else "moderate" if v < 0.25 else "significant"),
                          "ref_mean": float(ref[c].mean()), "recent_mean": float(recent[c].mean())})
    X = F.build_features(df, bundle["task"], bundle["horizon"], bundle["covariates"], bundle["country"],
                         with_seq=forecasting._needs_seq(bundle), channels=tuple(bundle["channels"])).reindex(columns=bundle["features"])
    X = X.iloc[F.WARMUP:]
    y = df[bundle["target"]].reindex(X.index)
    ok = y.notna()
    X, y = X[ok], y[ok]
    pred = pd.Series(bundle["estimator"].predict(X), index=X.index) if bundle["task"] != "spike" else None
    out = {"model": {"id": mv.id, "version": mv.version}, "window": {"recent_start": recent.index.min().isoformat(), "recent_end": end.isoformat()},
           "feature_drift": sorted(feats, key=lambda d: -(d["psi"] or 0)), "is_demo": ds.is_demo,
           "drift_note": "PSI compares the last 28 days with up to 2 years of earlier data. Seasonal inputs (weather, load, renewables) "
                         "legitimately shift with the time of year, so they never trigger a retraining recommendation on their own."}
    if pred is None:
        out["error_drift"] = {"available": False, "reason": "Error drift is implemented for regression models."}
        return out
    trained_until = pd.Timestamp(mv.trained_until)
    test_mae = (mv.metrics.get("test") or {}).get("mae")
    weekly = []
    abs_err = (y - pred).abs()
    for wk, s in abs_err.groupby(pd.Grouper(freq="W")):
        if len(s) >= 24 * 3:
            weekly.append({"week_end": wk.isoformat(), "mae": float(s.mean()), "out_of_sample": bool(s.index.min() > trained_until)})
    weekly = weekly[-12:]
    post = abs_err[abs_err.index > trained_until]
    rec = abs_err[abs_err.index > end - pd.Timedelta(days=14)]
    oos = len(post) >= 24 * 3
    cur = float((post if oos else rec).mean())
    ratio = cur / test_mae if test_mae else None
    out["error_drift"] = {"available": True, "reference_test_mae": test_mae, "current_mae": cur, "ratio": ratio,
                          "out_of_sample": oos, "n_hours": int(len(post if oos else rec)), "weekly": weekly,
                          "note": None if oos else "No data after the model's training cutoff yet: the recent error shown is IN-SAMPLE "
                                                    "(the production model is refit on all data), so it is not evidence of drift."}
    seasonal = {"temperature", "solar_radiation", "solar_generation", "cloud_cover", "wind_speed", "wind_generation", "load"}
    prob_feat = [f for f in feats if f["status"] == "significant" and f["feature"] not in seasonal]
    for f in feats:
        f["seasonal_input"] = f["feature"] in seasonal
    degraded = oos and ratio is not None and ratio > 1.5
    out["recommendation"] = ("Retrain recommended: " + ("out-of-sample error is >1.5x the hold-out error. " if degraded else "")
                             + (f"significant drift in non-seasonal inputs: {', '.join(f['feature'] for f in prob_feat)}." if prob_feat else "")
                             if (degraded or prob_feat) else "No retraining trigger: inputs stable and no out-of-sample degradation detected.")
    out["retrain_recommended"] = bool(degraded or prob_feat)
    return out
