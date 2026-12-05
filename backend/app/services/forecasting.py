"""Forecast generation, spike risk, scenarios and sensitivity. Everything is computed from stored models and data."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..errors import AppError
from ..markets import get_market
from ..orm import Dataset, Forecast, ModelVersion
from . import features as F
from . import ingestion, registry

log = logging.getLogger("forecasting")
COL_UNITS = {"price": "currency/MWh", "load": "MW"}


@dataclass
class Prepared:
    frame: pd.DataFrame
    X: pd.DataFrame
    future_idx: pd.DatetimeIndex
    origin: pd.Timestamp
    backtest: bool
    sources: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _needs_seq(bundle: dict) -> bool:
    return any(f.startswith("seq_") for f in bundle["features"])


def apply_overrides(frame: pd.DataFrame, idx: pd.DatetimeIndex, ov: dict | None) -> pd.DataFrame:
    if not ov:
        return frame
    f = frame.copy()
    if ov.get("temperature_delta") and "temperature" in f:
        f.loc[idx, "temperature"] += float(ov["temperature_delta"])
    if ov.get("load_pct") and "load" in f:
        f.loc[idx, "load"] *= 1 + float(ov["load_pct"]) / 100
    for pct_key, cols in (("wind_pct", ("wind_generation", "wind_speed")), ("solar_pct", ("solar_generation", "solar_radiation"))):
        if ov.get(pct_key):
            for c in cols:
                if c in f:
                    f.loc[idx, c] = f.loc[idx, c] * (1 + float(ov[pct_key]) / 100)
    return f


def prepare(db: Session, ds: Dataset, bundle: dict, horizon: int, origin: pd.Timestamp | None = None,
            overrides: dict | None = None, df: pd.DataFrame | None = None, _fill_load: bool = True) -> Prepared:
    df = ingestion.load_dataset_df(db, ds.id) if df is None else df
    target = bundle["target"]
    last_obs = df[target].last_valid_index()
    if last_obs is None:
        raise AppError("Dataset has no target observations", 409, "no_data")
    T = pd.Timestamp(origin) if origin is not None else last_obs
    if T > last_obs:
        raise AppError(f"Origin {T} is after the last observation {last_obs}", 422, "bad_origin")
    if T < df.index.min() + pd.Timedelta(hours=400):
        raise AppError("Origin too early: not enough history before it for lag features", 422, "bad_origin")
    backtest = T < last_obs
    fidx = pd.date_range(T + pd.Timedelta(hours=1), periods=horizon, freq="1h")
    frame = df.reindex(df.index.union(fidx))
    frame.loc[frame.index > T, target] = np.nan  # nothing after the origin may reach the target features
    sources: dict = {}
    warns: list = []
    cov_missing = [c for c in bundle["covariates"] if c in frame]
    market = get_market(ds.market_id)
    for c in cov_missing:
        miss = frame.loc[fidx, c].isna()
        if not miss.any():
            sources[c] = "actual_values_as_proxy_for_forecast" if backtest else "provided_in_dataset"
            continue
        if c == "load" and bundle["task"] != "load" and _fill_load:
            lm = registry.active_model(db, ds.id, "load", horizon)
            if lm is not None:
                try:
                    lf = make_forecast(db, ds.id, "load", horizon, origin=T, persist=False, _fill_load=False, df=df)
                    s = pd.Series([p["yhat"] for p in lf["points"]], index=pd.DatetimeIndex([p["ts"] for p in lf["points"]]))
                    frame.loc[fidx, c] = frame.loc[fidx, c].fillna(s.reindex(fidx))
                    sources[c] = f"demand_model:{lm.version}"
                    continue
                except Exception as e:  # noqa: BLE001
                    log.warning("load model fill failed: %s", e)
        fill = F.climatology_fill(df[df.index <= T], fidx, [c])[c]
        frame.loc[fidx, c] = frame.loc[fidx, c].fillna(fill)
        sources[c] = "climatology_profile"
    if any(v == "climatology_profile" for v in sources.values()):
        cl = [k for k, v in sources.items() if v == "climatology_profile"]
        warns.append(f"No future values for {', '.join(cl)}: seasonal averages were used. Forecast skill is reduced; "
                     "provide weather/generation forecasts in the dataset for better results.")
    frame = apply_overrides(frame, fidx, overrides)
    X_all = F.build_features(frame, bundle["task"] if bundle["task"] != "spike" else "spike", bundle["horizon"], bundle["covariates"],
                             bundle["country"], with_seq=_needs_seq(bundle), channels=tuple(bundle["channels"]))
    X = X_all.reindex(columns=bundle["features"]).loc[fidx]
    return Prepared(frame, X, fidx, T, backtest, sources, warns)


def _predict(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    est = bundle["estimator"]
    if bundle["task"] == "spike":
        return est.predict_proba(X)[:, 1]
    return est.predict(X)


def confidence(mv: ModelVersion, sources: dict, horizon: int) -> dict:
    reasons, score = [], 0
    m = mv.metrics or {}
    scv, ste = m.get("skill_cv"), m.get("skill_test")
    if scv is not None and ste is not None and scv > 0.10 and ste > 0.10:
        score += 2
        reasons.append(f"Beats the best naive baseline in validation ({scv:.0%}) and hold-out ({ste:.0%}).")
    elif scv is not None and ste is not None and scv > 0 and ste > 0:
        score += 1
        reasons.append("Beats naive baselines, but only modestly.")
    else:
        reasons.append("Does NOT clearly beat the best naive baseline in both validation and hold-out - treat with caution.")
    iv = mv.interval or {}
    cov, lvl = iv.get("test_coverage"), iv.get("level")
    if cov is not None and lvl is not None:
        if abs(cov - lvl) <= 0.05:
            score += 1
            reasons.append(f"Prediction interval hold-out coverage {cov:.0%} is close to nominal {lvl:.0%}.")
        else:
            reasons.append(f"Prediction interval hold-out coverage {cov:.0%} deviates from nominal {lvl:.0%}.")
    if any(v == "climatology_profile" for v in sources.values()):
        score -= 1
        reasons.append("Some target-time covariates are seasonal averages rather than forecasts.")
    if horizon >= 168:
        score -= 1
        reasons.append("7-day horizon: only information from at least 7 days earlier is available to the model.")
    return {"level": "high" if score >= 3 else "medium" if score >= 1 else "low", "score": score, "reasons": reasons}


def pick_model(db: Session, ds_id: int, task: str, horizon: int, model_id: int | None) -> ModelVersion:
    if model_id:
        mv = db.get(ModelVersion, model_id)
        if mv is None or mv.dataset_id != ds_id or mv.task != task:
            raise AppError("Model not found for this dataset/task", 404, "not_found")
        if mv.horizon < horizon:
            raise AppError(f"Model horizon bucket {mv.horizon}h cannot serve a {horizon}h forecast", 422, "bad_horizon")
        return mv
    mv = registry.active_model(db, ds_id, task, horizon)
    if mv is None:
        raise AppError(f"No trained '{task}' model covers a {horizon}h horizon. Train one in Model Lab first.", 409, "no_model",
                       {"task": task, "horizon": horizon})
    return mv


def make_forecast(db: Session, dataset_id: int, task: str, horizon: int, origin: pd.Timestamp | None = None,
                  model_id: int | None = None, overrides: dict | None = None, persist: bool = True,
                  _fill_load: bool = True, df: pd.DataFrame | None = None) -> dict:
    if task not in ("price", "load"):
        raise AppError("task must be 'price' or 'load'", 422, "bad_task")
    if not 1 <= horizon <= max(F.HORIZONS):
        raise AppError(f"horizon must be between 1 and {max(F.HORIZONS)} hours", 422, "bad_horizon")
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise AppError("Dataset not found", 404, "not_found")
    mv = pick_model(db, dataset_id, task, horizon, model_id)
    bundle = registry.load_bundle(mv)
    prep = prepare(db, ds, bundle, horizon, origin, overrides, df, _fill_load)
    yhat = _predict(bundle, prep.X)
    if task == "load":
        yhat = np.clip(yhat, 0, None)
    lo, hi = mv.interval.get("lo", 0.0), mv.interval.get("hi", 0.0)
    actual = prep.frame[bundle["target"]]
    full = ingestion.load_dataset_df(db, dataset_id, [bundle["target"]])[bundle["target"]] if df is None else df[bundle["target"]]
    points = [{"ts": t.isoformat(), "yhat": float(y), "lo": float(y + lo), "hi": float(y + hi),
               "actual": (None if pd.isna(full.get(t, np.nan)) else float(full.get(t))) if prep.backtest else None}
              for t, y in zip(prep.future_idx, yhat)]
    hist = full[(full.index <= prep.origin) & (full.index > prep.origin - pd.Timedelta(hours=24 * 7))]
    warns = list(prep.warnings)
    if prep.backtest and mv.trained_until is not None and prep.future_idx[-1] <= pd.Timestamp(mv.trained_until):
        warns.append("Backtest window lies inside the model's training data (final model is refit on all data): "
                     "accuracy shown here is optimistic. See hold-out metrics in Model Lab for honest estimates.")
    if ds.is_demo:
        warns.append("DEMO DATA - synthetic, not real market data.")
    out = {
        "dataset_id": dataset_id, "task": task, "unit": COL_UNITS[task] if task == "load" else get_market(ds.market_id)["price_unit"],
        "horizon": horizon, "origin": prep.origin.isoformat(), "backtest": prep.backtest, "is_demo": ds.is_demo,
        "model": {"id": mv.id, "version": mv.version, "algorithm": mv.algorithm, "bucket_horizon": mv.horizon,
                  "trained_until": mv.trained_until.isoformat() if mv.trained_until else None,
                  "test_mae": (mv.metrics.get("test") or {}).get("mae"), "skill_test": mv.metrics.get("skill_test"),
                  "skill_cv": mv.metrics.get("skill_cv")},
        "interval_level": mv.interval.get("level"), "points": points,
        "history": [{"ts": t.isoformat(), "value": float(v)} for t, v in hist.dropna().items()],
        "confidence": confidence(mv, prep.sources, horizon), "covariate_sources": prep.sources, "warnings": warns,
    }
    if persist and not prep.backtest and not overrides:
        row = db.scalars(select(Forecast).where(Forecast.dataset_id == dataset_id, Forecast.model_version_id == mv.id,
                                                 Forecast.task == task, Forecast.horizon == horizon,
                                                 Forecast.origin_ts == prep.origin.to_pydatetime())).first()
        payload = {"points": points, "confidence": out["confidence"], "covariate_sources": prep.sources}
        if row:
            row.payload = payload
        else:
            db.add(Forecast(dataset_id=dataset_id, model_version_id=mv.id, task=task, origin_ts=prep.origin.to_pydatetime(),
                            horizon=horizon, payload=payload))
        db.commit()
    return out


def spike_risk(db: Session, dataset_id: int, horizon: int, origin: pd.Timestamp | None = None) -> dict:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise AppError("Dataset not found", 404, "not_found")
    mv = pick_model(db, dataset_id, "spike", horizon, None)
    bundle = registry.load_bundle(mv)
    prep = prepare(db, ds, bundle, horizon, origin)
    p = _predict(bundle, prep.X)
    level = prep.X["price_roll_mean_168"].to_numpy(float)
    thr_price = level + bundle["threshold_deviation"]
    tm = mv.metrics.get("test", {})
    return {"dataset_id": dataset_id, "horizon": horizon, "origin": prep.origin.isoformat(), "model": {"id": mv.id, "version": mv.version},
            "definition": f"A spike is a price more than {bundle['threshold_deviation']:.1f} above its trailing 7-day mean "
                          f"(the {tm.get('quantile', 0.95):.0%} quantile of training deviations).",
            "cutoff_prob": bundle["cutoff_prob"], "base_rate_test": tm.get("base_rate_test"), "pr_auc": tm.get("pr_auc"),
            "n_test_spikes": tm.get("n_test_spikes"),
            "reliability_note": ("Few spikes in the hold-out set - probabilities are poorly validated."
                                 if (tm.get("n_test_spikes") or 0) < 30 else None),
            "points": [{"ts": t.isoformat(), "prob": float(pr), "flag": bool(pr >= bundle["cutoff_prob"]), "threshold_price": float(tp)}
                       for t, pr, tp in zip(prep.future_idx, p, thr_price)],
            "warnings": prep.warnings + (["DEMO DATA - synthetic, not real market data."] if ds.is_demo else [])}


SCENARIO_DOC = ("Scenario results are what the trained statistical model predicts if the chosen inputs differ. They show learned "
                "associations in historical data, not proven causal effects, and are unreliable outside the range of data the model saw.")


def run_scenario(db: Session, dataset_id: int, task: str, horizon: int, overrides: dict, model_id: int | None = None) -> dict:
    base = make_forecast(db, dataset_id, task, horizon, model_id=model_id, persist=False)
    scen = make_forecast(db, dataset_id, task, horizon, model_id=model_id, overrides=overrides, persist=False)
    b = np.array([p["yhat"] for p in base["points"]])
    s = np.array([p["yhat"] for p in scen["points"]])
    ignored = []
    ds_cols = ingestion.load_dataset_df(db, dataset_id).columns
    for k, cols in (("temperature_delta", ["temperature"]), ("load_pct", ["load"]), ("wind_pct", ["wind_generation", "wind_speed"]),
                    ("solar_pct", ["solar_generation", "solar_radiation"])):
        if overrides.get(k) and not any(c in ds_cols for c in cols):
            ignored.append(f"{k}: dataset has no {'/'.join(cols)} column")
    used = set(registry.load_bundle(pick_model(db, dataset_id, task, horizon, model_id))["covariates"])
    for k, cols in (("temperature_delta", ["temperature"]), ("load_pct", ["load"]), ("wind_pct", ["wind_generation", "wind_speed"]),
                    ("solar_pct", ["solar_generation", "solar_radiation"])):
        if overrides.get(k) and any(c in ds_cols for c in cols) and not (set(cols) & used):
            ignored.append(f"{k}: the model does not use {'/'.join(cols)} so it has no effect")
    return {"task": task, "horizon": horizon, "overrides": overrides, "unit": base["unit"], "is_demo": base["is_demo"],
            "ts": [p["ts"] for p in base["points"]], "baseline": b.tolist(), "scenario": s.tolist(),
            "summary": {"mean_baseline": float(b.mean()), "mean_scenario": float(s.mean()), "mean_delta": float((s - b).mean()),
                        "mean_delta_pct": float((s - b).mean() / abs(b.mean()) * 100) if b.mean() else None,
                        "peak_baseline": float(b.max()), "peak_scenario": float(s.max()), "max_delta": float((s - b).max()),
                        "min_delta": float((s - b).min())},
            "ignored": ignored, "model": base["model"], "disclaimer": SCENARIO_DOC, "warnings": base["warnings"]}


def run_sensitivity(db: Session, dataset_id: int, task: str, horizon: int, model_id: int | None = None) -> dict:
    ds = db.get(Dataset, dataset_id)
    mv = pick_model(db, dataset_id, task, horizon, model_id)
    bundle = registry.load_bundle(mv)
    df = ingestion.load_dataset_df(db, dataset_id)
    base_prep = prepare(db, ds, bundle, horizon, None, None, df)
    base = _predict(bundle, base_prep.X)
    drivers = {"temperature_delta": ("Temperature (degC)", [-6, -4, -2, 0, 2, 4, 6], ["temperature"]),
               "load_pct": ("Demand (%)", [-20, -10, -5, 0, 5, 10, 20], ["load"]),
               "wind_pct": ("Wind (%)", [-40, -20, -10, 0, 10, 20, 40], ["wind_generation", "wind_speed"]),
               "solar_pct": ("Solar (%)", [-40, -20, -10, 0, 10, 20, 40], ["solar_generation", "solar_radiation"])}
    out = []
    for key, (label, grid, cols) in drivers.items():
        if not (set(cols) & set(bundle["covariates"])):
            continue
        ys = []
        for g in grid:
            fr = apply_overrides(base_prep.frame, base_prep.future_idx, {key: g})
            X = F.build_features(fr, bundle["task"], bundle["horizon"], bundle["covariates"], bundle["country"],
                                 with_seq=_needs_seq(bundle), channels=tuple(bundle["channels"])).reindex(columns=bundle["features"]).loc[base_prep.future_idx]
            ys.append(float(np.mean(_predict(bundle, X) - base)))
        out.append({"driver": key, "label": label, "grid": grid, "mean_change": ys,
                    "swing": float(max(ys) - min(ys))})
    out.sort(key=lambda d: -d["swing"])
    return {"task": task, "horizon": horizon, "unit": COL_UNITS.get(task) or get_market(ds.market_id)["price_unit"],
            "drivers": out, "model": {"id": mv.id, "version": mv.version}, "disclaimer": SCENARIO_DOC, "is_demo": ds.is_demo}
