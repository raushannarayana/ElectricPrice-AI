"""Leakage-safe feature engineering for direct multi-horizon forecasting.

For a model with horizon bucket ``h`` (24, 48 or 168 hours) a forecast is issued at origin T and may target any
hour t in (T, T+h]. A feature for target hour t may therefore only use *target* history at lags >= h (so t-lag <= T).
Rolling statistics are computed on the target shifted by h. Covariates at the target time (weather, day-ahead load,
renewable output) are treated as *known-in-advance* inputs - in production these must be forecasts. Training on
actual values makes backtests optimistic; see README "Limitations".
"""
from __future__ import annotations

import holidays as hol
import numpy as np
import pandas as pd

SEQ_LEN = 48
WARMUP = 340
HORIZONS = (24, 48, 168)
PRICE_COVS = ["load", "temperature", "wind_speed", "solar_radiation", "cloud_cover", "wind_generation", "solar_generation",
              "hydro_generation", "thermal_generation", "nuclear_generation"]
LOAD_COVS = ["temperature", "wind_speed", "solar_radiation", "cloud_cover"]
TASK_TARGET = {"price": "price", "spike": "price", "load": "load"}


def lag_hours(h: int) -> list[int]:
    return sorted({l for l in (h, h + 1, h + 24, h + 48, 168, 336) if l >= h})


def candidate_covariates(task: str, df: pd.DataFrame, min_fill: float = 0.5) -> list[str]:
    pool = LOAD_COVS if task == "load" else PRICE_COVS
    return [c for c in pool if c in df and df[c].notna().mean() >= min_fill]


def seq_channels(task: str, df: pd.DataFrame) -> tuple[str, ...]:
    if task == "load":
        return tuple(c for c in ("load", "temperature") if c in df)
    return tuple(c for c in ("price", "load") if c in df)


def holiday_set(country: str | None, index: pd.DatetimeIndex):
    if not country:
        return None
    try:
        return hol.country_holidays(country, years=sorted(set(index.year) | {index.year.max() + 1}))
    except Exception:
        return None


def build_features(df: pd.DataFrame, task: str, horizon: int, covariates: list[str], country: str | None = None,
                   with_seq: bool = False, channels: tuple[str, ...] = ()) -> pd.DataFrame:
    """df: continuous hourly frame, may include future rows (target NaN). Index = UTC timestamps."""
    target = TASK_TARGET[task]
    y = df[target]
    f: dict[str, pd.Series] = {}
    for l in lag_hours(horizon):
        f[f"{target}_lag_{l}"] = y.shift(l)
    ys = y.shift(horizon)
    for w in (24, 168):
        r = ys.rolling(w, min_periods=max(6, w // 4))
        f[f"{target}_roll_mean_{w}"] = r.mean()
        f[f"{target}_roll_std_{w}"] = r.std()
    r24 = ys.rolling(24, min_periods=6)
    f[f"{target}_roll_min_24"], f[f"{target}_roll_max_24"] = r24.min(), r24.max()
    if task != "load" and "load" in df:
        f["load_lag_h"] = df["load"].shift(horizon)
        f["load_lag_168"] = df["load"].shift(max(horizon, 168))
        f["load_roll_mean_24"] = df["load"].shift(horizon).rolling(24, min_periods=6).mean()
    for c in covariates:
        f[c] = df[c]
    if "load" in covariates and "wind_generation" in covariates and "solar_generation" in covariates:
        f["residual_load"] = df["load"] - df["wind_generation"] - df["solar_generation"]
        f["renewable_share"] = (df["wind_generation"] + df["solar_generation"]) / df["load"].replace(0, np.nan)
    if "temperature" in covariates:
        f["hdd"] = (18 - df["temperature"]).clip(lower=0)
        f["cdd"] = (df["temperature"] - 22).clip(lower=0)
        f["temp_roll_24"] = df["temperature"].rolling(24, min_periods=6).mean()
    idx = df.index
    hs = holiday_set(country, idx)
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values
    f["hour"], f["dow"], f["month"] = pd.Series(hour, idx), pd.Series(dow, idx), pd.Series(idx.month.values, idx)
    f["is_weekend"] = pd.Series((dow >= 5).astype(int), idx)
    f["is_holiday"] = pd.Series([int(d in hs) if hs is not None else 0 for d in idx.date], idx)
    f["hour_sin"], f["hour_cos"] = pd.Series(np.sin(2 * np.pi * hour / 24), idx), pd.Series(np.cos(2 * np.pi * hour / 24), idx)
    f["dow_sin"], f["dow_cos"] = pd.Series(np.sin(2 * np.pi * dow / 7), idx), pd.Series(np.cos(2 * np.pi * dow / 7), idx)
    f["doy_sin"], f["doy_cos"] = pd.Series(np.sin(2 * np.pi * doy / 365.25), idx), pd.Series(np.cos(2 * np.pi * doy / 365.25), idx)
    if with_seq:
        for ch in channels:
            for k in range(SEQ_LEN):
                f[f"seq_{ch}_{k}"] = df[ch].shift(horizon + k)
    X = pd.concat(f, axis=1)
    X.columns = [str(c) for c in X.columns]
    return X.astype(float)


def climatology_fill(df: pd.DataFrame, future_index: pd.DatetimeIndex, cols: list[str], lookback_days: int = 730) -> pd.DataFrame:
    """Profile (month x hour x weekend) means from recent history - used ONLY when future covariates are not provided."""
    hist = df.iloc[-lookback_days * 24:]
    key = lambda ix: pd.MultiIndex.from_arrays([ix.month, ix.hour, (ix.dayofweek >= 5).astype(int)])
    out = pd.DataFrame(index=future_index, columns=cols, dtype=float)
    for c in cols:
        prof = hist[c].groupby(key(hist.index)).mean()
        vals = prof.reindex(key(future_index))
        out[c] = vals.values
        if out[c].isna().any():
            out[c] = out[c].fillna(hist[c].mean())
    return out
