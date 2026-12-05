from __future__ import annotations

import numpy as np


def smape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    den = np.abs(y) + np.abs(yhat)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den == 0, 0.0, 2 * np.abs(y - yhat) / den)
    return float(100 * np.mean(r))


def regression_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if len(y) == 0:
        return {"n": 0}
    err = y - yhat
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "bias": float(np.mean(yhat - y)), "smape": smape(y, yhat)}
    # MAPE only where mathematically meaningful: no zero/near-zero or sign-changing actuals
    near_zero = float(np.mean(np.abs(y) < 1.0))
    if near_zero == 0 and (y > 0).all():
        out["mape"] = float(100 * np.mean(np.abs(err) / np.abs(y)))
        out["mape_note"] = None
    else:
        out["mape"] = None
        out["mape_note"] = "Not reported: actuals contain zero/near-zero/negative values, so MAPE is undefined or misleading."
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out["r2"] = float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else None
    return out


def interval_coverage(y, lo, hi) -> float | None:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    m = ~(np.isnan(y) | np.isnan(lo) | np.isnan(hi))
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))) if m.any() else None


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between a reference and a recent sample."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) < 50 or len(a) < 20 or np.nanstd(e) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))
