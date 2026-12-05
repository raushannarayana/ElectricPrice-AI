"""Anomaly detection (Isolation Forest + robust statistical z-score), change-points and volatility regimes.

NOTE: detection is *retrospective* (centered rolling windows use neighbouring hours). It is meant for historical
analysis and data-quality review, not as a real-time alarm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect(df: pd.DataFrame, contamination: float = 0.01, z_threshold: float = 4.0, seed: int = 42, target: str = "price") -> dict:
    if target not in df or df[target].notna().sum() < 24 * 14:
        raise ValueError(f"Need at least 14 days of '{target}' data for anomaly detection")
    p = df[target]
    med = p.rolling(49, center=True, min_periods=12).median()
    resid = p - med
    mad = resid.abs().rolling(24 * 14, center=True, min_periods=48).median() * 1.4826
    z = resid / mad.replace(0, np.nan)
    feats = pd.DataFrame({"value": p, "resid": resid, "z": z.clip(-50, 50),
                          "hour_sin": np.sin(2 * np.pi * df.index.hour / 24), "hour_cos": np.cos(2 * np.pi * df.index.hour / 24),
                          "dow": df.index.dayofweek}, index=df.index)
    if "load" in df and target != "load":
        feats["load_resid"] = df["load"] - df["load"].rolling(49, center=True, min_periods=12).median()
    ok = feats.notna().all(axis=1) | feats.drop(columns=[c for c in ("load_resid",) if c in feats]).notna().all(axis=1)
    Xf = feats[ok].fillna(feats.median())
    Xs = StandardScaler().fit_transform(Xf)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed, n_jobs=-1).fit(Xs)
    score = pd.Series(-iso.decision_function(Xs), index=Xf.index)
    iso_flag = pd.Series(iso.predict(Xs) == -1, index=Xf.index)
    stat_flag = (z.abs() > z_threshold).reindex(Xf.index).fillna(False)
    flag = iso_flag | stat_flag
    rows = []
    for t in Xf.index[flag.to_numpy()]:
        both = bool(iso_flag[t] and stat_flag[t])
        zt = float(z.get(t, np.nan)) if not np.isnan(z.get(t, np.nan)) else 0.0
        kind = "negative" if p[t] < 0 else ("spike" if resid[t] > 0 else "drop")
        sev = "high" if abs(zt) >= 2 * z_threshold or (both and abs(zt) >= 1.5 * z_threshold) else ("medium" if both else "low")
        rows.append({"ts": t.isoformat(), "method": "both" if both else ("isolation_forest" if iso_flag[t] else "robust_zscore"),
                     "kind": kind, "value": float(p[t]), "expected": float(med[t]), "z": zt, "score": float(score[t]), "severity": sev})
    # group consecutive flagged hours into episodes
    episodes, cur = [], None
    for r in rows:
        t = pd.Timestamp(r["ts"])
        if cur and t - cur["_last"] <= pd.Timedelta(hours=1):
            cur["end"], cur["_last"], cur["hours"] = r["ts"], t, cur["hours"] + 1
            if abs(r["value"] - r["expected"]) > abs(cur["peak_value"] - cur["peak_expected"]):
                cur["peak_value"], cur["peak_expected"], cur["peak_ts"] = r["value"], r["expected"], r["ts"]
            cur["severity"] = max(cur["severity"], r["severity"], key=["low", "medium", "high"].index)
        else:
            if cur:
                episodes.append(cur)
            cur = {"start": r["ts"], "end": r["ts"], "_last": t, "hours": 1, "peak_ts": r["ts"], "peak_value": r["value"],
                   "peak_expected": r["expected"], "kind": r["kind"], "severity": r["severity"]}
    if cur:
        episodes.append(cur)
    for e in episodes:
        e.pop("_last")
    summary = {"n_hours_flagged": len(rows), "n_episodes": len(episodes), "pct_hours": 100 * len(rows) / max(1, len(p.dropna())),
               "by_kind": pd.Series([r["kind"] for r in rows]).value_counts().to_dict() if rows else {},
               "by_method": pd.Series([r["method"] for r in rows]).value_counts().to_dict() if rows else {},
               "by_severity": pd.Series([r["severity"] for r in rows]).value_counts().to_dict() if rows else {}}
    return {"events": rows, "episodes": sorted(episodes, key=lambda e: -abs(e["peak_value"] - e["peak_expected"])), "summary": summary,
            "params": {"contamination": contamination, "z_threshold": z_threshold, "seed": seed},
            "series": {"ts": [t.isoformat() for t in p.index], "value": [None if np.isnan(v) else round(float(v), 2) for v in p],
                       "expected": [None if np.isnan(v) else round(float(v), 2) for v in med]},
            "method_note": "Retrospective detection: Isolation Forest on price, deviation from a 49h rolling median, robust z-score, "
                           "calendar and load residual features; plus |robust z| above threshold. Flags are statistical outliers, not proof of "
                           "faults or manipulation."}


def change_points(daily: pd.Series, max_cp: int = 6, min_size: int = 14) -> list[int]:
    """Binary segmentation on mean shifts with a BIC-style penalty. Returns positional split indices."""
    y = daily.dropna().to_numpy(float)
    n = len(y)
    if n < 2 * min_size:
        return []
    sigma2 = (np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) * 1.4826) ** 2 / 2
    pen = 3 * max(sigma2, 1e-9) * np.log(n)
    cps: list[int] = []

    def best_split(lo, hi):
        seg = y[lo:hi]
        cs, cs2 = np.cumsum(seg), np.cumsum(seg ** 2)
        tot = cs2[-1] - cs[-1] ** 2 / len(seg)
        best, bi = 0.0, None
        for k in range(min_size, len(seg) - min_size):
            l = cs2[k - 1] - cs[k - 1] ** 2 / k
            r = (cs2[-1] - cs2[k - 1]) - (cs[-1] - cs[k - 1]) ** 2 / (len(seg) - k)
            g = tot - l - r
            if g > best:
                best, bi = g, k
        return best, (lo + bi) if bi is not None else None

    segs = [(0, n)]
    while len(cps) < max_cp and segs:
        cand = [(best_split(a, b), (a, b)) for a, b in segs]
        (g, k), (a, b) = max(cand, key=lambda c: c[0][0])
        if k is None or g < pen:
            break
        cps.append(k)
        segs.remove((a, b))
        segs += [(a, k), (k, b)]
    return sorted(cps)


def regimes(df: pd.DataFrame, target: str = "price") -> dict:
    s = df[target].dropna()
    daily = s.resample("1D").mean().dropna()
    vol = s.resample("1D").std().rolling(7, min_periods=3).mean()
    q1, q2 = np.nanquantile(vol, [1 / 3, 2 / 3]) if vol.notna().sum() > 10 else (np.nan, np.nan)
    label = pd.Series(np.where(vol <= q1, "low", np.where(vol <= q2, "normal", "high")), index=vol.index).where(vol.notna())
    cps = change_points(daily)
    dates = daily.index
    bounds = [0, *cps, len(daily)]
    shifts = [{"date": dates[c].date().isoformat(), "mean_before": float(daily.iloc[bounds[i]:c].mean()),
               "mean_after": float(daily.iloc[c:bounds[i + 2]].mean())} for i, c in enumerate(cps)]
    for sh in shifts:
        sh["change_pct"] = 100 * (sh["mean_after"] - sh["mean_before"]) / abs(sh["mean_before"]) if sh["mean_before"] else None
    return {"daily": {"date": [d.date().isoformat() for d in dates], "mean": np.round(daily.values, 2).tolist(),
                      "vol7": [None if np.isnan(v) else round(float(v), 2) for v in vol.reindex(dates)],
                      "regime": [None if pd.isna(v) else v for v in label.reindex(dates)]},
            "change_points": shifts, "volatility_cutoffs": {"low_normal": None if np.isnan(q1) else float(q1),
                                                              "normal_high": None if np.isnan(q2) else float(q2)},
            "note": "Mean-shift change-points (binary segmentation) and volatility terciles are descriptive, retrospective labels."}
