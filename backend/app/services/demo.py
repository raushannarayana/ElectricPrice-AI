"""Synthetic DEMO data generator.

!!! Everything produced here is SIMULATED. It is not real market data and must always be labelled
!!! as demo data in the UI, reports and API responses. It exists only so the platform can be exercised
!!! end-to-end without network access or credentials.
"""
from __future__ import annotations

import holidays as hol
import numpy as np
import pandas as pd

DEMO_LABEL = "DEMO - synthetic data (not real market data)"


def generate_demo(days: int = 730, seed: int = 7, end: pd.Timestamp | None = None, country: str = "DE") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = (end or pd.Timestamp.now("UTC").tz_localize(None).floor("D")) - pd.Timedelta(hours=1)
    idx = pd.date_range(end=end, periods=days * 24, freq="1h", name="ts")
    n = len(idx)
    doy, hour, dow = idx.dayofyear.values, idx.hour.values, idx.dayofweek.values

    def ar1(phi, sigma):
        e = rng.normal(0, sigma, n)
        out = np.zeros(n)
        for i in range(1, n):
            out[i] = phi * out[i - 1] + e[i]
        return out

    temp = 10 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25) + 3.5 * np.sin(2 * np.pi * (hour - 9) / 24) + ar1(0.985, 0.6)
    cloud = np.clip(55 + 25 * ar1(0.97, 0.35) + 10 * np.cos(2 * np.pi * doy / 365.25), 0, 100)
    decl = 23.44 * np.sin(2 * np.pi * (doy - 81) / 365)
    elev = np.sin(np.radians(51)) * np.sin(np.radians(decl)) + np.cos(np.radians(51)) * np.cos(np.radians(decl)) * np.cos(np.radians(15 * (hour - 12)))
    rad = np.clip(1000 * elev, 0, None) * (1 - 0.72 * (cloud / 100) ** 1.5)
    wind = np.clip(6.2 + 1.8 * np.cos(2 * np.pi * doy / 365.25) + 2.6 * ar1(0.96, 0.55), 0, 30)
    wind_gen = 60000 * np.clip((wind - 3) / 9, 0, 1) ** 3 * (wind < 25)
    solar_gen = 58000 * (rad / 1000) * 0.82
    de_hol = hol.country_holidays(country, years=sorted(set(idx.year)))
    is_hol = np.array([d in de_hol for d in idx.date])
    daily = 1 + 0.17 * np.sin(2 * np.pi * (hour - 9) / 24) + 0.08 * np.sin(4 * np.pi * (hour - 6) / 24)
    weekly = np.where(dow >= 5, 0.90, 1.0) * np.where(is_hol, 0.92, 1.0)
    season = 1 + 0.07 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    temp_eff = 1 + 0.012 * np.clip(16 - temp, 0, None) + 0.008 * np.clip(temp - 24, 0, None)
    load = 52000 * daily * weekly * season * temp_eff * (1 + ar1(0.9, 0.006))
    gas = np.clip(55 + np.cumsum(rng.normal(0, 0.9, n)) * 0.6 + 12 * np.sin(2 * np.pi * (doy - 20) / 365.25), 20, 220)
    resid = load - wind_gen - solar_gen
    rn = np.clip((resid - np.percentile(resid, 1)) / (np.percentile(resid, 99) - np.percentile(resid, 1)), 0, 1.2)
    price = gas * (0.75 + 1.5 * rn ** 2) + rng.normal(0, 7, n) + 0.4 * ar1(0.9, 4)
    spike = (rng.random(n) < 0.012 * (rn > 0.6)) | (rng.random(n) < 0.0006)
    price = price + spike * rng.exponential(140, n)
    surplus = (rn < 0.12) & (rng.random(n) < 0.35)
    price = np.where(surplus, price - rng.gamma(2.0, 18, n), price)
    price = np.clip(price, -500, 3000)

    df = pd.DataFrame({"price": price, "load": load, "temperature": temp, "wind_speed": wind, "solar_radiation": rad,
                       "cloud_cover": cloud, "wind_generation": wind_gen, "solar_generation": solar_gen}, index=idx)
    return df.round(3)
