"""Optional live-data adapters. Nothing here ever fabricates data: on any failure a clear error is raised/returned.

* Open-Meteo (no API key): historical archive + forecast weather.
* ENTSO-E Transparency Platform (free security token via ENTSOE_API_TOKEN): day-ahead prices (A44), actual load (A65),
  actual generation per type (A75).  Parsing is unit-tested against a fixture; live calls require network + token.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime

import httpx
import pandas as pd

from ..config import get_settings
from ..errors import AppError

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
ENTSOE_URL = "https://web-api.tp.entsoe.eu/api"
_WEATHER_MAP = {"temperature_2m": "temperature", "wind_speed_10m": "wind_speed", "shortwave_radiation": "solar_radiation",
                "cloud_cover": "cloud_cover"}
_PSR_GROUPS = {"B16": "solar_generation", "B18": "wind_generation", "B19": "wind_generation", "B10": "hydro_generation",
               "B11": "hydro_generation", "B12": "hydro_generation", "B14": "nuclear_generation", "B04": "thermal_generation",
               "B05": "thermal_generation", "B02": "thermal_generation", "B03": "thermal_generation", "B06": "thermal_generation"}


def fetch_open_meteo(lat: float, lon: float, start: datetime, end: datetime, forecast: bool = False) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(_WEATHER_MAP), "wind_speed_unit": "ms", "timezone": "UTC"}
    if forecast:
        params["forecast_days"] = 16
        url = OPEN_METEO_FORECAST
    else:
        params.update(start_date=start.date().isoformat(), end_date=end.date().isoformat())
        url = OPEN_METEO_ARCHIVE
    try:
        r = httpx.get(url, params=params, timeout=30)
        r.raise_for_status()
        h = r.json()["hourly"]
    except Exception as e:
        raise AppError(f"Open-Meteo request failed: {e}", 502, "source_unavailable") from e
    df = pd.DataFrame(h).rename(columns=_WEATHER_MAP)
    df["ts"] = pd.to_datetime(df.pop("time"))
    return df.set_index("ts").astype(float)


def _parse_entsoe(xml_text: str, kind: str) -> pd.DataFrame:
    """Parses an ENTSO-E GL_MarketDocument / Publication_MarketDocument into an hourly-mean frame."""
    root = ET.fromstring(xml_text)
    ns = {"n": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    q = (lambda t: f"n:{t}") if ns else (lambda t: t)
    if root.tag.endswith("Acknowledgement_MarketDocument"):
        reason = root.findtext(f".//{q('text')}", namespaces=ns) or "no data"
        raise AppError(f"ENTSO-E returned no data: {reason}", 404, "no_data")
    rows = []
    for ts_el in root.iter(f"{{{ns['n']}}}TimeSeries" if ns else "TimeSeries"):
        psr = ts_el.findtext(f".//{q('psrType')}", namespaces=ns)
        for per in ts_el.iter(f"{{{ns['n']}}}Period" if ns else "Period"):
            start = pd.Timestamp(per.findtext(f"{q('timeInterval')}/{q('start')}", namespaces=ns)).tz_convert("UTC").tz_localize(None)
            res = per.findtext(q("resolution"), namespaces=ns)
            step = {"PT60M": 60, "PT30M": 30, "PT15M": 15}.get(res)
            if step is None:
                continue
            for pt in per.iter(f"{{{ns['n']}}}Point" if ns else "Point"):
                pos = int(pt.findtext(q("position"), namespaces=ns))
                val = pt.findtext(q("price.amount"), namespaces=ns) or pt.findtext(q("quantity"), namespaces=ns)
                rows.append((start + pd.Timedelta(minutes=step * (pos - 1)), psr, float(val)))
    if not rows:
        raise AppError("ENTSO-E response contained no points", 404, "no_data")
    d = pd.DataFrame(rows, columns=["ts", "psr", "v"])
    if kind == "price":
        return d.groupby("ts")["v"].mean().resample("1h").mean().to_frame("price")
    if kind == "load":
        return d.groupby("ts")["v"].sum().resample("1h").mean().to_frame("load")
    d["col"] = d["psr"].map(_PSR_GROUPS)
    d = d.dropna(subset=["col"])
    out = d.groupby(["ts", "col"])["v"].sum().unstack("col")
    return out.resample("1h").mean()


def fetch_entsoe(domain: str, start: datetime, end: datetime, kinds=("price", "load", "generation")) -> pd.DataFrame:
    token = get_settings().entsoe_api_token
    if not token:
        raise AppError("ENTSOE_API_TOKEN is not configured. Request a free token from the ENTSO-E Transparency Platform "
                       "and set it in .env, or use CSV upload / demo data.", 400, "no_api_token")
    p0, p1 = start.strftime("%Y%m%d0000"), end.strftime("%Y%m%d0000")
    base = {"securityToken": token, "periodStart": p0, "periodEnd": p1}
    q = {"price": {"documentType": "A44", "in_Domain": domain, "out_Domain": domain},
         "load": {"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": domain},
         "generation": {"documentType": "A75", "processType": "A16", "in_Domain": domain}}
    frames = []
    for k in kinds:
        try:
            r = httpx.get(ENTSOE_URL, params={**base, **q[k]}, timeout=60)
            if r.status_code == 401:
                raise AppError("ENTSO-E rejected the token (401)", 401, "bad_api_token")
            r.raise_for_status()
            frames.append(_parse_entsoe(r.text, k))
        except AppError:
            if k == "price":
                raise
        except Exception as e:
            if k == "price":
                raise AppError(f"ENTSO-E request failed: {e}", 502, "source_unavailable") from e
    return pd.concat(frames, axis=1).sort_index()
