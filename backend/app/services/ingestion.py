"""Upload parsing, validation, unit conversion, timestamp alignment, imputation and data-quality reporting.

Conventions
-----------
* Internally every dataset is an hourly, continuous, tz-naive **UTC** index named ``ts``.
* Prices are stored in ``<currency>/MWh``; power in MW; temperature degC; wind speed m/s;
  solar radiation W/m2; cloud cover %.  No currency conversion is ever performed.
"""
from __future__ import annotations

import hashlib
import io
import re
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import insert, select, text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..errors import AppError
from ..orm import OBS_COLUMNS, Dataset, Observation

ALLOWED_EXT = {".csv", ".txt", ".xlsx"}
PRICE_UNITS = {  # factor -> <currency>/MWh
    "currency/MWh": 1.0, "EUR/MWh": 1.0, "USD/MWh": 1.0, "GBP/MWh": 1.0, "INR/MWh": 1.0, "PLN/MWh": 1.0,
    "currency/kWh": 1000.0, "EUR/kWh": 1000.0, "USD/kWh": 1000.0, "GBP/kWh": 1000.0, "INR/kWh": 1000.0,
    "cents/kWh": 10.0, "pence/kWh": 10.0, "paise/kWh": 10.0,
}
POWER_UNITS = {"kW": 0.001, "MW": 1.0, "GW": 1000.0, "kWh": 0.001, "MWh": 1.0, "GWh": 1000.0}
POWER_COLS = ["load", "wind_generation", "solar_generation", "hydro_generation", "thermal_generation", "nuclear_generation"]
VALID_RANGE = {"temperature": (-60, 60), "wind_speed": (0, 80), "solar_radiation": (0, 1500), "cloud_cover": (0, 100)}
IMPUTE_LIMIT = {"price": 3, "load": 6, "temperature": 12, "wind_speed": 12, "solar_radiation": 12, "cloud_cover": 12}

_TS_ALIASES = ["timestamp", "datetime", "date_time", "ts", "time", "datetime_utc", "utc_timestamp", "delivery_start",
               "mtu", "date", "period_start"]
_RULES: list[tuple[str, Any]] = [
    ("wind_speed", lambda n: "wind" in n and ("speed" in n or "ms" in n.split("_"))),
    ("solar_radiation", lambda n: "solar" in n and any(k in n for k in ("rad", "ghi", "irrad", "shortwave"))),
    ("wind_generation", lambda n: "wind" in n and any(k in n for k in ("gen", "mw", "prod", "output", "onshore", "offshore"))),
    ("solar_generation", lambda n: ("solar" in n or n.startswith("pv")) and any(k in n for k in ("gen", "mw", "prod", "pv", "output"))),
    ("hydro_generation", lambda n: "hydro" in n),
    ("nuclear_generation", lambda n: "nuclear" in n),
    ("thermal_generation", lambda n: any(k in n for k in ("thermal", "fossil", "coal", "gas_gen", "lignite"))),
    ("cloud_cover", lambda n: "cloud" in n),
    ("temperature", lambda n: "temp" in n),
    ("load", lambda n: any(k in n for k in ("load", "demand", "consumption")) and "forecast" not in n),
    ("price", lambda n: any(k in n for k in ("price", "mcp", "spot", "mcv_rate", "clearing"))),
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


# ------------------------------------------------------------------ reading
def read_upload(content: bytes, filename: str, decimal: str = ".") -> pd.DataFrame:
    s = get_settings()
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        raise AppError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXT)}", 415, "unsupported_file")
    if len(content) > s.max_upload_mb * 1024 * 1024:
        raise AppError(f"File larger than {s.max_upload_mb} MB limit", 413, "file_too_large")
    if len(content) == 0:
        raise AppError("Uploaded file is empty", 400, "empty_file")
    try:
        if ext == ".xlsx":
            if not content.startswith(b"PK"):
                raise AppError("File is not a valid .xlsx workbook", 400, "invalid_xlsx")
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl", nrows=s.max_upload_rows + 1)
        else:
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=enc,
                                     nrows=s.max_upload_rows + 1, decimal=decimal)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise AppError("Could not decode file as UTF-8 or Latin-1", 400, "bad_encoding")
    except AppError:
        raise
    except Exception as e:  # parser errors -> 400, never 500
        raise AppError(f"Could not parse file: {e}", 400, "parse_error") from e
    if len(df) > s.max_upload_rows:
        raise AppError(f"More than {s.max_upload_rows} rows; split the file", 413, "too_many_rows")
    if df.shape[1] > 200 or df.shape[1] < 2:
        raise AppError("File must have between 2 and 200 columns", 400, "bad_columns")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    """Heuristic column mapping: canonical name -> source column (or None)."""
    mapping: dict[str, str | None] = {"timestamp": None, "date": None, "hour": None}
    norm = {c: _norm(c) for c in df.columns}
    for alias in _TS_ALIASES:
        for c, n in norm.items():
            if n == alias:
                mapping["timestamp"] = c
                break
        if mapping["timestamp"]:
            break
    if not mapping["timestamp"]:  # partial name match, e.g. "timestamp_utc", "DateTime (CET)", "Time stamp"
        for c, n in norm.items():
            if any(k in n for k in ("timestamp", "time_stamp", "datetime", "date_time")):
                mapping["timestamp"] = c
                break
    if not mapping["timestamp"]:
        dates = [c for c, n in norm.items() if n in ("date", "delivery_date")]
        hours = [c for c, n in norm.items() if n in ("hour", "hr", "time_block", "period", "hour_ending")]
        if dates and hours:
            mapping["date"], mapping["hour"] = dates[0], hours[0]
    if not mapping["timestamp"] and not mapping["date"]:  # content-based fallback: first column that parses as datetimes
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                parsed = pd.to_datetime(df[c].head(200), errors="coerce", format="mixed")
                if parsed.notna().mean() > 0.9:
                    mapping["timestamp"] = c
                    break
    used = {v for v in mapping.values() if v}
    for canon, pred in _RULES:
        for c, n in norm.items():
            if c in used:
                continue
            if n == canon or pred(n):
                mapping[canon] = c
                used.add(c)
                break
        mapping.setdefault(canon, None)
    return mapping


# ------------------------------------------------------------------ standardise
def _parse_timestamps(raw: pd.DataFrame, mapping: dict, tz: str, dayfirst: bool, report: dict) -> pd.Series:
    if mapping.get("timestamp"):
        s = raw[mapping["timestamp"]]
    elif mapping.get("date") and mapping.get("hour"):
        d = pd.to_datetime(raw[mapping["date"]], errors="coerce", dayfirst=dayfirst, format="mixed")
        h = pd.to_numeric(raw[mapping["hour"]].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        if h.max() == 24 or (h.min() >= 1 and h.max() <= 24):
            h = h - 1  # hour-ending convention 1..24
            report["warnings"].append("Hour column looked like 1..24 (hour-ending); shifted to 0..23 start-of-hour.")
        s = d + pd.to_timedelta(h, unit="h")
    else:
        raise AppError("No timestamp column found. Map a 'timestamp' column (or 'date' + 'hour').", 400, "no_timestamp")
    if pd.api.types.is_datetime64_any_dtype(s):
        parsed = s
    else:
        s_str = s.astype(str)
        has_off = s_str.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).mean() > 0.5
        parsed = pd.to_datetime(s_str, errors="coerce", dayfirst=dayfirst, utc=has_off, format="mixed")
    if getattr(parsed.dt, "tz", None) is None:
        try:
            parsed = parsed.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
        except Exception as e:
            raise AppError(f"Invalid timezone '{tz}': {e}", 400, "bad_timezone") from e
        n_amb = int(parsed.isna().sum() - s.isna().sum())
        if n_amb > 0:
            report["warnings"].append(f"{n_amb} timestamps were ambiguous/invalid because of DST changes and were dropped.")
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def standardize(raw: pd.DataFrame, mapping: dict[str, str | None], tz: str = "UTC", price_unit: str = "currency/MWh",
                power_unit: str = "MW", dayfirst: bool = False) -> tuple[pd.DataFrame, dict]:
    if price_unit not in PRICE_UNITS:
        raise AppError(f"Unknown price unit '{price_unit}'. Options: {sorted(PRICE_UNITS)}", 400, "bad_unit")
    if power_unit not in POWER_UNITS:
        raise AppError(f"Unknown power unit '{power_unit}'. Options: {sorted(POWER_UNITS)}", 400, "bad_unit")
    for k, v in mapping.items():
        if v and v not in raw.columns:
            raise AppError(f"Mapped column '{v}' for '{k}' does not exist in the file", 400, "bad_mapping")
    report: dict[str, Any] = {"warnings": [], "actions": [], "rows_raw": int(len(raw)), "mapping": {k: v for k, v in mapping.items() if v}}
    ts = _parse_timestamps(raw, mapping, tz, dayfirst, report)
    report["invalid_timestamps"] = int(ts.isna().sum())

    data = pd.DataFrame({"ts": ts})
    coerced, out_of_range = {}, {}
    for col in OBS_COLUMNS:
        src = mapping.get(col)
        if not src:
            continue
        ser = raw[src]
        num = pd.to_numeric(ser, errors="coerce")
        coerced[col] = int((num.isna() & ser.notna()).sum())
        data[col] = num.astype(float).values
    if "price" not in data.columns and "load" not in data.columns:
        raise AppError("Need at least a 'price' or 'load' column to build a dataset.", 400, "no_target")
    data = data.dropna(subset=["ts"])
    if data.empty:
        raise AppError("No valid timestamps could be parsed", 400, "no_valid_rows")
    report["non_numeric_coerced"] = {k: v for k, v in coerced.items() if v}

    dups = int(data["ts"].duplicated().sum())
    report["duplicates_merged"] = dups
    if dups:
        report["actions"].append(f"{dups} duplicate timestamps averaged.")
    data = data.groupby("ts", sort=True).mean(numeric_only=True)
    data.index.name = "ts"

    step_min = float(data.index.to_series().diff().dropna().dt.total_seconds().median() / 60) if len(data) > 1 else 60.0
    report["inferred_step_minutes"] = step_min
    if step_min > 61:
        raise AppError(f"Data is coarser than hourly (median step {step_min:.0f} min). Hourly forecasting needs hourly or finer data.",
                       400, "too_coarse")
    interval_h = max(step_min / 60.0, 1 / 60)

    # unit conversion
    if "price" in data:
        data["price"] = data["price"] * PRICE_UNITS[price_unit]
        if PRICE_UNITS[price_unit] != 1.0:
            report["actions"].append(f"Price converted from {price_unit} to currency/MWh (x{PRICE_UNITS[price_unit]:g}).")
    for c in POWER_COLS:
        if c in data:
            if power_unit.endswith("Wh"):
                data[c] = data[c] / interval_h  # energy per interval -> average power
            data[c] = data[c] * POWER_UNITS[power_unit]
    if power_unit != "MW":
        report["actions"].append(f"Power columns converted from {power_unit} to MW.")

    # plausibility
    for c, (lo, hi) in VALID_RANGE.items():
        if c in data:
            bad = (data[c] < lo) | (data[c] > hi)
            out_of_range[c] = int(bad.sum())
            data.loc[bad, c] = np.nan
    for c in POWER_COLS:
        if c in data:
            bad = data[c] < 0
            out_of_range[c] = int(bad.sum())
            data.loc[bad, c] = np.nan
    report["out_of_range_set_to_nan"] = {k: v for k, v in out_of_range.items() if v}

    # hourly alignment
    full = pd.date_range(data.index.min().floor("h"), data.index.max().floor("h"), freq="1h")
    hourly = data.resample("1h").mean().reindex(full)
    hourly.index.name = "ts"
    report["rows_hourly"] = int(len(hourly))
    if step_min < 59:
        report["actions"].append(f"Sub-hourly data ({step_min:.0f} min) aggregated to hourly means.")

    # missing values
    miss_before = hourly.isna().mean().mul(100).round(2).to_dict()
    imputed = {}
    for c in hourly.columns:
        before = int(hourly[c].isna().sum())
        lim = IMPUTE_LIMIT.get(c, 6)
        na = hourly[c].isna()
        run_id = (na != na.shift()).cumsum()
        run_len = na.groupby(run_id).transform("sum")
        too_long = na & (run_len > lim)  # gaps longer than the limit are never (even partly) filled
        hourly[c] = hourly[c].interpolate(method="time", limit_area="inside").where(~too_long)
        imputed[c] = before - int(hourly[c].isna().sum())
    miss_after = hourly.isna().mean().mul(100).round(2).to_dict()
    report["missing_pct_before"], report["missing_pct_after"] = miss_before, miss_after
    report["imputed_values"] = {k: v for k, v in imputed.items() if v}
    if report["imputed_values"]:
        report["actions"].append("Short gaps linearly interpolated in time (limits: price 3h, load 6h, weather 12h). Longer gaps stay missing.")

    # gap + anomaly stats
    target = "price" if "price" in hourly else "load"
    miss = hourly[target].isna().values.astype(int)
    runs, cur = [], 0
    for m in miss:
        cur = cur + 1 if m else 0
        if cur == 1:
            runs.append(0)
        if m:
            runs[-1] = cur
    report["gaps"] = {"count": len(runs), "longest_hours": int(max(runs)) if runs else 0,
                      "gaps_over_24h": int(sum(r > 24 for r in runs))}
    if "price" in hourly:
        p = hourly["price"].dropna()
        report["negative_price_hours"] = int((p < 0).sum())
        if len(p) > 24:
            q1, q3 = p.quantile([0.25, 0.75])
            iqr = q3 - q1
            report["price_iqr_outliers"] = int(((p < q1 - 3 * iqr) | (p > q3 + 3 * iqr)).sum())
            runs_same = (p.diff() == 0).astype(int).groupby((p.diff() != 0).cumsum()).sum()
            report["flat_price_runs_over_24h"] = int((runs_same >= 24).sum())
            if report["flat_price_runs_over_24h"]:
                report["warnings"].append("Price is constant for 24h+ in places - possible stale/forward-filled feed.")
        if report["negative_price_hours"]:
            report["warnings"].append("Negative prices present (valid in many markets). MAPE is not reported for such data.")
    report["start"], report["end"] = hourly.index.min().isoformat(), hourly.index.max().isoformat()
    report["coverage_pct"] = round(float(100 - hourly[target].isna().mean() * 100), 2)
    report["columns"] = list(hourly.columns)
    n_target = int(hourly[target].notna().sum())
    report["usable_for"] = {
        "price_forecast": "price" in hourly and int(hourly["price"].notna().sum()) >= 24 * 60,
        "demand_forecast": "load" in hourly and int(hourly["load"].notna().sum()) >= 24 * 60,
    }
    if n_target < 24 * 60:
        report["warnings"].append("Fewer than 60 days of target data: models cannot be trained reliably (minimum 1,440 hourly rows).")
    if len(hourly) < 24 * 365:
        report["warnings"].append("Less than one year of data: annual seasonality cannot be learned; 7-day forecasts are less reliable.")
    score = 100.0 - min(40, 100 - report["coverage_pct"]) - min(20, report["invalid_timestamps"] / max(1, len(raw)) * 100) \
        - 10 * (report["gaps"]["gaps_over_24h"] > 0) - 5 * bool(report.get("flat_price_runs_over_24h"))
    report["quality_score"] = round(max(0.0, score), 1)
    return hourly, report


def hash_frame(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes() + ",".join(df.columns).encode()).hexdigest()


# ------------------------------------------------------------------ persistence
def save_dataset(db: Session, name: str, market_id: str, df: pd.DataFrame, quality: dict, source: str,
                 is_demo: bool, units: dict | None = None) -> Dataset:
    ds = Dataset(name=name, market_id=market_id, source=source, is_demo=is_demo, start_ts=df.index.min().to_pydatetime(),
                 end_ts=df.index.max().to_pydatetime(), n_rows=int(len(df)), columns=list(df.columns),
                 units=units or {}, quality=quality, content_hash=hash_frame(df))
    db.add(ds)
    db.flush()
    recs = df.reset_index().astype(object).where(df.reset_index().notna(), None)
    recs["ts"] = pd.to_datetime(recs["ts"]).dt.to_pydatetime()
    rows = recs.to_dict("records")
    for r in rows:
        r["dataset_id"] = ds.id
    for i in range(0, len(rows), 5000):
        db.execute(insert(Observation), rows[i:i + 5000])
    db.commit()
    return ds


def load_dataset_df(db: Session, dataset_id: int, columns: list[str] | None = None) -> pd.DataFrame:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise AppError("Dataset not found", 404, "not_found")
    cols = [c for c in (columns or ds.columns) if c in OBS_COLUMNS]
    q = text(f"SELECT ts, {', '.join(cols)} FROM observations WHERE dataset_id = :d ORDER BY ts")
    df = pd.read_sql_query(q, db.connection(), params={"d": dataset_id}, parse_dates=["ts"])
    df = df.set_index("ts")
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    df.index.name = "ts"
    return df.astype(float)
