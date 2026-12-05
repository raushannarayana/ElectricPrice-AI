import io

import numpy as np
import pandas as pd
import pytest

from app.errors import AppError
from app.services import ingestion as ing


def _csv(df, **kw):
    return df.to_csv(index=False, **kw).encode()


def _frame(n=24 * 10, start="2024-01-01"):
    idx = pd.date_range(start, periods=n, freq="1h")
    return pd.DataFrame({"Timestamp": idx.astype(str), "Price (EUR/kWh)": np.linspace(0.05, 0.15, n), "Actual Load [kW]": np.full(n, 50_000_000.0),
                         "Temp C": np.linspace(0, 10, n)})


def test_mapping_and_unit_conversion():
    raw = ing.read_upload(_csv(_frame()), "a.csv")
    m = ing.detect_mapping(raw)
    assert m["timestamp"] == "Timestamp" and m["price"] == "Price (EUR/kWh)" and m["load"] == "Actual Load [kW]" and m["temperature"] == "Temp C"
    h, q = ing.standardize(raw, m, "UTC", "EUR/kWh", "kW")
    assert h["price"].iloc[0] == pytest.approx(50.0)  # 0.05 EUR/kWh -> 50 EUR/MWh
    assert h["load"].iloc[0] == pytest.approx(50_000.0)  # kW -> MW
    assert any("converted" in a for a in q["actions"])


def test_missing_values_and_gaps_reported():
    df = _frame()
    df.loc[10:12, "Price (EUR/kWh)"] = np.nan        # short gap -> interpolated
    df = df.drop(index=range(100, 140))              # 40h hole -> stays missing
    raw = ing.read_upload(_csv(df), "a.csv")
    h, q = ing.standardize(raw, ing.detect_mapping(raw), "UTC", "EUR/kWh", "kW")
    assert q["imputed_values"]["price"] == 3
    assert q["gaps"]["longest_hours"] >= 40 and q["gaps"]["gaps_over_24h"] == 1
    assert h["price"].iloc[105:135].isna().all()
    assert len(h) == 24 * 10  # continuous hourly index restored


def test_dst_localisation_and_utc_conversion():
    idx = pd.date_range("2024-03-30 22:00", periods=8, freq="1h")  # spring-forward night in Europe/Berlin
    raw = pd.DataFrame({"time": idx.astype(str), "price": range(8)})
    h, q = ing.standardize(raw, ing.detect_mapping(raw), "Europe/Berlin")
    assert h.index[0] == pd.Timestamp("2024-03-30 21:00")  # CET = UTC+1
    assert h.index.is_monotonic_increasing


def test_subhourly_is_aggregated_and_coarse_rejected():
    idx = pd.date_range("2024-01-01", periods=96 * 3, freq="15min")
    raw = pd.DataFrame({"timestamp": idx.astype(str), "price": np.arange(len(idx), dtype=float)})
    h, q = ing.standardize(raw, ing.detect_mapping(raw), "UTC")
    assert len(h) == 72 and q["inferred_step_minutes"] == 15
    daily = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=30, freq="D").astype(str), "price": range(30)})
    with pytest.raises(AppError) as e:
        ing.standardize(daily, ing.detect_mapping(daily), "UTC")
    assert e.value.code == "too_coarse"


def test_upload_validation():
    with pytest.raises(AppError) as e:
        ing.read_upload(b"x", "evil.exe")
    assert e.value.status == 415
    with pytest.raises(AppError):
        ing.read_upload(b"", "a.csv")
    with pytest.raises(AppError) as e:
        ing.read_upload(b"not a zip", "a.xlsx")
    assert e.value.code == "invalid_xlsx"
    raw = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    with pytest.raises(AppError):
        ing.standardize(raw, ing.detect_mapping(raw), "UTC")


def test_excel_roundtrip():
    buf = io.BytesIO()
    _frame().to_excel(buf, index=False)
    raw = ing.read_upload(buf.getvalue(), "a.xlsx")
    assert ing.detect_mapping(raw)["price"]


def test_out_of_range_values_nulled():
    df = _frame()
    df.loc[5, "Temp C"] = 999
    raw = ing.read_upload(_csv(df), "a.csv")
    h, q = ing.standardize(raw, ing.detect_mapping(raw), "UTC", "EUR/kWh", "kW")
    assert q["out_of_range_set_to_nan"]["temperature"] == 1


@pytest.mark.parametrize("header", ["timestamp_utc", "DateTime (CET)", "Time stamp", "when"])
def test_timestamp_column_detection_variants(header):
    idx = pd.date_range("2024-01-01", periods=48, freq="1h")
    raw = pd.DataFrame({header: idx.astype(str), "price": np.arange(48.0)})
    assert ing.detect_mapping(raw)["timestamp"] == header
