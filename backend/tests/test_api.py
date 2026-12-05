import io

import pandas as pd
import pytest

from app.services.demo import generate_demo


def test_health_and_markets(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and "algorithms" in h
    assert any(m["id"] == "DE_LU" for m in client.get("/api/markets").json())


def test_upload_flow_and_errors(client):
    df = generate_demo(days=40, seed=4).reset_index().rename(columns={"ts": "timestamp"})
    ok = client.post("/api/datasets/upload", files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")},
                     data={"name": "my data", "market_id": "DE_LU", "timezone": "UTC"})
    assert ok.status_code == 201 and ok.json()["is_demo"] is False and ok.json()["quality"]["quality_score"] > 90
    ins = client.post("/api/datasets/inspect", files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")}).json()
    assert ins["detected_mapping"]["price"] == "price"
    assert client.post("/api/datasets/upload", files={"file": ("x.exe", b"abc", "application/octet-stream")}).status_code == 415
    assert client.post("/api/datasets/upload", files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")}).status_code == 400
    bad = client.post("/api/datasets/upload", files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")}, data={"mapping": "{not json"})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "bad_mapping"
    assert client.delete(f"/api/datasets/{ok.json()['id']}").status_code == 204


def test_fetch_requires_token_and_never_fabricates(client):
    r = client.post("/api/datasets/fetch", json={"market_id": "DE_LU", "start": "2024-01-01T00:00:00", "end": "2024-02-01T00:00:00"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "no_api_token"
    r = client.post("/api/datasets/fetch", json={"market_id": "IN_IEX", "start": "2024-01-01T00:00:00", "end": "2024-02-01T00:00:00"})
    assert r.json()["error"]["code"] == "no_adapter"


def test_demo_data_is_labelled(client):
    ds = client.post("/api/datasets/demo", json={"days": 90}).json()
    assert ds["is_demo"] is True and ds["source"] == "demo_synthetic" and "DEMO" in ds["name"]
    assert client.get(f"/api/datasets/{ds['id']}/export.csv").headers["content-disposition"].endswith('_DEMO.csv"')


def test_forecast_without_model_is_409(client):
    ds = client.post("/api/datasets/demo", json={"days": 90}).json()
    r = client.get(f"/api/forecasts?dataset_id={ds['id']}&task=price&horizon=24")
    assert r.status_code == 409 and r.json()["error"]["code"] == "no_model"


def test_validation_errors_are_structured(client):
    r = client.post("/api/training/jobs", json={"dataset_id": 1, "task": "price", "horizons": [13]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert client.get("/api/datasets/99999").status_code == 404


def test_forecast_models_and_intervals(client, trained):
    f = client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=24").json()
    assert len(f["points"]) == 24 and f["is_demo"] is True
    assert all(p["lo"] <= p["yhat"] <= p["hi"] for p in f["points"])
    assert f["confidence"]["level"] in ("low", "medium", "high") and f["model"]["version"]
    assert pd.Timestamp(f["points"][0]["ts"]) == pd.Timestamp(f["origin"]) + pd.Timedelta(hours=1)
    # 48h/168h are refused because no such model bucket was trained (no silent claims)
    assert client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=48").status_code == 409
    # shorter horizon is served by the 24h bucket
    assert len(client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=12").json()["points"]) == 12


def test_backtest_marks_actuals(client, trained):
    f = client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=24").json()
    origin = f["history"][-60]["ts"]
    b = client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=24&origin={origin}").json()
    assert b["backtest"] and b["points"][0]["actual"] is not None
    assert client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=24&origin=2099-01-01T00:00:00").status_code == 422


def test_model_registry_and_metrics(client, trained):
    cmp_ = client.get(f"/api/models/compare?dataset_id={trained}&task=price&horizon=24").json()
    assert len(cmp_["candidates"]) == 2 and sum(c["is_best"] for c in cmp_["candidates"]) == 1
    best = next(c for c in cmp_["candidates"] if c["is_best"])
    assert best["metrics"]["cv"]["mae_mean"] == min(c["metrics"]["cv"]["mae_mean"] for c in cmp_["candidates"])  # selected on validation
    assert {"mae", "rmse", "smape", "r2"} <= set(best["metrics"]["test"]) and set(cmp_["baselines"]) >= {"persistence"}
    detail = client.get(f"/api/models/{best['id']}").json()
    assert detail["diagnostics"]["residual"]["hist_counts"] and detail["data_hash"]


def test_scenario_sensitivity_spike(client, trained):
    s = client.post("/api/scenarios", json={"dataset_id": trained, "task": "price", "horizon": 24, "overrides": {"load_pct": 10}}).json()
    assert s["summary"]["mean_delta"] != 0 and "not proven causal" in s["disclaimer"]
    zero = client.post("/api/scenarios", json={"dataset_id": trained, "task": "price", "horizon": 24, "overrides": {}}).json()
    assert zero["summary"]["mean_delta"] == pytest.approx(0, abs=1e-9)
    assert client.get(f"/api/forecasts/spike-risk?dataset_id={trained}&horizon=24").json()["points"]
    assert client.post("/api/sensitivity", json={"dataset_id": trained}).json()["drivers"]


def test_explain_anomaly_intelligence_drift(client, trained):
    g = client.get(f"/api/explain/global?dataset_id={trained}&task=price&horizon=24").json()
    assert g["features"] and "causal" in g["summary"]
    f = client.get(f"/api/forecasts?dataset_id={trained}&task=price&horizon=24").json()
    loc = client.get(f"/api/explain/local?dataset_id={trained}&ts={f['points'][5]['ts']}&task=price&horizon=24").json()
    assert loc["contributions"] and abs(loc["prediction"] - f["points"][5]["yhat"]) < 1e-6 * max(1, abs(loc["prediction"])) + 1e-3
    a = client.post("/api/anomalies/detect", json={"dataset_id": trained, "contamination": 0.01}).json()
    assert a["summary"]["n_hours_flagged"] > 0 and client.get(f"/api/anomalies?dataset_id={trained}").json()
    assert client.get(f"/api/intelligence?dataset_id={trained}").json()["heatmap"]["z"]
    mid = f["model"]["id"]
    d = client.get(f"/api/models/{mid}/drift").json()
    assert d["feature_drift"] and "recommendation" in d


def test_report_pdf_and_csv(client, trained):
    r = client.post("/api/reports", json={"dataset_id": trained, "task": "price", "horizon": 24}).json()
    pdf = client.get(f"/api/reports/{r['id']}/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    csv = pd.read_csv(io.StringIO(client.get(f"/api/reports/{r['id']}/csv").text))
    assert len(csv) == 24 and {"forecast", "lower", "upper", "model_version", "horizon_hours", "holdout_mae"} <= set(csv.columns)
    assert (csv["data_label"] == "DEMO_SYNTHETIC").all()


def test_settings_roundtrip(client):
    assert client.put("/api/settings", json={"theme": "dark", "default_horizon": 48}).json()["theme"] == "dark"
    assert client.get("/api/settings").json()["default_horizon"] == 48
    assert client.put("/api/settings", json={"anomaly_contamination": 5}).status_code == 422


def test_api_key_enforced(client, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "api_key", "secret")
    assert client.get("/api/markets").status_code == 401
    assert client.get("/api/markets", headers={"X-API-Key": "secret"}).status_code == 200
