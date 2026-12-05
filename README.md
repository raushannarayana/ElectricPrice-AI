# ElectricPrice AI - Intelligent Electricity Price Prediction & Market Intelligence

An end-to-end, working platform: data ingestion + quality checks -> leakage-safe feature engineering -> baselines and
ML models with time-series cross-validation -> model registry -> forecasts with prediction intervals -> anomaly / regime /
spike analysis -> SHAP explanations -> what-if scenarios -> PDF/CSV reports, behind a FastAPI backend and a React dashboard.

> **Data honesty.** The bundled demo dataset is **synthetic** (simulated). It is labelled `DEMO` in the database, API
> (`is_demo`), UI banner, exports and reports. No real prices, loads or "live" values are ever fabricated. For real use, upload
> CSV/Excel or configure the ENTSO-E adapter. All accuracy numbers in this repo come from synthetic data and say nothing about real markets.

## Contents
1. [Quick start (Windows PowerShell)](#quick-start-windows-powershell) 2. [Docker](#docker) 3. [Data sources](#data-sources-and-target-market)
4. [Architecture](#architecture) 5. [ML design](#ml-design) 6. [Pages](#dashboard-pages) 7. [API](#api) 8. [Tests](#tests)
9. [Verification status & limitations](#verification-status-and-limitations)

## Quick start (Windows PowerShell)
Requires Python 3.10-3.12 (3.12 recommended). Node.js 20+ is only needed to rebuild or develop the frontend (a prebuilt `frontend/dist` is included).

```powershell
# 0) allow scripts for this session only
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
cd path\to\electricprice-ai

# 1) one-time setup: venv, dependencies, .env, frontend build
.\scripts\windows\setup.ps1

# 2) create the SYNTHETIC demo dataset and train price / demand / spike models (~2-4 min on a laptop)
.\scripts\windows\train.ps1

# 3a) run EVERYTHING on one port (API + built UI) -> http://localhost:8000   (API docs: /docs)
.\scripts\windows\run-all.ps1

# 3b) ...or development mode with hot reload, in two terminals:
.\scripts\windows\run-backend.ps1      # http://127.0.0.1:8000
.\scripts\windows\run-frontend.ps1     # http://localhost:5173

# tests (backend pytest + frontend type-check)
.\scripts\windows\test.ps1
```

Equivalent raw commands:
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
cd backend
python -m scripts.seed --days 730 --train                       # demo data + models
python -m scripts.train --dataset-id 1 --task price --horizons 24 48 168 --algorithms random_forest xgboost lightgbm
python -m scripts.train --retrain-active                        # retrain everything active (use with Task Scheduler / cron)
uvicorn app.main:app --reload --port 8000
cd ..\frontend; npm install; npm run dev
```
Optional LSTM: `pip install -r backend\requirements-lstm.txt` (PyTorch). Without it the LSTM option is shown as "not installed" and skipped.

## Docker
```powershell
Copy-Item .env.example .env      # set POSTGRES_PASSWORD (required), optionally API_KEY / ENTSOE_API_TOKEN
docker compose up --build        # UI http://localhost:8080  ·  API http://localhost:8000/docs
# with LSTM support:  $env:WITH_TORCH=1; docker compose build
docker compose exec backend python -m scripts.seed --days 730 --train
```
PostgreSQL 16 is used under Compose; local development uses SQLite (same schema, Alembic migrations run on startup).

## Data sources and target market
Configurable per dataset (`/api/markets`, Data Management page). Built-in market definitions: DE-LU, FR, ES, NL, BE, AT, PL (ENTSO-E zones), India IEX (upload), Custom.

| Need | Official / documented source | How it is used |
|---|---|---|
| Day-ahead price, load, generation by type | **ENTSO-E Transparency Platform** REST API (free token -> `ENTSOE_API_TOKEN`) | `POST /api/datasets/fetch` (documents A44 price, A65 load, A75 generation) |
| Weather history + forecast | **Open-Meteo** (no key) | included in fetch; `POST /api/datasets/{id}/weather-forecast` appends real forecast weather for the coming days |
| Anything else (IEX India, EIA, Nord Pool exports, TSO files...) | CSV / XLSX upload | auto column mapping, unit conversion, timezone->UTC, DST handling, hourly alignment, missing-value policy, quality report |

Upload limits: `.csv/.txt/.xlsx`, 25 MB, 500k rows (env-configurable). Data coarser than hourly is rejected; sub-hourly is averaged to hourly. Short gaps are interpolated (price <=3 h, load <=6 h, weather <=12 h); **longer gaps stay missing**. Currency is never converted.
EIC bidding-zone codes in `backend/app/markets.py` should be checked against the ENTSO-E documentation before production use.

## Architecture
```
frontend/ (React 18 + TS + Tailwind + Plotly)        backend/app/
  pages/ (10 pages)  api.ts  store.tsx                 routers/   system datasets models insights settings
        │  /api (proxy in dev, nginx in Docker)         services/  ingestion features training registry forecasting
        ▼                                                           anomaly analytics explain reports sources demo
FastAPI ── SQLAlchemy ── SQLite | PostgreSQL            ml/        metrics transformers lstm
   │  background training thread (job table + progress)  alembic/   migrations  ·  scripts/  seed, train (CLI)
   └─ model artifacts (joblib) + registry rows in DB
```
Tables: `datasets`, `observations`, `training_jobs`, `model_versions` (metrics, params, features, interval, data hash, seed), `forecasts`, `anomaly_events`, `user_settings`, `reports`.
Security: env-only secrets, optional `X-API-Key`, CORS allow-list, upload validation, rate limiting (slowapi), request IDs + JSON logs, structured error bodies, artifact path checks.

## ML design
* **Direct multi-horizon models** for 24 h, 48 h and 7 d buckets. A model for bucket *h* only uses target history at lags >= *h* (rolling stats shifted by *h*), so nothing after the forecast origin can leak. `tests/test_ml.py` proves this by corrupting all post-origin data and checking features are unchanged.
* **Features**: lags, rolling mean/std/min/max, calendar (+cyclical), holidays, weather, demand, generation mix, residual load, renewable share, HDD/CDD. Target is modelled as deviation from the trailing-7-day mean (level-adjusted) so drifting price levels do not break tree models.
* **Baselines**: persistence, seasonal-naive daily and weekly - evaluated on exactly the same rows as the models.
* **Validation**: chronological 85/15 split with purge gap; expanding-window `TimeSeriesSplit` (3 folds, gap = horizon); random-search tuning scored by CV MAE; preprocessing lives inside pipelines (fitted on training folds only). **Winner = lowest CV MAE, never test.** Hold-out metrics are reported once. The deployed model is refit on all data with the chosen params (documented in UI/report).
* **Metrics**: MAE, RMSE, sMAPE, R^2, bias; MAPE only when mathematically meaningful (otherwise shown as n/a with reason); skill vs best naive baseline; interval coverage; residual histogram, ACF, Durbin-Watson, MAE by hour.
* **Intervals**: empirical residual quantiles from out-of-fold predictions; hold-out coverage is reported. **Confidence indicator** is rule-based (skill, coverage, covariate quality, horizon) - not a probability.
* **Extras**: price-spike classifier (deviation above trailing mean; PR-AUC vs base rate), Isolation Forest + robust z-score anomalies, binary-segmentation change-points and volatility regimes, scenario and sensitivity analysis (qualified as model associations, not causality), PSI + out-of-sample error drift with retrain recommendation (seasonal inputs never trigger it alone), SHAP global/local with grounded text.
* **Known modelling caveat**: target-time weather/load/generation are *known-in-advance inputs*. In backtests they are actual values (optimistic); for future hours the app uses real forecast values if present in the dataset, the demand model for load, or seasonal averages - and labels which one (and lowers confidence). Use `covariate_mode=none|weather_only` for conservative models.

## Dashboard pages
Overview · Price Forecast · Demand Forecast · Market Intelligence (drivers, regimes, scenarios/sensitivity) · Anomaly Detection · Explainable AI · Model Lab (train, jobs, comparison, diagnostics, drift, activate/retrain) · Data Management (demo, ENTSO-E, upload wizard, quality reports) · Reports (PDF/CSV) · Settings. Dark/light theme, responsive layout, loading/error/empty states, keyboard-accessible controls with ARIA labels.

## API
Interactive docs: `http://localhost:8000/docs` (OpenAPI JSON at `/openapi.json`). Main endpoints (all under `/api`):
`GET /health` · `GET /markets` · `GET|POST /datasets`, `/datasets/inspect|upload|demo|fetch`, `/datasets/{id}/series|export.csv|weather-forecast` ·
`POST /training/jobs` · `GET /training/jobs[/{id}]` · `GET /models`, `/models/compare`, `/models/{id}`, `POST /models/{id}/activate|retrain`, `GET /models/{id}/drift` ·
`GET /forecasts`, `/forecasts/spike-risk`, `/forecasts/saved` · `GET /overview`, `/intelligence` · `POST /anomalies/detect`, `GET /anomalies` · `POST /scenarios`, `/sensitivity` ·
`GET /explain/global`, `/explain/local` · `POST /reports`, `GET /reports`, `/reports/{id}/pdf|csv` · `GET|PUT /settings`.
Errors always look like `{"error": {"code", "message", "details", "request_id"}}`.

## Tests
`backend`: 34 pytest tests (ingestion, units/DST/gaps, leakage, metrics, reproducibility, ENTSO-E parser fixture, full API flow with real training, reports, auth, validation). `frontend`: strict TypeScript type-check + production build.

## Verification status and limitations
**Verified in the build environment (Linux, Python 3.12, SQLite):** all backend tests; real training/forecasting/SHAP/anomaly/report generation through the HTTP API; frontend build; all 10 pages, forms, upload wizard, training from the UI, scenarios, report/CSV downloads, theme toggle and mobile layout driven in headless Chromium with zero console errors.

**Written but NOT exercised here** (no network / packages unavailable) - please verify on your machine:
* **LSTM** (`ml/lstm.py`): PyTorch could not be installed in the build sandbox, so the LSTM path has never been run. It is isolated and skipped gracefully when torch is missing.
* **Live ENTSO-E and Open-Meteo calls**: only the ENTSO-E XML parser is unit-tested (fixture). Real requests need a token and network.
* **PostgreSQL / Docker Compose**: the schema is portable and the migration was generated from the ORM, but only SQLite was run.
* Windows PowerShell scripts were written for Windows but executed only logically (the build machine is Linux).

**Other limitations:** hourly data only; 7-day forecasts use only information >= 7 days old and are inherently less accurate; with < ~24 months of history models may fail to beat naive baselines (the UI flags this in red); price-spike validation needs many spike events; training runs in-process with one worker (swap for Celery/RQ at scale); the in-memory cache and bundle cache are per-process; no user accounts (single optional API key).
Not financial advice.
