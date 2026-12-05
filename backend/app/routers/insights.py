import pandas as pd
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import cache
from ..db import get_db
from ..deps import to_ts
from ..errors import AppError, NotFound
from ..orm import AnomalyEvent, Dataset, Forecast, ModelVersion, Report
from ..schemas import AnomalyRequest, ReportOut, ReportRequest, ScenarioRequest, SensitivityRequest
from ..security import HEAVY, limiter
from ..services import analytics, anomaly, explain, forecasting, ingestion, reports

router = APIRouter(tags=["insights"])
from datetime import datetime  # noqa: E402


def _model_for(db: Session, dataset_id: int, task: str, horizon: int, model_id: int | None) -> ModelVersion:
    return forecasting.pick_model(db, dataset_id, task, horizon, model_id)


# ------------------------------------------------------------------ forecasts
@router.get("/forecasts")
def forecast(dataset_id: int, task: str = Query("price", pattern="^(price|load)$"), horizon: int = Query(24, ge=1, le=168),
             origin: datetime | None = None, model_id: int | None = None, db: Session = Depends(get_db)):
    return forecasting.make_forecast(db, dataset_id, task, horizon, to_ts(origin), model_id)


@router.get("/forecasts/spike-risk")
def spike(dataset_id: int, horizon: int = Query(24, ge=1, le=168), origin: datetime | None = None, db: Session = Depends(get_db)):
    return forecasting.spike_risk(db, dataset_id, horizon, to_ts(origin))


@router.get("/forecasts/saved")
def saved(dataset_id: int, limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.scalars(select(Forecast).where(Forecast.dataset_id == dataset_id).order_by(Forecast.id.desc()).limit(limit)).all()
    return [{"id": r.id, "task": r.task, "horizon": r.horizon, "origin": r.origin_ts.isoformat(), "model_version_id": r.model_version_id,
             "created_at": r.created_at.isoformat(), "n_points": len(r.payload.get("points", []))} for r in rows]


# ------------------------------------------------------------------ analytics
@router.get("/overview")
def overview(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise NotFound("Dataset not found")
    return cache.cached(("overview", dataset_id, ds.content_hash, db.scalar(select(ModelVersion.id).where(
        ModelVersion.dataset_id == dataset_id, ModelVersion.is_active.is_(True)).order_by(ModelVersion.id.desc()).limit(1))),
        lambda: analytics.overview(db, dataset_id), 30)


@router.get("/intelligence")
def intelligence(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise NotFound("Dataset not found")
    return cache.cached(("intel", dataset_id, ds.content_hash), lambda: analytics.intelligence(db, dataset_id), 300)


@router.post("/anomalies/detect")
@limiter.limit(HEAVY)
def detect(request: Request, body: AnomalyRequest, db: Session = Depends(get_db)):
    ds = db.get(Dataset, body.dataset_id)
    if ds is None:
        raise NotFound("Dataset not found")
    if "price" not in ds.columns:
        raise AppError("Dataset has no price column", 422, "no_price")
    df = ingestion.load_dataset_df(db, body.dataset_id, [c for c in ("price", "load") if c in ds.columns])
    if body.days:
        df = df[df.index > df.index.max() - pd.Timedelta(days=body.days)]
    try:
        res = anomaly.detect(df, body.contamination, body.z_threshold)
    except ValueError as e:
        raise AppError(str(e), 422, "insufficient_data") from e
    db.execute(delete(AnomalyEvent).where(AnomalyEvent.dataset_id == body.dataset_id))
    for e in res["events"]:
        db.add(AnomalyEvent(dataset_id=body.dataset_id, ts=pd.Timestamp(e["ts"]).to_pydatetime(), method=e["method"], kind=e["kind"],
                            value=e["value"], expected=e["expected"], score=e["score"], severity=e["severity"]))
    db.commit()
    cache.invalidate()
    res["events"] = res["events"][:1000]
    res["is_demo"] = ds.is_demo
    return res


@router.get("/anomalies")
def stored_anomalies(dataset_id: int, limit: int = Query(200, ge=1, le=2000), db: Session = Depends(get_db)):
    rows = db.scalars(select(AnomalyEvent).where(AnomalyEvent.dataset_id == dataset_id).order_by(AnomalyEvent.ts.desc()).limit(limit)).all()
    return [{"ts": r.ts.isoformat(), "method": r.method, "kind": r.kind, "value": r.value, "expected": r.expected, "score": r.score,
             "severity": r.severity} for r in rows]


@router.post("/scenarios")
def scenario(body: ScenarioRequest, db: Session = Depends(get_db)):
    return forecasting.run_scenario(db, body.dataset_id, body.task, body.horizon, body.overrides.model_dump(), body.model_id)


@router.post("/sensitivity")
def sensitivity(body: SensitivityRequest, db: Session = Depends(get_db)):
    return forecasting.run_sensitivity(db, body.dataset_id, body.task, body.horizon, body.model_id)


# ------------------------------------------------------------------ explainability
@router.get("/explain/global")
def explain_global(dataset_id: int, task: str = Query("price", pattern="^(price|load)$"), horizon: int = Query(24, ge=1, le=168),
                   model_id: int | None = None, db: Session = Depends(get_db)):
    mv = _model_for(db, dataset_id, task, horizon, model_id)
    return cache.cached(("shap_g", mv.id), lambda: explain.global_importance(db, mv), 600)


@router.get("/explain/local")
def explain_local(dataset_id: int, ts: datetime, compare_ts: datetime | None = None, task: str = Query("price", pattern="^(price|load)$"),
                  horizon: int = Query(24, ge=1, le=168), model_id: int | None = None, db: Session = Depends(get_db)):
    mv = _model_for(db, dataset_id, task, horizon, model_id)
    return explain.local_explanation(db, mv, to_ts(ts), to_ts(compare_ts))


# ------------------------------------------------------------------ reports
@router.post("/reports", response_model=ReportOut, status_code=201)
@limiter.limit(HEAVY)
def create_report(request: Request, body: ReportRequest, db: Session = Depends(get_db)):
    return reports.generate(db, body.dataset_id, body.task, body.horizon, body.model_id, body.title, body.include_anomalies, body.include_shap)


@router.get("/reports", response_model=list[ReportOut])
def list_reports(dataset_id: int | None = None, db: Session = Depends(get_db)):
    q = select(Report).order_by(Report.id.desc()).limit(100)
    if dataset_id:
        q = q.where(Report.dataset_id == dataset_id)
    return db.scalars(q).all()


def _file(db: Session, rid: int, kind: str):
    from pathlib import Path

    from fastapi.responses import FileResponse

    from ..config import get_settings
    r = db.get(Report, rid)
    if r is None:
        raise NotFound("Report not found")
    path = Path(r.pdf_path if kind == "pdf" else r.csv_path).resolve()
    if get_settings().report_dir.resolve() not in path.parents or not path.exists():
        raise NotFound("Report file missing")
    return FileResponse(path, media_type="application/pdf" if kind == "pdf" else "text/csv", filename=path.name)


@router.get("/reports/{rid}/pdf")
def report_pdf(rid: int, db: Session = Depends(get_db)):
    return _file(db, rid, "pdf")


@router.get("/reports/{rid}/csv")
def report_csv(rid: int, db: Session = Depends(get_db)):
    return _file(db, rid, "csv")
