from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..errors import AppError, NotFound
from ..orm import Dataset, ModelVersion, TrainingJob
from ..schemas import JobOut, ModelDetail, ModelOut, TrainRequest
from ..security import HEAVY, limiter
from ..services import analytics, registry

router = APIRouter(tags=["models"])


@router.post("/training/jobs", response_model=list[JobOut], status_code=202)
@limiter.limit(HEAVY)
def start_training(request: Request, body: TrainRequest, db: Session = Depends(get_db)):
    ds = db.get(Dataset, body.dataset_id)
    if ds is None:
        raise NotFound("Dataset not found")
    target = "load" if body.task == "load" else "price"
    if target not in ds.columns:
        raise AppError(f"Dataset has no '{target}' column, cannot train a {body.task} model", 422, "no_target")
    running = db.scalars(select(TrainingJob).where(TrainingJob.status.in_(["queued", "running"]))).all()
    if len(running) >= 6:
        raise AppError("Too many queued training jobs; wait for some to finish", 429, "queue_full")
    cfg = body.model_dump(exclude={"dataset_id", "task", "horizons"})
    return [registry.create_job(db, body.dataset_id, body.task, h, cfg) for h in body.horizons]


@router.get("/training/jobs", response_model=list[JobOut])
def list_jobs(dataset_id: int | None = None, limit: int = Query(30, ge=1, le=200), db: Session = Depends(get_db)):
    q = select(TrainingJob).order_by(TrainingJob.id.desc()).limit(limit)
    if dataset_id:
        q = q.where(TrainingJob.dataset_id == dataset_id)
    return db.scalars(q).all()


@router.get("/training/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, db: Session = Depends(get_db)):
    j = db.get(TrainingJob, job_id)
    if j is None:
        raise NotFound("Job not found")
    return j


@router.get("/models", response_model=list[ModelOut])
def list_models(dataset_id: int | None = None, task: str | None = None, horizon: int | None = None, active_only: bool = False,
                limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)):
    q = select(ModelVersion).order_by(ModelVersion.id.desc()).limit(limit)
    for col, val in ((ModelVersion.dataset_id, dataset_id), (ModelVersion.task, task), (ModelVersion.horizon, horizon)):
        if val is not None:
            q = q.where(col == val)
    if active_only:
        q = q.where(ModelVersion.is_active.is_(True))
    return db.scalars(q).all()


@router.get("/models/compare")
def compare(dataset_id: int, task: str, horizon: int, run: int | None = None, db: Session = Depends(get_db)):
    """Candidates of one training run (default: latest) + naive baselines, for the Model Lab table."""
    q = select(ModelVersion).where(ModelVersion.dataset_id == dataset_id, ModelVersion.task == task, ModelVersion.horizon == horizon)
    runs = sorted({m.run_number for m in db.scalars(q)}, reverse=True)
    if not runs:
        return {"runs": [], "candidates": [], "baselines": {}}
    run = run or runs[0]
    cands = db.scalars(q.where(ModelVersion.run_number == run)).all()
    cands.sort(key=lambda m: (m.metrics.get("cv") or {}).get("mae_mean", 9e18))
    first = cands[0]
    return {"runs": runs, "run": run, "baselines": first.metrics.get("baselines", {}), "best_baseline": first.metrics.get("best_baseline"),
            "split": first.metrics.get("split"), "candidates": [ModelOut.model_validate(m).model_dump(mode="json") for m in cands],
            "skipped": first.config.get("skipped", {})}


@router.get("/models/{model_id}", response_model=ModelDetail)
def get_model(model_id: int, db: Session = Depends(get_db)):
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise NotFound("Model not found")
    if not mv.diagnostics:  # diagnostics are stored on the best model of a run; fall back to it
        best = db.scalars(select(ModelVersion).where(ModelVersion.job_id == mv.job_id, ModelVersion.is_best.is_(True))).first() if mv.job_id else None
        if best and best.id != mv.id:
            d = ModelDetail.model_validate(mv)
            d.diagnostics = {**best.diagnostics, "note": f"Diagnostics belong to the run's best model ({best.version})"}
            return d
    return mv


@router.post("/models/{model_id}/activate", response_model=ModelOut)
def activate_model(model_id: int, db: Session = Depends(get_db)):
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise NotFound("Model not found")
    registry.activate(db, mv)
    return mv


@router.post("/models/{model_id}/retrain", response_model=JobOut, status_code=202)
@limiter.limit(HEAVY)
def retrain(request: Request, model_id: int, db: Session = Depends(get_db)):
    """Re-runs the full training pipeline with the same configuration on the dataset's current data (new run/version)."""
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise NotFound("Model not found")
    old = db.get(TrainingJob, mv.job_id) if mv.job_id else None
    cfg = dict(old.config) if old else {"n_iter": 4, "seed": mv.seed}
    return registry.create_job(db, mv.dataset_id, mv.task, mv.horizon, cfg)


@router.get("/models/{model_id}/drift")
def model_drift(model_id: int, db: Session = Depends(get_db)):
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise NotFound("Model not found")
    return analytics.drift(db, mv)
