"""Model registry (DB metadata + joblib artifacts) and background training jobs."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import joblib
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from .. import cache
from ..config import get_settings
from ..db import SessionLocal
from ..errors import AppError
from ..orm import ModelVersion, TrainingJob, utcnow
from . import features as F
from . import ingestion, training

log = logging.getLogger("registry")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="train")
_bundle_cache: dict[int, dict] = {}
_lock = threading.Lock()


def load_bundle(mv: ModelVersion) -> dict:
    with _lock:
        if mv.id in _bundle_cache:
            return _bundle_cache[mv.id]
    root = get_settings().model_dir.resolve()
    path = Path(mv.artifact_path).resolve()
    if root not in path.parents or not path.exists():
        raise AppError("Model artifact missing or outside model directory", 500, "artifact_missing")
    b = joblib.load(path)
    with _lock:
        _bundle_cache[mv.id] = b
    return b


def active_model(db: Session, dataset_id: int, task: str, min_horizon: int) -> ModelVersion | None:
    """Smallest active horizon bucket that covers the requested horizon."""
    q = select(ModelVersion).where(ModelVersion.dataset_id == dataset_id, ModelVersion.task == task, ModelVersion.is_active.is_(True),
                                   ModelVersion.horizon >= min_horizon).order_by(ModelVersion.horizon, ModelVersion.id.desc())
    return db.scalars(q).first()


def activate(db: Session, mv: ModelVersion) -> None:
    db.execute(update(ModelVersion).where(ModelVersion.dataset_id == mv.dataset_id, ModelVersion.task == mv.task,
                                          ModelVersion.horizon == mv.horizon).values(is_active=False))
    mv.is_active = True
    db.commit()
    cache.invalidate()


def _next_run(db: Session, dataset_id: int, task: str, horizon: int) -> int:
    return (db.scalar(select(func.max(ModelVersion.run_number)).where(
        ModelVersion.dataset_id == dataset_id, ModelVersion.task == task, ModelVersion.horizon == horizon)) or 0) + 1


def _clean(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if o != o or o in (float("inf"), float("-inf")) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (datetime,)) or hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def create_job(db: Session, dataset_id: int, task: str, horizon: int, config: dict) -> TrainingJob:
    if task not in ("price", "load", "spike"):
        raise AppError("task must be price, load or spike", 422, "bad_task")
    if horizon not in F.HORIZONS:
        raise AppError(f"horizon must be one of {F.HORIZONS}", 422, "bad_horizon")
    job = TrainingJob(dataset_id=dataset_id, task=task, horizon=horizon, status="queued", config=config, log=[])
    db.add(job)
    db.commit()
    _executor.submit(run_job, job.id)
    return job


def mark_stale_jobs() -> None:
    with SessionLocal() as db:
        db.execute(update(TrainingJob).where(TrainingJob.status.in_(["queued", "running"])).values(
            status="failed", message="Server restarted while job was running", finished_at=utcnow()))
        db.commit()


def run_job(job_id: int) -> None:
    settings = get_settings()
    db = SessionLocal()
    job = db.get(TrainingJob, job_id)
    t0 = time.time()

    def save(**kw):
        for k, v in kw.items():
            setattr(job, k, v)
        db.commit()

    def logline(msg: str):
        job.log = [*job.log, f"{datetime.utcnow().strftime('%H:%M:%S')} {msg}"][-200:]
        db.commit()

    def progress(p: float, msg: str):
        save(progress=round(p, 3), message=msg)

    try:
        save(status="running", progress=0.01, message="Loading data")
        cfg = job.config or {}
        from ..markets import get_market
        from ..orm import Dataset
        ds = db.get(Dataset, job.dataset_id)
        df = ingestion.load_dataset_df(db, job.dataset_id)
        country = get_market(ds.market_id).get("holidays")
        seed = int(cfg.get("seed", settings.random_seed))
        run = _next_run(db, job.dataset_id, job.task, job.horizon)
        logline(f"Dataset {ds.id} '{ds.name}' rows={len(df)} task={job.task} horizon={job.horizon} seed={seed}"
                + (" [DEMO DATA]" if ds.is_demo else ""))
        if job.task == "spike":
            res = training.train_spike(df, job.horizon, seed, country, covariate_mode=cfg.get("covariate_mode", "full"))
            path = settings.model_dir / f"ds{ds.id}_spike_h{job.horizon}_run{run}.joblib"
            joblib.dump(res["bundle"], path)
            mv = ModelVersion(dataset_id=ds.id, job_id=job.id, task="spike", horizon=job.horizon, algorithm="lightgbm_clf",
                              version=f"spike-h{job.horizon}-v{run}", run_number=run, is_best=True, params={},
                              metrics=_clean({"test": res["metrics"], "baselines": res["baselines"]}),
                              features=res["bundle"]["features"], interval={}, config=_clean({**cfg, "covariates": res["covariates"]}),
                              artifact_path=str(path), trained_until=res["trained_until"].to_pydatetime(), train_rows=res["n_rows"],
                              data_hash=ds.content_hash, seed=seed)
            db.add(mv)
            db.commit()
            activate(db, mv)
            save(status="completed", progress=1.0, message="Spike model trained", finished_at=utcnow(),
                 result=_clean({"model_ids": [mv.id], "best_model_id": mv.id, "metrics": res["metrics"], "seconds": time.time() - t0}))
            return
        algos = cfg.get("algorithms") or ["random_forest", "xgboost", "lightgbm"]
        res = training.train_regression(df, job.task, job.horizon, algos, int(cfg.get("n_iter", 4)), seed, country,
                                        cfg.get("covariate_mode", "full"), float(cfg.get("interval_level", 0.9)), progress)
        ids, best_id = [], None
        for algo, r in res["results"].items():
            path = settings.model_dir / f"ds{ds.id}_{job.task}_h{job.horizon}_run{run}_{algo}.joblib"
            joblib.dump(r["_bundle"], path)
            is_best = algo == res["best"]
            mv = ModelVersion(
                dataset_id=ds.id, job_id=job.id, task=job.task, horizon=job.horizon, algorithm=algo,
                version=f"{job.task}-h{job.horizon}-v{run}-{algo}", run_number=run, is_best=is_best, params=_clean(r["params"]),
                metrics=_clean({"cv": r["cv"], "test": r["test"], "search": r["search"], "baselines": res["baselines"],
                                "best_baseline": res["best_baseline"], "skill_cv": r["skill_vs_best_baseline_cv"],
                                "skill_test": r["skill_vs_best_baseline_test"], "split": {
                                    "n_rows": res["n_rows"], "n_train": res["n_train"], "n_test": res["n_test"],
                                    "train_end": res["train_end"], "test_start": res["test_start"]}}),
                diagnostics=_clean(res["diagnostics"]) if is_best else {}, features=r["_bundle"]["features"],
                interval=_clean(r["interval"]), config=_clean({**cfg, "covariates": res["covariates"], "skipped": res["skipped"]}),
                artifact_path=str(path), trained_until=res["trained_until"].to_pydatetime(), train_rows=res["n_rows"],
                data_hash=ds.content_hash, seed=seed)
            db.add(mv)
            db.flush()
            ids.append(mv.id)
            if is_best:
                best_id = mv.id
        db.commit()
        activate(db, db.get(ModelVersion, best_id))
        for a, why in res["skipped"].items():
            logline(f"Skipped {a}: {why}")
        logline(f"Best by CV MAE: {res['best']}")
        save(status="completed", progress=1.0, message=f"Best model: {res['best']}", finished_at=utcnow(),
             result=_clean({"model_ids": ids, "best_model_id": best_id, "best": res["best"], "skipped": res["skipped"],
                            "seconds": time.time() - t0}))
    except Exception as e:  # noqa: BLE001
        log.exception("training job %s failed", job_id)
        db.rollback()
        job = db.get(TrainingJob, job_id)
        job.status, job.message, job.finished_at = "failed", f"{type(e).__name__}: {e}", utcnow()
        db.commit()
    finally:
        cache.invalidate()
        db.close()
