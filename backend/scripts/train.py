"""Command-line training / retraining (suitable for cron or Windows Task Scheduler).

    python -m scripts.train --dataset-id 1 --task price --horizons 24 48 168 --algorithms random_forest xgboost lightgbm lstm
    python -m scripts.train --retrain-active          # re-run every active model's pipeline on current data
"""
import argparse

from sqlalchemy import select

from app.db import SessionLocal
from app.migrate import run_migrations
from app.orm import ModelVersion, TrainingJob
from app.services import registry


def run(db, dataset_id, task, horizon, cfg):
    job = TrainingJob(dataset_id=dataset_id, task=task, horizon=horizon, config=cfg, log=[])
    db.add(job)
    db.commit()
    registry.run_job(job.id)  # synchronous
    db.refresh(job)
    print(f"[{task} h{horizon}] {job.status}: {job.message}")
    for line in job.log[-5:]:
        print("   ", line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", type=int)
    ap.add_argument("--task", choices=["price", "load", "spike"], default="price")
    ap.add_argument("--horizons", type=int, nargs="+", default=[24], choices=[24, 48, 168])
    ap.add_argument("--algorithms", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--n-iter", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrain-active", action="store_true")
    a = ap.parse_args()
    run_migrations()
    with SessionLocal() as db:
        if a.retrain_active:
            for mv in db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True))).all():
                old = db.get(TrainingJob, mv.job_id) if mv.job_id else None
                run(db, mv.dataset_id, mv.task, mv.horizon, dict(old.config) if old else {"n_iter": 4, "seed": mv.seed})
        else:
            if not a.dataset_id:
                ap.error("--dataset-id is required unless --retrain-active")
            for h in a.horizons:
                run(db, a.dataset_id, a.task, h, {"algorithms": a.algorithms, "n_iter": a.n_iter, "seed": a.seed})


if __name__ == "__main__":
    main()
