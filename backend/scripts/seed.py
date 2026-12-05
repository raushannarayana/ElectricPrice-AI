"""Reproducible seed: creates a clearly-labelled SYNTHETIC demo dataset (and optionally trains models on it).

    python -m scripts.seed --days 730 --seed 7 --train
"""
import argparse
import sys

from app.db import SessionLocal
from app.markets import get_market
from app.migrate import run_migrations
from app.services import demo, ingestion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--market", default="DE_LU")
    ap.add_argument("--train", action="store_true", help="also train price/load/spike models (24h)")
    ap.add_argument("--export-csv", default="", help="write the generated demo data to this CSV path")
    a = ap.parse_args()
    run_migrations()
    mk = get_market(a.market)
    df = demo.generate_demo(days=a.days, seed=a.seed, country=mk.get("holidays") or "DE")
    if a.export_csv:
        df.to_csv(a.export_csv, index_label="timestamp_utc")
        print("wrote", a.export_csv)
    q = {"warnings": [demo.DEMO_LABEL], "rows_hourly": len(df), "coverage_pct": 100.0, "quality_score": 100.0, "columns": list(df.columns),
         "gaps": {"count": 0, "longest_hours": 0, "gaps_over_24h": 0}, "actions": ["Simulator output - NOT REAL DATA"],
         "usable_for": {"price_forecast": True, "demand_forecast": True}, "start": df.index.min().isoformat(), "end": df.index.max().isoformat(),
         "missing_pct_after": {c: 0.0 for c in df.columns}}
    with SessionLocal() as db:
        ds = ingestion.save_dataset(db, f"DEMO synthetic ({a.days}d, seed {a.seed})", a.market, df, q, "demo_synthetic", True,
                                    {"price": mk["price_unit"], "power": "MW"})
        print(f"created dataset id={ds.id} rows={ds.n_rows} [DEMO DATA]")
        if a.train:
            from app.services import registry
            from app.orm import TrainingJob
            for task, algos in (("price", ["random_forest", "xgboost", "lightgbm"]), ("load", ["xgboost", "lightgbm"]), ("spike", [])):
                job = TrainingJob(dataset_id=ds.id, task=task, horizon=24, config={"algorithms": algos, "n_iter": 3, "seed": 42}, log=[])
                db.add(job)
                db.commit()
                registry.run_job(job.id)
                db.refresh(job)
                print(task, job.status, job.message)


if __name__ == "__main__":
    sys.exit(main())
