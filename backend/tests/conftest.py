import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="epai_test_")
os.environ.update(DATABASE_URL=f"sqlite:///{_tmp}/test.db", DATA_DIR=_tmp, MODEL_DIR=f"{_tmp}/models", REPORT_DIR=f"{_tmp}/reports",
                  RATE_LIMIT_ENABLED="false", LOG_LEVEL="WARNING", API_KEY="", ENTSOE_API_TOKEN="")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def trained(client):
    """Small demo dataset + trained price/load/spike models (LightGBM only, 1 candidate) - shared across tests."""
    import time
    ds = client.post("/api/datasets/demo", json={"days": 400, "seed": 3}).json()
    jobs = []
    for task, algos in (("price", ["lightgbm", "random_forest"]), ("load", ["lightgbm"])):
        jobs += client.post("/api/training/jobs", json={"dataset_id": ds["id"], "task": task, "horizons": [24], "algorithms": algos, "n_iter": 1}).json()
    jobs += client.post("/api/training/jobs", json={"dataset_id": ds["id"], "task": "spike", "horizons": [24]}).json()
    deadline = time.time() + 600
    while time.time() < deadline:
        st = [client.get(f"/api/training/jobs/{j['id']}").json() for j in jobs]
        if all(j["status"] in ("completed", "failed") for j in st):
            break
        time.sleep(3)
    assert all(j["status"] == "completed" for j in st), [j["message"] for j in st]
    return ds["id"]
