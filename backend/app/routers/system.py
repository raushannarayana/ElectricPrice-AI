import platform

import lightgbm
import sklearn
import xgboost
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..markets import MARKETS
from ..ml.lstm import TORCH_AVAILABLE
from ..services.training import algorithms_available

router = APIRouter(tags=["system"])


@router.get("/health")
def health(db: Session = Depends(get_db)):
    s = get_settings()
    db.execute(text("SELECT 1"))
    return {"status": "ok", "environment": s.environment, "database": "sqlite" if s.database_url.startswith("sqlite") else "postgresql",
            "api_key_required": bool(s.api_key), "entsoe_configured": bool(s.entsoe_api_token), "torch_available": TORCH_AVAILABLE,
            "algorithms": algorithms_available(), "python": platform.python_version(),
            "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__}}


@router.get("/markets")
def markets():
    s = get_settings()
    return [{"id": k, **{kk: vv for kk, vv in v.items()}, "live_adapter": bool(v.get("entsoe_domain")),
             "live_adapter_ready": bool(v.get("entsoe_domain") and s.entsoe_api_token)} for k, v in MARKETS.items()]
