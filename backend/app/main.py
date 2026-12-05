import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from .config import get_settings
from .errors import AppError
from .logging_conf import setup_logging
from .migrate import run_migrations
from .routers import datasets, insights, models, settings as settings_router, system
from .security import limiter, require_api_key
from .services import registry

log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    run_migrations()
    registry.mark_stale_jobs()
    log.info("ElectricPrice AI started (env=%s)", get_settings().environment)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="ElectricPrice AI API", version="1.0.0", lifespan=lifespan,
                  description="Electricity price prediction & market intelligence. Demo/synthetic data is always labelled `is_demo`.")
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_list, allow_credentials=False, allow_methods=["GET", "POST", "PUT", "DELETE"],
                       allow_headers=["Content-Type", "X-API-Key"])

    @app.middleware("http")
    async def request_logger(request: Request, call_next):
        rid, t0 = uuid.uuid4().hex[:12], time.time()
        request.state.request_id = rid
        try:
            resp = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled error", extra={"request_id": rid, "path": request.url.path})
            return JSONResponse({"error": {"code": "internal_error", "message": "Internal server error", "request_id": rid}}, status_code=500)
        resp.headers["X-Request-ID"] = rid
        if request.url.path.startswith("/api"):
            log.info("request", extra={"request_id": rid, "path": request.url.path, "status": resp.status_code,
                                       "duration_ms": round((time.time() - t0) * 1000, 1)})
        return resp

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message, "details": exc.details,
                                       "request_id": getattr(request.state, "request_id", None)}}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        msgs = [f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors()][:8]
        return JSONResponse({"error": {"code": "validation_error", "message": "; ".join(msgs), "details": {},
                                       "request_id": getattr(request.state, "request_id", None)}}, status_code=422)

    api = [Depends(require_api_key)]
    app.include_router(system.router, prefix="/api", dependencies=api)
    for r in (datasets.router, models.router, insights.router, settings_router.router):
        app.include_router(r, prefix="/api", dependencies=api)

    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if s.serve_frontend and dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"error": {"code": "not_found", "message": "Not found"}}, status_code=404)
            f = (dist / full_path).resolve()
            return FileResponse(f if f.is_file() and dist.resolve() in f.parents else dist / "index.html")
    return app


app = create_app()
