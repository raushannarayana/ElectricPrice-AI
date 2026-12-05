"""Central, environment-driven configuration. No secrets are hardcoded."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    app_name: str = "ElectricPrice AI"
    environment: str = "development"
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'electricprice.db').as_posix()}"
    data_dir: Path = BASE_DIR / "data"
    model_dir: Path = BASE_DIR / "data" / "models"
    report_dir: Path = BASE_DIR / "data" / "reports"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000"
    api_key: str | None = None  # if set, every /api request needs header X-API-Key
    entsoe_api_token: str | None = None  # ENTSO-E Transparency Platform token (optional)
    max_upload_mb: int = 25
    max_upload_rows: int = 500_000
    log_level: str = "INFO"
    log_json: bool = True
    rate_limit_enabled: bool = True
    rate_limit_default: str = "240/minute"
    rate_limit_heavy: str = "20/minute"
    default_market: str = "DE_LU"
    random_seed: int = 42
    serve_frontend: bool = True
    cache_ttl_seconds: int = 60

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.model_dir.mkdir(parents=True, exist_ok=True)
    s.report_dir.mkdir(parents=True, exist_ok=True)
    return s
