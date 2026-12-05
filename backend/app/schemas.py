from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class DatasetOut(ORMModel):
    id: int
    name: str
    market_id: str
    source: str
    is_demo: bool
    start_ts: datetime | None
    end_ts: datetime | None
    n_rows: int
    columns: list[str]
    units: dict[str, Any]
    quality: dict[str, Any]
    created_at: datetime


class DemoRequest(BaseModel):
    days: int = Field(730, ge=90, le=1500)
    seed: int = Field(7, ge=0, le=10_000)
    market_id: str = "DE_LU"


class FetchRequest(BaseModel):
    market_id: str
    start: datetime
    end: datetime
    include_weather: bool = True
    name: str | None = Field(None, max_length=200)


class TrainRequest(BaseModel):
    dataset_id: int
    task: Literal["price", "load", "spike"] = "price"
    horizons: list[Literal[24, 48, 168]] = Field(default_factory=lambda: [24])
    algorithms: list[Literal["random_forest", "xgboost", "lightgbm", "lstm"]] = Field(
        default_factory=lambda: ["random_forest", "xgboost", "lightgbm"])
    n_iter: int = Field(4, ge=1, le=12, description="random-search candidates per algorithm")
    seed: int = Field(42, ge=0, le=1_000_000)
    covariate_mode: Literal["full", "weather_only", "none"] = "full"
    interval_level: float = Field(0.9, ge=0.5, le=0.99)


class JobOut(ORMModel):
    id: int
    dataset_id: int
    task: str
    horizon: int
    status: str
    progress: float
    message: str
    config: dict[str, Any]
    result: dict[str, Any]
    log: list[str]
    created_at: datetime
    finished_at: datetime | None


class ModelOut(ORMModel):
    id: int
    dataset_id: int
    job_id: int | None
    task: str
    horizon: int
    algorithm: str
    version: str
    run_number: int
    is_best: bool
    is_active: bool
    params: dict[str, Any]
    metrics: dict[str, Any]
    interval: dict[str, Any]
    trained_until: datetime | None
    train_rows: int
    data_hash: str
    seed: int
    created_at: datetime


class ModelDetail(ModelOut):
    diagnostics: dict[str, Any]
    features: list[str]
    config: dict[str, Any]


class Overrides(BaseModel):
    temperature_delta: float = Field(0, ge=-15, le=15)
    load_pct: float = Field(0, ge=-50, le=50)
    wind_pct: float = Field(0, ge=-100, le=100)
    solar_pct: float = Field(0, ge=-100, le=100)


class ScenarioRequest(BaseModel):
    dataset_id: int
    task: Literal["price", "load"] = "price"
    horizon: Literal[24, 48, 168] = 24
    overrides: Overrides
    model_id: int | None = None


class SensitivityRequest(BaseModel):
    dataset_id: int
    task: Literal["price", "load"] = "price"
    horizon: Literal[24, 48, 168] = 24
    model_id: int | None = None


class AnomalyRequest(BaseModel):
    dataset_id: int
    contamination: float = Field(0.01, ge=0.001, le=0.1)
    z_threshold: float = Field(4.0, ge=2.0, le=10.0)
    days: int | None = Field(None, ge=14, le=3650, description="analyse only the most recent N days")


class ReportRequest(BaseModel):
    dataset_id: int
    task: Literal["price", "load"] = "price"
    horizon: Literal[24, 48, 168] = 24
    model_id: int | None = None
    title: str | None = Field(None, max_length=200)
    include_anomalies: bool = True
    include_shap: bool = True


class ReportOut(ORMModel):
    id: int
    dataset_id: int
    model_version_id: int | None
    title: str
    task: str
    horizon: int
    summary: dict[str, Any]
    created_at: datetime


class SettingsModel(BaseModel):
    theme: Literal["light", "dark", "system"] = "system"
    default_market: str = "DE_LU"
    default_horizon: Literal[24, 48, 168] = 24
    anomaly_contamination: float = Field(0.01, ge=0.001, le=0.1)
    anomaly_z_threshold: float = Field(4.0, ge=2.0, le=10.0)
    interval_level: float = Field(0.9, ge=0.5, le=0.99)
