from datetime import datetime

import pandas as pd

from .errors import AppError


def to_ts(dt: datetime | None) -> pd.Timestamp | None:
    if dt is None:
        return None
    t = pd.Timestamp(dt)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).floor("h")


def require_ts(dt: datetime | None, name: str) -> pd.Timestamp:
    t = to_ts(dt)
    if t is None:
        raise AppError(f"'{name}' is required", 422, "missing_param")
    return t
