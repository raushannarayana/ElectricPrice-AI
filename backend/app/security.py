import hmac

from fastapi import Header, HTTPException
from slowapi import Limiter
from slowapi.util import get_remote_address

from .config import get_settings

s = get_settings()
limiter = Limiter(key_func=get_remote_address, enabled=s.rate_limit_enabled, default_limits=[s.rate_limit_default])
HEAVY = s.rate_limit_heavy


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    key = get_settings().api_key
    if key and not (x_api_key and hmac.compare_digest(x_api_key, key)):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
