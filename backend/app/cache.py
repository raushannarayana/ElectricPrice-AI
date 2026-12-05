"""Tiny thread-safe TTL cache (swap for Redis in multi-process deployments)."""
import threading
import time
from typing import Any, Callable

from .config import get_settings

_store: dict[Any, tuple[float, Any]] = {}
_lock = threading.Lock()


def cached(key: Any, fn: Callable[[], Any], ttl: int | None = None) -> Any:
    ttl = get_settings().cache_ttl_seconds if ttl is None else ttl
    now = time.time()
    with _lock:
        hit = _store.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _lock:
        _store[key] = (now, val)
    return val


def invalidate() -> None:
    with _lock:
        _store.clear()
