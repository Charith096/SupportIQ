"""Redis-backed cache with seamless thread-safe in-memory TTL fallback."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class CacheBackend:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._memory: dict[str, tuple[float, str]] = {}
        self._redis = None
        self.backend_name = "in-memory"
        self._init_redis()

    def _init_redis(self) -> None:
        settings = get_settings()
        if not settings.redis_url:
            return
        try:
            import redis  # type: ignore

            client = redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=1.5)
            client.ping()
            self._redis = client
            self.backend_name = "redis"
            logger.info("Redis cache connected.")
        except Exception as exc:  # pragma: no cover - depends on external Redis
            logger.warning("Redis unavailable (%s); falling back to in-memory cache.", exc)
            self._redis = None
            self.backend_name = "in-memory"

    def get_json(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            entry = self._memory.get(key)
            if not entry:
                return None
            expires_at, raw = entry
            if expires_at < time.monotonic():
                self._memory.pop(key, None)
                return None
            return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 120) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, raw)
                return
            except Exception:
                pass
        with self._lock:
            self._memory[key] = (time.monotonic() + ttl_seconds, raw)

    def delete_prefix(self, prefix: str) -> None:
        if self._redis is not None:
            try:
                for key in self._redis.scan_iter(f"{prefix}*"):
                    self._redis.delete(key)
            except Exception:
                pass
        with self._lock:
            for key in [k for k in self._memory if k.startswith(prefix)]:
                self._memory.pop(key, None)


_cache_instance: Optional[CacheBackend] = None


def get_cache() -> CacheBackend:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheBackend()
    return _cache_instance
