"""Process-wide cache for voice lists fetched from remote TTS services.

Both edge-tts and qwen3tts (voicy) expose live voice lists over the network,
and ``GET /engines`` calls them synchronously. A fetch must never block for
long or hammer a degraded service: successful results are cached (with an
optional TTL) and a failed fetch triggers a cool-down before the next attempt.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class VoiceListCache(Generic[T]):
    """Cache a fetched voice list with an optional TTL and failure cool-down.

    Args:
        fetch: Performs the network request; raises on failure.
        ttl: Seconds a successful result stays fresh; ``None`` caches it
            indefinitely. A callable is resolved on every access so settings
            changes take effect (``settings.*`` values).
        retry_s: Seconds to wait after a failed fetch before retrying; a
            callable is resolved on every access.
        fallback: Produces the value returned when no successful fetch is
            available.
        on_failure: Optional hook called with the exception after a failure.
        clock: Monotonic clock (injectable for tests).
    """

    def __init__(
        self,
        fetch: Callable[[], T],
        *,
        ttl: float | None | Callable[[], float | None] = None,
        retry_s: float | Callable[[], float] = 60.0,
        fallback: Callable[[], T],
        on_failure: Callable[[Exception], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._fetch = fetch
        self._ttl = ttl
        self._retry_s = retry_s
        self._fallback = fallback
        self._on_failure = on_failure
        self._clock = clock or time.monotonic
        self._value: T | None = None
        self._fetched_at: float = 0.0
        self._failed_at: float | None = None

    def reset(self) -> None:
        """Forget all cached state."""
        self._value = None
        self._fetched_at = 0.0
        self._failed_at = None

    def _ttl_seconds(self) -> float | None:
        return self._ttl() if callable(self._ttl) else self._ttl

    def _retry_seconds(self) -> float:
        return self._retry_s() if callable(self._retry_s) else self._retry_s

    def _cached_or_fallback(self) -> T:
        if self._value is not None:
            return self._value
        return self._fallback()

    def get(self) -> T:
        now = self._clock()
        ttl = self._ttl_seconds()
        if self._value is not None and (
            ttl is None or now - self._fetched_at < ttl
        ):
            return self._value
        if (
            self._failed_at is not None
            and now - self._failed_at < self._retry_seconds()
        ):
            return self._cached_or_fallback()
        try:
            value = self._fetch()
        except Exception as exc:
            self._failed_at = now
            if self._on_failure is not None:
                self._on_failure(exc)
            return self._cached_or_fallback()
        self._value = value
        self._fetched_at = now
        self._failed_at = None
        return value
