"""Tests for the shared remote voice-list cache helper."""
from __future__ import annotations

from app.engines.voice_cache import VoiceListCache


def test_success_is_cached_forever_when_ttl_is_none() -> None:
    calls: list[int] = []
    cache = VoiceListCache(
        lambda: calls.append(1) or ["a"],
        ttl=None,
        retry_s=60.0,
        fallback=lambda: [],
    )

    assert cache.get() == ["a"]
    assert cache.get() == ["a"]
    assert calls == [1]


def test_success_expires_after_ttl() -> None:
    clock = {"t": 0.0}
    responses: list[list[str]] = [["a"], ["b"]]
    cache = VoiceListCache(
        lambda: responses.pop(0),
        ttl=60.0,
        retry_s=30.0,
        fallback=lambda: ["fallback"],
        clock=lambda: clock["t"],
    )

    assert cache.get() == ["a"]
    clock["t"] = 59.0
    assert cache.get() == ["a"]
    clock["t"] = 61.0
    assert cache.get() == ["b"]
    assert responses == []


def test_failure_returns_fallback_and_cools_down_before_retry() -> None:
    clock = {"t": 0.0}
    call_times: list[float] = []
    failures: list[Exception] = []

    def fetch() -> list[str]:
        call_times.append(clock["t"])
        if len(call_times) == 1:
            raise OSError("offline")
        return ["live"]

    cache = VoiceListCache(
        fetch,
        ttl=60.0,
        retry_s=30.0,
        fallback=lambda: ["fallback"],
        on_failure=failures.append,
        clock=lambda: clock["t"],
    )

    assert cache.get() == ["fallback"]
    assert len(failures) == 1 and isinstance(failures[0], OSError)
    clock["t"] = 10.0
    assert cache.get() == ["fallback"]
    assert call_times == [0.0]  # no retry during cool-down
    clock["t"] = 31.0
    assert cache.get() == ["live"]
    assert call_times == [0.0, 31.0]


def test_failed_refresh_keeps_stale_successful_value() -> None:
    clock = {"t": 0.0}
    responses: list[list[str] | Exception] = [["old"], OSError("down")]

    def fetch() -> list[str]:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    cache = VoiceListCache(
        fetch,
        ttl=60.0,
        retry_s=30.0,
        fallback=lambda: ["fallback"],
        clock=lambda: clock["t"],
    )

    assert cache.get() == ["old"]
    clock["t"] = 61.0  # TTL expired → refresh fails, stale value stays
    assert cache.get() == ["old"]
    clock["t"] = 70.0  # during failure cool-down
    assert cache.get() == ["old"]


def test_reset_forgets_cache_and_failure_state() -> None:
    call_count = 0

    def fetch() -> list[str]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise OSError("offline")
        return ["live"]

    cache = VoiceListCache(
        fetch,
        ttl=None,
        retry_s=60.0,
        fallback=lambda: ["fallback"],
    )

    assert cache.get() == ["fallback"]
    cache.reset()
    assert cache.get() == ["live"]
