"""Unit tests for the Edge TTS CircuitBreaker.

Pure logic tests with a fake clock — no network. Includes a regression
case for the 2026-12-13 incident: 4 failures in 62 s, 5th at +92 s —
with the old parameters (threshold 5, window 120 s) the circuit never
opened and the job burned all 10 attempts into FAILED.
"""
from __future__ import annotations

import pytest

import app.engines.edge as edge_mod
from app.engines.edge import CircuitBreaker, CircuitState

# Defaults from app/config.py (as of 2026-12-13).
THRESHOLD = 4
WINDOW = 300.0
RECOVERY = 120.0

# Failure timestamps of the 2026-12-13 storm (seconds since first failure):
# 4 fast 1006-rejections, then a 92 s gap (timeout), then more.
INCIDENT_FAILURES = [0.0, 17.7, 39.1, 61.6, 153.8, 213.8, 240.3]


@pytest.fixture
def clock(monkeypatch):
    """Fake monotonic clock shared with CircuitBreaker."""
    state = {"t": 0.0}
    monkeypatch.setattr(edge_mod._time_module, "monotonic", lambda: state["t"])
    return state


def _record_at(cb: CircuitBreaker, clock, times):
    for t in times:
        clock["t"] = t
        cb.record_failure()


def test_opens_at_threshold_within_window(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, [0, 10, 20])
    assert cb.state == CircuitState.CLOSED
    clock["t"] = 30
    cb.record_failure()
    assert cb.state == CircuitState.OPEN


def test_regression_old_params_never_opened(clock):
    """2026-12-13: threshold 5 / window 120 s — circuit stayed CLOSED
    through the whole storm, so the job exhausted all attempts."""
    cb = CircuitBreaker(failure_threshold=5, window=120.0)
    for t in INCIDENT_FAILURES:
        clock["t"] = t
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED, f"opened unexpectedly at t={t}"


def test_new_params_open_on_incident_pattern(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, INCIDENT_FAILURES[:4])  # 4 in 62 s
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False


def test_open_rejects_requests_and_blocks_reason(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, [0, 1, 2, 3])
    assert cb.allow_request() is False
    assert "OPEN" in cb.blocked_reason()


def test_half_open_single_flight_and_recovery(clock):
    cb = CircuitBreaker(
        failure_threshold=THRESHOLD, window=WINDOW,
        recovery_timeout=RECOVERY, half_open_successes=2,
    )
    _record_at(cb, clock, [0, 1, 2, 3])  # OPEN

    clock["t"] = RECOVERY + 10  # after recovery timeout → HALF_OPEN
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True   # one test request in flight
    assert cb.allow_request() is False  # single-flight: no second one

    cb.record_success()                 # 1/2 successes needed
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    cb.record_success()                 # 2/2 → CLOSED
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True


def test_half_open_failure_reopens(clock):
    cb = CircuitBreaker(
        failure_threshold=THRESHOLD, window=WINDOW,
        recovery_timeout=RECOVERY, half_open_successes=2,
    )
    _record_at(cb, clock, [0, 1, 2, 3])
    clock["t"] = RECOVERY + 10
    assert cb.allow_request() is True
    cb.record_failure()                 # test request failed → OPEN again
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False


def test_failures_age_out_of_window(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, [0, 1, 2])
    clock["t"] = WINDOW + 3  # all entries older than the window
    assert cb.failure_count == 0
    assert cb.is_degraded is False


def test_success_decays_failures_in_closed_state(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, [0, 1, 2])
    assert cb.failure_count == 3
    cb.record_success()
    assert cb.failure_count == 2


def test_backoff_grows_with_failures_and_caps(clock):
    cb = CircuitBreaker(failure_threshold=THRESHOLD, window=WINDOW)
    _record_at(cb, clock, [0, 1, 2, 3])
    assert cb.backoff_seconds(base=2.0) == pytest.approx(32.0)
    _record_at(cb, clock, [4, 5, 6, 7, 8, 9])  # 10 failures in window
    assert cb.backoff_seconds(base=2.0) == 60.0  # capped
