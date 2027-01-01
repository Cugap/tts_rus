from __future__ import annotations

import enum
import subprocess
import threading
import time as _time_module
from pathlib import Path

from loguru import logger

from app.config import settings
from app.engines.base import EngineCapabilities, EngineRequest, EngineUnavailable, Voice
from app.text_processing import normalize_text_no_accents

ID = "edge"
NAME = "Edge TTS (Microsoft Neural)"
CAPABILITIES = EngineCapabilities(
    max_chars=settings.edge_max_chars_per_chunk,
    streaming=False,
    stress_marks="none",
    cloning=False,
    needs_gpu=False,
    supports_gpu=False,
    license="Microsoft Edge TTS (сервис)",
    owns_retry=True,
)

# ── Edge TTS voice constants (canonical source) ────────────────────────────
# Microsoft retires voices (ru-RU-DariyaNeural disappeared in 2026-12) — a
# hardcoded list anywhere else would drift. The live list is fetched from the
# service (edge_available_voices); these constants are only the human-readable
# names and the fallback used when the service is unreachable.
EDGE_VOICE_NAMES: dict[str, str] = {
    "ru-RU-DmitryNeural": "Дмитрий (Мужской, нейтральный)",
    "ru-RU-SvetlanaNeural": "Светлана (Женский, нейтральный)",
}
EDGE_DEFAULT_VOICES: tuple[str, ...] = tuple(EDGE_VOICE_NAMES)

# Voices to rotate through when the primary fails.
# NOTE: ru-RU has exactly two neural voices (Dmitry, Svetlana) — the list
# below is complete. Multilingual voices exist but degrade Russian quality,
# so rotation is limited to these two.
_FALLBACK_VOICES: tuple[str, ...] = (
    "ru-RU-SvetlanaNeural",
)

# Request/UI default speaker values (the job form defaults to "0").
DEFAULT_VOICE_ALIASES = frozenset({"", "default", "0"})


def resolve_voice(voice: str | None) -> str:
    """Map request/UI default values to ``settings.edge_voice``.

    Empty value, ``default``, ``None`` and the UI's auto value ``0`` mean
    "engine default voice"; explicit voice ids pass through unchanged.
    """
    if voice is None or voice.strip().lower() in DEFAULT_VOICE_ALIASES:
        return settings.edge_voice
    return voice.strip()


def edge_ru_voices(voices: list[str]) -> list[str]:
    """Filter a voice list down to Russian (ru-) voices."""
    return [v for v in voices if v.startswith("ru-")]


# ── Circuit Breaker ────────────────────────────────────────────────────────
# Fast-fail when Edge TTS is degraded: stops burning retries on a dead backend
# and lets it recover before we resume synthesis.


class CircuitState(enum.Enum):
    CLOSED = "closed"        # Normal — requests flow through
    OPEN = "open"            # Failing — reject immediately
    HALF_OPEN = "half_open"  # Testing — allow limited requests


class CircuitBreaker:
    """Tracks failures in a sliding window and opens the circuit when the
    failure rate exceeds the threshold.

    After *recovery_timeout* seconds in OPEN, automatically transitions to
    HALF_OPEN where a limited number of test requests are allowed.  If they
    succeed the circuit closes; a single failure re-opens it.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 120.0,
        window: float = 120.0,
        half_open_successes: int = 2,
    ):
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._window = window
        self._half_open_needed = half_open_successes

        self._state = CircuitState.CLOSED
        self._failure_times: list[float] = []
        self._half_open_ok = 0
        # None = no test request in flight; a timestamp = one is, since when.
        self._half_open_inflight_since: float | None = None
        self._opened_at = 0.0
        self._lock = threading.Lock()

    # -- public read-only ---------------------------------------------------

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition()
            return self._state

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    @property
    def failure_count(self) -> int:
        with self._lock:
            self._clean()
            return len(self._failure_times)

    @property
    def is_degraded(self) -> bool:
        """True when recent failures are recorded (sliding window non-empty)."""
        return self.failure_count > 0

    def blocked_reason(self) -> str:
        """Human-readable reason the circuit is rejecting requests."""
        return f"Edge TTS circuit breaker is {self.state.name}"

    # -- actions ------------------------------------------------------------

    def allow_request(self) -> bool:
        """Return *False* when the circuit is OPEN — caller should abort.

        In HALF_OPEN only one test request is allowed at a time; the next
        one waits until its outcome is recorded via record_success/record_failure.
        """
        with self._lock:
            self._maybe_transition()
            if self._state == CircuitState.OPEN:
                return False
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_inflight_since is not None:
                    # Safety: if the previous test request's outcome was
                    # never recorded (e.g. uncaught exception), un-stick it.
                    if _time_module.monotonic() - self._half_open_inflight_since >= self._recovery_timeout:
                        self._half_open_inflight_since = None
                    else:
                        return False
                self._half_open_inflight_since = _time_module.monotonic()
            return True

    def record_success(self) -> None:
        with self._lock:
            self._clean()
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_inflight_since = None
                self._half_open_ok += 1
                if self._half_open_ok >= self._half_open_needed:
                    self._state = CircuitState.CLOSED
                    self._failure_times.clear()
                    self._half_open_ok = 0
                    logger.info("Edge TTS circuit breaker: HALF_OPEN → CLOSED (recovered)")
            elif self._state == CircuitState.CLOSED:
                # Gradual decay: one success removes one old failure
                if self._failure_times:
                    self._failure_times.pop(0)

    def record_failure(self) -> None:
        with self._lock:
            now = _time_module.monotonic()
            self._failure_times.append(now)
            self._clean()

            if self._state == CircuitState.HALF_OPEN:
                self._half_open_inflight_since = None
                self._state = CircuitState.OPEN
                self._opened_at = now
                logger.warning("Edge TTS circuit breaker: HALF_OPEN → OPEN (test request failed)")
            elif self._state == CircuitState.CLOSED and len(self._failure_times) >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now
                logger.warning(
                    f"Edge TTS circuit breaker: CLOSED → OPEN "
                    f"({len(self._failure_times)} failures in {self._window:.0f}s window)"
                )

    def backoff_seconds(self, base: float = 2.0) -> float:
        """Return a recommended delay before the next retry.

        Grows exponentially with the number of recent failures, capped at 60 s.
        Callers should add jitter.
        """
        with self._lock:
            self._clean()
            n = len(self._failure_times)
            if n == 0:
                return base
            return min(base * (2.0 ** n), 60.0)

    # -- internal -----------------------------------------------------------

    def _clean(self) -> None:
        now = _time_module.monotonic()
        self._failure_times = [
            t for t in self._failure_times
            if now - t < self._window
        ]

    def _maybe_transition(self) -> None:
        if self._state == CircuitState.OPEN:
            if _time_module.monotonic() - self._opened_at >= self._recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_ok = 0
                self._half_open_inflight_since = None
                logger.info("Edge TTS circuit breaker: OPEN → HALF_OPEN (testing recovery)")


# ── Service-level reliability state ────────────────────────────────────────
# Survives engine instances and jobs: circuit breaker, voice blacklist, voice
# list cache and NoAudioReceived streaks are shared by the whole process.

# Voices that returned NoAudioReceived too many times — skip for
# edge_voice_blacklist_ttl_s (NoAudioReceived often means throttling,
# not permanent voice degradation). Maps voice → monotonic time of
# blacklisting.
_BLACKLISTED_VOICES: dict[str, float] = {}
# Per-voice NoAudioReceived streak (counts across chunks, so a voice
# failing once per chunk still reaches the blacklist threshold).
_VOICE_NAR_STREAK: dict[str, int] = {}
# Service voice list cache. None = not fetched yet; [] = last fetch
# failed (retried after a cool-down, not cached forever).
_KNOWN_VOICES: list[str] | None = None
_VOICE_LIST_FAILED_AT: float = 0.0
_VOICE_LIST_RETRY_S: float = 60.0
# Circuit breaker — session-wide, fast-fails when the service degrades.
_CIRCUIT_BREAKER: CircuitBreaker | None = None


def available() -> bool:
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False


def voices() -> list[Voice]:
    """Live Edge TTS voices (Russian only), with a static fallback."""
    try:
        ru_voices = edge_ru_voices(edge_available_voices())
        if ru_voices:
            return [
                Voice(id=v, name=EDGE_VOICE_NAMES.get(v, v))
                for v in ru_voices
            ]
    except Exception:
        pass
    # Fallback: known-good ru-RU voices (static, service-independent)
    return [
        Voice(id=v, name=EDGE_VOICE_NAMES[v])
        for v in EDGE_DEFAULT_VOICES
    ]


def prepare_text(text: str) -> str:
    """Normalize numbers/punctuation for Edge TTS — no stress marks."""
    return normalize_text_no_accents(text)


def edge_available_voices() -> list[str]:
    """Fetch the service voice list, cached per process.

    Returns [] when the list cannot be fetched — callers then skip
    voice validation and let synthesis errors speak for themselves.
    A failed fetch is retried after a cool-down instead of being
    cached forever, so validation recovers without a process restart.
    The fetch is wrapped in a timeout: a throttled service must not
    hang the synchronous GET /engines endpoint.
    """
    global _KNOWN_VOICES, _VOICE_LIST_FAILED_AT
    if _KNOWN_VOICES:
        return _KNOWN_VOICES
    if _KNOWN_VOICES is not None:
        # Last fetch failed — don't hammer a throttled service from
        # every chunk; retry only after the cool-down.
        since_fail = _time_module.monotonic() - _VOICE_LIST_FAILED_AT
        if since_fail < _VOICE_LIST_RETRY_S:
            return []
    try:
        import asyncio

        import edge_tts

        async def _fetch() -> list[str]:
            voices_list = await asyncio.wait_for(
                edge_tts.list_voices(),
                timeout=settings.edge_voice_list_timeout_s,
            )
            return [v["ShortName"] for v in voices_list]

        _KNOWN_VOICES = asyncio.run(_fetch())
        logger.debug(
            f"Edge TTS: получен список голосов ({len(_KNOWN_VOICES)})"
        )
    except Exception as exc:
        _KNOWN_VOICES = []
        _VOICE_LIST_FAILED_AT = _time_module.monotonic()
        logger.warning(f"Edge TTS: не удалось получить список голосов: {exc}")
    return _KNOWN_VOICES


def _unblacklisted(voices_list: list[str]) -> list[str]:
    """Filter out voices currently in the blacklist."""
    return [v for v in voices_list if v not in _BLACKLISTED_VOICES]


def _get_circuit_breaker() -> CircuitBreaker:
    """Lazily create the session-wide circuit breaker."""
    global _CIRCUIT_BREAKER
    if _CIRCUIT_BREAKER is None:
        _CIRCUIT_BREAKER = CircuitBreaker(
            failure_threshold=settings.edge_cb_failure_threshold,
            recovery_timeout=settings.edge_cb_recovery_timeout_s,
            window=settings.edge_cb_window_s,
            half_open_successes=settings.edge_cb_half_open_successes,
        )
    return _CIRCUIT_BREAKER


def _get_mp3_duration(path: Path) -> float | None:
    """Return MP3 duration in seconds via ffprobe, or None on failure."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass
    return None


def _expected_audio_duration_s(text: str, speed: float = 1.0) -> float:
    """Expected audio duration in seconds for Edge TTS synthesis.

    Base speech rate is ``settings.audio_expected_chars_per_sec``;
    ``speed`` scales the audio proportionally (slower speech is longer).
    Single source of truth — used both for the request timeout and for
    the post-synthesis duration validation.
    """
    return len(text) / settings.audio_expected_chars_per_sec / max(speed, 0.1)


def _validate_audio_duration(text: str, out_path: Path, speed: float = 1.0) -> None:
    """Raise RuntimeError if the output audio is too short for the input text.

    Protects against Edge TTS silently returning truncated audio under load.
    ``speed`` shortens the audio proportionally — without it, fast speech
    (≳2.8×) would be falsely rejected as truncated.
    """
    if not settings.audio_validate_duration:
        return
    if len(text) < settings.audio_validation_min_chars:
        return

    duration = _get_mp3_duration(out_path)
    if duration is None:
        return  # ffprobe unavailable — skip validation

    expected = _expected_audio_duration_s(text, speed)
    ratio = duration / expected if expected > 0 else 0

    if ratio < settings.audio_min_duration_ratio:
        raise RuntimeError(
            f"Audio duration {duration:.1f}s is {ratio:.0%} of expected "
            f"{expected:.1f}s for {len(text)} chars — "
            f"output appears truncated (threshold: {settings.audio_min_duration_ratio:.0%})"
        )


class EdgeEngine:
    """Microsoft Edge TTS (cloud neural voices) behind the Engine Protocol."""

    id = ID
    capabilities = CAPABILITIES

    def __init__(self, request: EngineRequest) -> None:
        self.voice = request.voice
        self.speed = request.speed
        self.use_gpu = request.use_gpu
        self.device = "cpu"

    def voices(self) -> list[Voice]:
        return voices()

    def available_voices(self) -> list[str]:
        return edge_available_voices()

    def synthesize(self, text: str, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._edge_to_file(text=prepare_text(text), out_path=out_path)

    def _edge_to_file(self, text: str, out_path: Path) -> None:
        """Synthesize text to audio using Microsoft Edge TTS (cloud).

        Retry strategy (up to 10 attempts):
          - Jittered exponential backoff so requests don't thundering-herd.
          - Voice cycling — each attempt picks from non-blacklisted voices.
          - Voice blacklisting — after 2 NoAudioReceived on the same voice,
            skip it for edge_voice_blacklist_ttl_s (15 min by default).
          - Cool-down — after 5 consecutive failures, pause 45–60 s.
          - All network-level exceptions are retried, not just timeouts.
          - The requested voice is validated against the service list —
            retired voices fail fast with a clear message.
        """
        import asyncio
        import html
        import random
        import time

        import aiohttp
        import edge_tts
        from edge_tts.exceptions import (
            IncompleteAudio,
            NoAudioReceived,
            UnexpectedResponse,
            UnknownResponse,
            WebSocketError,
        )

        primary_voice = resolve_voice(self.voice)

        # Validate the requested voice against the service list. Microsoft
        # retires voices (ru-RU-DariyaNeural is gone as of 2026-12); a
        # retired voice fails every request with close 1007. Fail fast with
        # a clear message instead of burning retries.
        service_voices = self.available_voices()
        if service_voices and primary_voice not in service_voices:
            ru_voices = ", ".join(edge_ru_voices(service_voices))
            raise RuntimeError(
                f"Голос {primary_voice} недоступен в Edge TTS "
                f"(доступные ru-RU: {ru_voices or 'нет'})"
            )

        # Build the fallback voice list: primary + alternates (deduplicated).
        # Skip blacklisted voices; expired blacklist entries are dropped.
        # Skip voices that no longer exist on the service.
        now = _time_module.monotonic()
        for v, bl_at in list(_BLACKLISTED_VOICES.items()):
            if now - bl_at >= settings.edge_voice_blacklist_ttl_s:
                _BLACKLISTED_VOICES.pop(v, None)
        fallback_voices: list[str] = []
        for v in _unblacklisted([primary_voice, *_FALLBACK_VOICES]):
            if v in fallback_voices:
                continue
            if service_voices and v not in service_voices:
                logger.warning(
                    f"Edge TTS: голос {v} отсутствует на сервисе — пропускаю"
                )
                continue
            fallback_voices.append(v)
        if not fallback_voices:
            # All voices blacklisted — reset and probe once (maybe the
            # service recovered while we were failing). The probe is
            # bounded: if the service is still throttled, both voices get
            # blacklisted again and the loop raises EngineUnavailable
            # (job pauses) instead of burning all 10 attempts.
            logger.warning(
                "Edge TTS: все голоса в блэклисте — сбрасываю блэклист"
            )
            _BLACKLISTED_VOICES.clear()
            fallback_voices = [primary_voice, *_FALLBACK_VOICES]

        #
        # Helper: build SSML payload for a given chunk of text.
        #
        def _build_payload(chunk_text: str) -> str:
            if abs(self.speed - 1.0) < 0.01:
                return chunk_text
            rate_pct = f"{int((self.speed - 1.0) * 100):+d}%"
            return (
                f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis"'
                f' xml:lang="ru-RU">'
                f'<prosody rate="{rate_pct}">{html.escape(chunk_text)}</prosody>'
                f'</speak>'
            )

        async def _run() -> None:
            last_err: Exception | None = None
            # Edge TTS streams audio roughly in real time, so a fixed timeout
            # kills any chunk whose audio is longer than it. Scale the timeout
            # from the estimated audio duration (measured: 1545 chars ≈ 73 s
            # healthy stream; 2.5× the estimate leaves headroom for throttling).
            est_audio_s = _expected_audio_duration_s(text, self.speed)
            timeout = max(settings.edge_request_timeout_s, est_audio_s * 2.5)
            number_of_attempts = settings.edge_max_retries

            # ── Circuit breaker ──────────────────────────────────────────
            cb = _get_circuit_breaker()

            async def _await_circuit_recovery() -> bool:
                """Ждём перехода цепи OPEN → HALF_OPEN.

                Возвращает True, если пришлось ждать. Если цепь не
                восстановилась за ``edge_cb_wait_limit_s`` — бросает
                ``EngineUnavailable`` (джоб уходит в паузу, а не в
                провал: троттлинг Microsoft лечится временем, не ретраями).
                """
                if not cb.is_open:
                    return False
                logger.warning(
                    "Edge TTS circuit breaker is OPEN — жду восстановления "
                    f"(до {settings.edge_cb_wait_limit_s:.0f} с)"
                )
                deadline = _time_module.monotonic() + settings.edge_cb_wait_limit_s
                while cb.is_open:
                    remaining = deadline - _time_module.monotonic()
                    if remaining <= 0:
                        raise EngineUnavailable(
                            "Edge TTS временно недоступен: сервис Microsoft "
                            f"не восстановился за {settings.edge_cb_wait_limit_s:.0f} с"
                        )
                    await asyncio.sleep(min(5.0, remaining))
                return True

            # Цепь могла быть открыта ещё до этого чанка (джоб возобновили,
            # а сервис всё ещё троттлит). Даём один цикл восстановления.
            # Сама проверка allow_request() происходит на первой итерации
            # цикла — здесь ждём только снятия OPEN, чтобы не занимать
            # single-flight слот HALF_OPEN дважды.
            awaited_recovery = await _await_circuit_recovery()

            consecutive_failures = 0

            def _record_failure(exc: Exception, detail: str) -> None:
                """Common failure tail: remember the error, log, count, tell the breaker."""
                nonlocal last_err, consecutive_failures
                last_err = exc
                logger.warning(
                    f"Edge TTS {detail} (attempt {attempt + 1}/{number_of_attempts}, "
                    f"voice={voice}, {len(text)} chars)"
                )
                consecutive_failures += 1
                cb.record_failure()

            for attempt in range(number_of_attempts):
                # Re-check: circuit may have opened during a long cool-down.
                # Даём один полный цикл восстановления на чанк; если цепь
                # открылась снова — пауза вместо добивания оставшихся
                # попыток (ретраи на заблокированном IP только усугубляют).
                if cb.is_open:
                    if awaited_recovery:
                        raise EngineUnavailable(
                            "Edge TTS временно недоступен: сервис Microsoft "
                            "деградировал и не восстановился. Подождите "
                            "некоторое время и нажмите «Возобновить» — "
                            "генерация продолжится с текущего места."
                        )
                    awaited_recovery = await _await_circuit_recovery()
                if not cb.allow_request():
                    raise EngineUnavailable(
                        f"{cb.blocked_reason()} — blocking further retries"
                    )

                # Voice for this attempt: cycle through non-blacklisted
                # voices. Blacklisting can happen mid-loop, so re-evaluate
                # every iteration — a retired/blocked voice must not eat
                # half the attempts (observed: ru-RU-DariyaNeural removed by
                # Microsoft — close 1007 on every request).
                candidates = _unblacklisted(fallback_voices)
                if not candidates:
                    # Every voice is blacklisted (2× NoAudioReceived each) —
                    # the IP is being throttled, not one bad voice. Reusing
                    # blacklisted voices only aggravates the block (observed
                    # 2026-12-13: attempts 7–10 hammered voices blocked for
                    # 900 s and the job went FAILED). Pause instead — the
                    # voices return to rotation after edge_voice_blacklist_ttl_s.
                    raise EngineUnavailable(
                        "Edge TTS: все голоса в блэклисте — Microsoft "
                        "троттлит или блокирует IP. Подождите и нажмите "
                        "«Возобновить» — генерация продолжится с текущего "
                        "места."
                    )
                voice = candidates[attempt % len(candidates)]
                payload = _build_payload(text)

                communicate = edge_tts.Communicate(payload, voice)
                try:
                    await asyncio.wait_for(
                        communicate.save(str(out_path)),
                        timeout=timeout,
                    )
                    # Validate audio duration to catch truncated responses
                    # (Edge TTS may return partial audio without raising errors)
                    try:
                        _validate_audio_duration(text, out_path, speed=self.speed)
                    except RuntimeError as val_err:
                        _record_failure(val_err, "truncated audio")
                        # Fall through to retry logic below
                    else:
                        _VOICE_NAR_STREAK.pop(voice, None)
                        cb.record_success()
                        return  # success — audio is valid
                except asyncio.TimeoutError:
                    _record_failure(
                        TimeoutError(f"Edge TTS request timed out after {timeout}s"),
                        "timeout",
                    )
                except NoAudioReceived as exc:
                    # Keep the original message: ConnectionClosedBeforeAudio
                    # (a subclass) carries the real reason (throttling / IP
                    # blocking), which is more useful than a generic text.
                    _record_failure(exc, f"{type(exc).__name__}: {exc}")
                    # Track per-voice NoAudioReceived streak (counts across
                    # chunks). Blacklist after 2 consecutive failures — the
                    # voice shard is likely degraded; it returns to rotation
                    # after edge_voice_blacklist_ttl_s.
                    streak = _VOICE_NAR_STREAK.get(voice, 0) + 1
                    _VOICE_NAR_STREAK[voice] = streak
                    if streak >= 2:
                        if voice not in _BLACKLISTED_VOICES:
                            _BLACKLISTED_VOICES[voice] = _time_module.monotonic()
                            logger.warning(
                                f"Edge TTS: голос {voice} заблокирован "
                                f"(NoAudioReceived ×{streak}, "
                                f"на {settings.edge_voice_blacklist_ttl_s:.0f} с)"
                            )
                        # The streak has served its purpose — the voice
                        # starts clean after the blacklist TTL expires.
                        _VOICE_NAR_STREAK.pop(voice, None)
                        # The next iteration picks from non-blacklisted
                        # candidates — no manual switching needed.
                except (IncompleteAudio, UnexpectedResponse, UnknownResponse, WebSocketError) as exc:
                    _record_failure(exc, f"{type(exc).__name__}: {exc}")
                except aiohttp.ClientError as exc:
                    # Network-level aiohttp errors (WSServerHandshakeError 403/429,
                    # ClientConnectorError, ...) — retryable. Must precede the
                    # OSError clause: ClientConnectorError inherits from both.
                    _record_failure(exc, f"network error: {type(exc).__name__}: {exc}")
                except OSError as exc:
                    # Connection reset, EOF, etc. — retryable.
                    _record_failure(exc, f"OS error: {exc}")
                except RuntimeError as exc:
                    # "stream can only be called once" or similar — retryable
                    # with a fresh Communicate object next iteration.
                    _record_failure(exc, f"runtime error: {exc}")

                # ── Backoff (adaptive via circuit breaker + cool-down) ────
                next_attempt_number = attempt + 1
                if next_attempt_number < number_of_attempts:
                    # Cool-down after many consecutive failures: long pause.
                    if consecutive_failures >= 5:
                        cool_down = random.uniform(45.0, 60.0)
                        logger.warning(
                            f"Edge TTS cool-down {cool_down:.0f}s после "
                            f"{consecutive_failures} ошибок подряд"
                        )
                        await asyncio.sleep(cool_down)
                        consecutive_failures = 0
                    else:
                        # Adaptive delay from circuit breaker (grows with
                        # recent failure count), with ±50 % jitter.
                        delay = cb.backoff_seconds(base=2.0)
                        jitter = random.uniform(0.5, 1.5)
                        await asyncio.sleep(delay * jitter)

            if last_err is None:
                last_err = RuntimeError(
                    "Edge TTS: all attempts failed without a recorded error"
                )
            if isinstance(last_err, NoAudioReceived):
                # Every attempt died with "no audio" (1006 close at
                # turn.start or empty stream) — the Microsoft IP-throttling
                # signature, not a permanent failure. Throttling heals with
                # time; retries don't. Pause the job (resumable by
                # manifest) instead of marking it FAILED.
                raise EngineUnavailable(
                    f"Edge TTS: сервис Microsoft троттлит или блокирует IP "
                    f"({type(last_err).__name__}). Подождите и нажмите "
                    f"«Возобновить» — генерация продолжится с текущего места."
                ) from last_err
            raise last_err

        logger.debug(f"Edge TTS синтез: {len(text)} символов")
        asyncio.run(_run())
        logger.debug(f"Edge TTS синтез завершён: {out_path}")

        # Rate limiting between requests: full configured pause only when the
        # service showed recent failures; otherwise a short breather. A fixed
        # 10 s sleep per chunk adds up to hours on long books for nothing.
        if settings.edge_request_delay_ms > 0:
            cb = _get_circuit_breaker()
            delay_ms = (
                settings.edge_request_delay_ms
                if cb.is_degraded
                else min(settings.edge_request_delay_ms, 2000)
            )
            time.sleep(delay_ms / 1000.0)
