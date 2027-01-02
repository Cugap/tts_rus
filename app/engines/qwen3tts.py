"""Qwen3-TTS engine via voicy — thin HTTP client to an external service.

voicy (olluorg/voicy) exposes an OpenAI-compatible HTTP API for
Qwen3-TTS-12Hz-1.7B-Base + ru-stress LoRA (GGUF q5_k). This adapter only
talks HTTP: it never starts or stops the voicy process. The service address
comes from ``VOICY_URL`` (default ``http://127.0.0.1:8080``).

voicy applies RUAccent itself, so raw chunk text is sent as-is (no
normalization in the adapter). A WAV response is post-processed and encoded
to MP3 via the shared audio helpers.
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from loguru import logger

from app.config import settings
from app.engines import audio
from app.engines.base import (
    EngineCapabilities,
    EngineRequest,
    EngineUnavailable,
    Voice,
    is_default_voice,
)
from app.engines.voice_cache import VoiceListCache

ID = "qwen3tts"
NAME = "Qwen3-TTS (voicy)"
# Capability ``stress_marks="input"`` means the engine accepts explicit stress
# marks on input: voicy/RUAccent understands U+0301 (spec §2.2). The adapter
# itself sends plain text because voicy auto-applies RUAccent and also accepts
# explicit marks (spec §2.4).
CAPABILITIES = EngineCapabilities(
    max_chars=2500,
    streaming=False,
    stress_marks="input",
    cloning=True,
    needs_gpu=False,
    supports_gpu=False,
    license="Apache-2.0",
    owns_retry=False,
)

VOICY_MODEL = "tts-1"
DEFAULT_VOICE = "turgenev"
# Built-in voicy voices; also the static fallback when the service is down.
BUILTIN_VOICE_IDS: tuple[str, ...] = ("turgenev", "dostoevsky")


def available() -> bool:
    """Pure stdlib HTTP client — always available as an engine.

    Whether the voicy service is reachable is checked at synthesis time:
    a down service raises EngineUnavailable (job pauses, resumable).
    """
    return True


def _endpoint(path: str) -> str:
    return settings.voicy_url.rstrip("/") + path


def resolve_voice(voice: str | None) -> str:
    """Map default aliases (``""``, ``"default"``, ``"0"``, ``None``) to turgenev."""
    if is_default_voice(voice):
        return DEFAULT_VOICE
    return (voice or "").strip()


def _display_name(voice_id: str) -> str:
    return voice_id.replace("_", " ").title()


def _builtin_voices() -> list[Voice]:
    return [
        Voice(id=voice_id, name=_display_name(voice_id))
        for voice_id in BUILTIN_VOICE_IDS
    ]


def _parse_voices(payload: Any) -> list[Voice]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    result: list[Voice] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        voice_id = item.get("name")
        if not isinstance(voice_id, str) or not voice_id or voice_id in seen:
            continue
        seen.add(voice_id)
        result.append(Voice(id=voice_id, name=_display_name(voice_id)))
    # Keep the service default first so a UI picking the first voice gets it.
    if result:
        default = payload.get("default")
        if isinstance(default, str):
            result.sort(key=lambda v: v.id != default)
    return result


def _http_get_json(url: str, timeout: float) -> Any:
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body.decode("utf-8"))


def _fetch_voices() -> list[Voice]:
    payload = _http_get_json(
        _endpoint("/v1/voices"), settings.voicy_voices_timeout_s
    )
    fetched = _parse_voices(payload)
    if not fetched:
        raise ValueError("empty voice list")
    return fetched


def _log_voices_failure(exc: Exception) -> None:
    logger.warning(f"Qwen3-TTS (voicy): список голосов недоступен: {exc}")


def _make_voice_cache() -> VoiceListCache[list[Voice]]:
    return VoiceListCache(
        _fetch_voices,
        ttl=lambda: settings.voicy_voices_cache_s,
        retry_s=lambda: settings.voicy_voices_retry_s,
        fallback=_builtin_voices,
        on_failure=_log_voices_failure,
    )


# Service voice-list cache (process-wide): a short-lived live list plus a
# cool-down after failures, so GET /engines never blocks on a dead service.
_VOICE_CACHE = _make_voice_cache()


def voices() -> list[Voice]:
    """voicy voices (built-ins + voices added via ``voicy add-voice``).

    Falls back to the static built-in list when the service is unreachable,
    times out or returns an unexpected payload. The live list is cached for
    ``voicy_voices_cache_s`` and a failed fetch is not retried before
    ``voicy_voices_retry_s`` — GET /engines stays fast and never crashes.
    """
    return list(_VOICE_CACHE.get())


def _error_detail(exc: HTTPError) -> str:
    try:
        raw = exc.read()
    except Exception:
        raw = b""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    text = " ".join(text.split())
    return f": {text[:200]}" if text else ""


def _unavailable_message(reason: str) -> str:
    return (
        f"Qwen3-TTS (voicy) временно недоступен по адресу "
        f"{settings.voicy_url}: {reason}. Запустите сервис voicy и нажмите "
        "«Возобновить» — генерация продолжится с текущего места."
    )


def _request_speech(text: str, voice: str) -> bytes:
    """POST raw text to voicy's OpenAI-compatible speech endpoint."""
    payload = {
        "model": VOICY_MODEL,
        "voice": voice,
        "input": text,
        "response_format": "wav",
    }
    request = Request(
        _endpoint("/v1/audio/speech"),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.voicy_synthesis_timeout_s) as response:
            wav_bytes = response.read()
    except HTTPError as exc:
        detail = _error_detail(exc)
        if exc.code >= 500:
            raise EngineUnavailable(
                _unavailable_message(f"HTTP {exc.code}{detail}")
            ) from exc
        raise RuntimeError(
            f"Qwen3-TTS (voicy) отклонил запрос: HTTP {exc.code}{detail}"
        ) from exc
    except (URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise EngineUnavailable(_unavailable_message(str(exc))) from exc
    if not wav_bytes.startswith(b"RIFF"):
        raise RuntimeError(
            "Qwen3-TTS (voicy): ответ сервиса не является WAV-файлом"
        )
    return wav_bytes


class Qwen3TTSEngine:
    """Qwen3-TTS behind voicy via the Engine Protocol (no local model)."""

    id = ID
    capabilities = CAPABILITIES
    # Actual compute device is chosen by voicy (CPU/Vulkan/CUDA); this is
    # only the manifest placeholder, like edge.
    device = "cpu"

    def __init__(self, request: EngineRequest) -> None:
        self.voice = request.voice
        self.speed = request.speed
        self.use_gpu = request.use_gpu

    def voices(self) -> list[Voice]:
        return voices()

    def synthesize(self, text: str, out_path: Path) -> None:
        voice = resolve_voice(self.voice)
        wav_bytes = _request_speech(text, voice)
        audio.wav_to_mp3(out_path, lambda tmp_wav: tmp_wav.write_bytes(wav_bytes))
