"""Explicit ordered registry of TTS engines.

The registry is a plain ordered list of entries (no decorators, no
auto-import). ``_ENTRIES`` order is the order shown in ``GET /engines``;
``resolve_auto`` walks only entries with ``in_auto=True`` in that order —
the ``auto`` preference order: silero → edge → legacy (xtts, hf_vits_local,
sapi). ``qwen3tts`` is registered with ``in_auto=False``: it is optional and
must be requested explicitly.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from loguru import logger

from app.engines import edge, hf_vits, qwen3tts, sapi, silero, xtts
from app.engines.base import Engine, EngineCapabilities, EngineRequest, Voice


def _always_available() -> bool:
    return True


def _no_extra() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class EngineEntry:
    id: str
    name: str
    capabilities: EngineCapabilities
    factory: Callable[[EngineRequest], Engine]
    voices: Callable[[], list[Voice]]
    available: Callable[[], bool] = _always_available
    extra: Callable[[], dict[str, Any]] = _no_extra
    in_auto: bool = True


# Explicit ordered list — id → factory + metadata.
_ENTRIES: tuple[EngineEntry, ...] = (
    EngineEntry(
        id=silero.ID,
        name=silero.NAME,
        capabilities=silero.CAPABILITIES,
        factory=lambda request: silero.SileroEngine(request),
        voices=lambda: silero.voices(),
        available=lambda: silero.available(),
    ),
    EngineEntry(
        id=edge.ID,
        name=edge.NAME,
        capabilities=edge.CAPABILITIES,
        factory=lambda request: edge.EdgeEngine(request),
        voices=lambda: edge.voices(),
        available=lambda: edge.available(),
    ),
    EngineEntry(
        id=qwen3tts.ID,
        name=qwen3tts.NAME,
        capabilities=qwen3tts.CAPABILITIES,
        factory=lambda request: qwen3tts.Qwen3TTSEngine(request),
        voices=lambda: qwen3tts.voices(),
        available=lambda: qwen3tts.available(),
        in_auto=False,
    ),
    EngineEntry(
        id=xtts.ID,
        name=xtts.NAME,
        capabilities=xtts.CAPABILITIES,
        factory=lambda request: xtts.XTTSEngine(request),
        voices=lambda: xtts.voices(),
        available=lambda: xtts.available(),
        extra=lambda: xtts.extra(),
    ),
    EngineEntry(
        id=hf_vits.ID,
        name=hf_vits.NAME,
        capabilities=hf_vits.CAPABILITIES,
        factory=lambda request: hf_vits.HFVitsEngine(request),
        voices=lambda: hf_vits.voices(),
        available=lambda: hf_vits.available(),
    ),
    EngineEntry(
        id=sapi.ID,
        name=sapi.NAME,
        capabilities=sapi.CAPABILITIES,
        factory=lambda request: sapi.SAPIEngine(request),
        voices=lambda: sapi.voices(),
        available=lambda: sapi.available(),
    ),
)


def _get_entry(name: str) -> EngineEntry:
    for entry in _ENTRIES:
        if entry.id == name:
            return entry
    raise RuntimeError(f"Requested engine '{name}' is not available.")


def list_engines() -> dict[str, dict[str, Any]]:
    """Describe all registered engines — the payload of ``GET /engines``."""
    result: dict[str, dict[str, Any]] = {}
    for entry in _ENTRIES:
        try:
            speaker_list = entry.voices()
        except Exception as exc:
            logger.warning(f"Engine {entry.id}: failed to list voices: {exc}")
            speaker_list = []
        data: dict[str, Any] = {
            "name": entry.name,
            "capabilities": asdict(entry.capabilities),
            "speakers": [{"id": voice.id, "name": voice.name} for voice in speaker_list],
        }
        try:
            data.update(entry.extra())
        except Exception as exc:
            logger.warning(f"Engine {entry.id}: failed to read extra metadata: {exc}")
        result[entry.id] = data
    return result


def create(name: str, request: EngineRequest) -> Engine:
    """Create the explicitly requested engine.

    An explicitly requested unavailable engine is an error — never a silent
    fallback to another engine.
    """
    entry = _get_entry(name)
    if not entry.available():
        raise RuntimeError(f"Requested engine '{name}' is not available.")
    return entry.factory(request)


def resolve_auto(request: EngineRequest) -> Engine:
    """Pick the first available engine in preference order.

    If an available engine fails to initialize (e.g. model files exist but
    loading fails), log a warning and try the next candidate.
    """
    for entry in _ENTRIES:
        if not entry.in_auto or not entry.available():
            continue
        try:
            return entry.factory(request)
        except Exception as exc:
            logger.warning(f"Engine {entry.id} failed to initialize — trying next: {exc}")
    raise RuntimeError("No TTS engine is available.")
