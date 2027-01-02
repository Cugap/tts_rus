"""Explicit ordered registry of TTS engines.

The registry is a plain ordered list of entries (no decorators, no
auto-import). ``_ENTRIES`` order is the order shown in ``GET /engines``;
``resolve_auto`` walks only entries with ``in_auto=True`` in that order —
the ``auto`` preference order: silero → edge. ``qwen3tts`` is registered
with ``in_auto=False``: it is optional and must be requested explicitly.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from loguru import logger

from app.engines import edge, qwen3tts, silero
from app.engines.base import Engine, EngineCapabilities, EngineRequest, Voice


@dataclass(frozen=True)
class EngineEntry:
    id: str
    name: str
    capabilities: EngineCapabilities
    factory: Callable[[EngineRequest], Engine]
    voices: Callable[[], list[Voice]]
    available: Callable[[], bool]
    in_auto: bool = True


# Explicit ordered list — id → factory + metadata.
_ENTRIES: tuple[EngineEntry, ...] = (
    EngineEntry(
        id=silero.ID,
        name=silero.NAME,
        capabilities=silero.CAPABILITIES,
        factory=silero.SileroEngine,
        voices=silero.voices,
        available=silero.available,
    ),
    EngineEntry(
        id=edge.ID,
        name=edge.NAME,
        capabilities=edge.CAPABILITIES,
        factory=edge.EdgeEngine,
        voices=edge.voices,
        available=edge.available,
    ),
    EngineEntry(
        id=qwen3tts.ID,
        name=qwen3tts.NAME,
        capabilities=qwen3tts.CAPABILITIES,
        factory=qwen3tts.Qwen3TTSEngine,
        voices=qwen3tts.voices,
        available=qwen3tts.available,
        in_auto=False,
    ),
)


def known_engine_ids() -> tuple[str, ...]:
    """Return registered engine ids in registry (display/auto) order."""
    return tuple(entry.id for entry in _ENTRIES)


def has_engine(name: str) -> bool:
    """True when *name* is a registered engine id."""
    return any(entry.id == name for entry in _ENTRIES)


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
        result[entry.id] = {
            "name": entry.name,
            "capabilities": asdict(entry.capabilities),
            "speakers": [{"id": voice.id, "name": voice.name} for voice in speaker_list],
        }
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
