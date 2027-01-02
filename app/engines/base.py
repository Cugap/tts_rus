from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

StressMarks = Literal["none", "input", "own"]


@dataclass(frozen=True)
class EngineCapabilities:
    """Declarative description of what an engine can do."""

    max_chars: int
    streaming: bool
    stress_marks: StressMarks
    cloning: bool
    needs_gpu: bool
    supports_gpu: bool
    license: str
    owns_retry: bool


@dataclass(frozen=True)
class Voice:
    id: str
    name: str


# Request/UI default-speaker values (the job form defaults speaker to "0").
DEFAULT_VOICE_ALIASES = frozenset({"", "default", "0"})


def is_default_voice(value: str | None) -> bool:
    """True when *value* means "engine default voice".

    ``None``, empty/whitespace strings, ``"default"`` and the UI form default
    ``"0"`` (case-insensitive) all select the engine's default speaker.
    """
    return value is None or value.strip().lower() in DEFAULT_VOICE_ALIASES


@dataclass
class EngineRequest:
    """Per-job engine configuration passed to the registry factory."""

    voice: str = "default"
    speed: float = 1.0
    use_gpu: bool = True
    options: dict[str, Any] = field(default_factory=dict)


class EngineUnavailable(Exception):
    """Transient engine unavailability.

    Raised when an engine cannot synthesize right now (open circuit breaker,
    throttling, external service down). The runner turns it into a PAUSED
    job that can be resumed from the manifest later. Permanent errors use
    any other exception and end up as FAILED after retries.
    """


@runtime_checkable
class Engine(Protocol):
    """Structural contract implemented by every TTS engine adapter."""

    id: str
    device: str
    capabilities: EngineCapabilities

    def voices(self) -> list[Voice]:
        """Return the voices this engine can synthesize with."""
        ...

    def synthesize(self, text: str, out_path: Path) -> None:
        """Synthesize raw *text* into a ready MP3 file at *out_path*."""
        ...
