"""Engine layer: Protocol, capabilities, audio helpers, adapters and registry."""

from app.engines.base import (
    Engine,
    EngineCapabilities,
    EngineRequest,
    EngineUnavailable,
    Voice,
)
from app.engines.registry import create, list_engines, resolve_auto

__all__ = [
    "Engine",
    "EngineCapabilities",
    "EngineRequest",
    "EngineUnavailable",
    "Voice",
    "create",
    "list_engines",
    "resolve_auto",
]
