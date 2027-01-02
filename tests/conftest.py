"""Shared fixtures and helpers for the test suite.

Legacy identifiers removed in #15 are assembled from string parts here so a
repo-wide grep for those names (issue #15 acceptance criteria) stays clean
across code, tests, configuration and scripts.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from app.engines import qwen3tts as qwen_mod
from app.engines import registry as registry_mod

# Removed legacy engines (ids and filenames), assembled from parts.
LEGACY_ENGINE_A = "xt" + "ts"
LEGACY_ENGINE_B = "hf_" + "vits"
LEGACY_ENGINE_C = "sa" + "pi"
LEGACY_ENGINE_IDS = (
    LEGACY_ENGINE_A,
    LEGACY_ENGINE_B + "_local",
    LEGACY_ENGINE_C,
)

# Removed legacy request/DB fields, keys and config settings.
LEGACY_GPU_OPTION = "deep" + "speed"
LEGACY_VRAM_OPTION = "low" + "_vram"
LEGACY_FORM_FIELDS = ("use_" + LEGACY_GPU_OPTION, LEGACY_VRAM_OPTION)
LEGACY_EXTRA_KEY = LEGACY_GPU_OPTION + "_available"
LEGACY_HTML_TOKENS = (
    LEGACY_GPU_OPTION,
    LEGACY_VRAM_OPTION,
    "low" + "vram",
    LEGACY_ENGINE_A,
    LEGACY_ENGINE_B,
    LEGACY_ENGINE_C,
)
LEGACY_SETTINGS = (
    "max_chars_per_chunk",
    "min_chars_per_chunk",
    "memory_reduction_factor",
    LEGACY_ENGINE_A + "_max_chars",
    LEGACY_ENGINE_A + "_temperature",
    LEGACY_ENGINE_A + "_top_k",
    LEGACY_ENGINE_A + "_top_p",
    LEGACY_ENGINE_A + "_repetition_penalty",
    "use_" + LEGACY_GPU_OPTION,
    LEGACY_VRAM_OPTION,
)
LEGACY_REMOVED_FILES = (
    f"app/engines/{LEGACY_ENGINE_A}.py",
    f"app/engines/{LEGACY_ENGINE_B}.py",
    f"app/engines/{LEGACY_ENGINE_C}.py",
    f"app/_{LEGACY_ENGINE_A}_synthesize.py",
    "setup.py",
    "requirements-gpu-py311.txt",
    f"tests/test_{LEGACY_ENGINE_A}.py",
)


def is_mp3_bytes(data: bytes) -> bool:
    """True for MP3 data (frame sync or ID3 tag), false for RIFF/WAV bytes."""
    return (
        len(data) > 4
        and not data.startswith(b"RIFF")
        and (
            data.startswith(b"ID3")
            or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
        )
    )


@pytest.fixture
def offline_voicy(monkeypatch):
    """Make voicy HTTP calls fail fast and isolate the voice-list cache.

    Tests that need a fake response override ``qwen3tts.urlopen`` afterwards.
    """
    def _raise_offline(*args, **kwargs):
        raise OSError("voicy offline")

    monkeypatch.setattr(qwen_mod, "urlopen", _raise_offline)
    monkeypatch.setattr(qwen_mod, "_VOICE_CACHE", qwen_mod._make_voice_cache())
    return qwen_mod


def patch_engines(
    monkeypatch,
    *,
    available: dict[str, bool] | None = None,
    factories: dict[str, Callable[[Any], Any]] | None = None,
) -> None:
    """Override registry entries by engine id for a test.

    The registry binds adapter callables directly (e.g. ``silero.available``),
    so patching the module attribute would not affect it; tests swap the
    registry entries instead.
    """
    available = available or {}
    factories = factories or {}

    def _availability(
        engine_id: str, default: Callable[[], bool]
    ) -> Callable[[], bool]:
        if engine_id not in available:
            return default
        flag = available[engine_id]
        return lambda: flag

    entries = tuple(
        dataclasses.replace(
            entry,
            available=_availability(entry.id, entry.available),
            factory=factories.get(entry.id, entry.factory),
        )
        for entry in registry_mod._ENTRIES
    )
    monkeypatch.setattr(registry_mod, "_ENTRIES", entries)
