"""Tests for app/engines/base.py and app/engines/registry.py."""
from __future__ import annotations

import re
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from app.engines import (
    Engine,
    EngineCapabilities,
    EngineRequest,
    EngineUnavailable,
    Voice,
    create,
    list_engines,
    resolve_auto,
)
from app.engines import edge as edge_mod
from app.engines.registry import has_engine, known_engine_ids
from conftest import LEGACY_ENGINE_IDS, patch_engines

# Never touch the live voicy server from registry tests.
pytestmark = pytest.mark.usefixtures("offline_voicy")


_CAPABILITY_FIELDS = {
    "max_chars",
    "streaming",
    "stress_marks",
    "cloning",
    "needs_gpu",
    "supports_gpu",
    "license",
    "owns_retry",
}


def _patch_engines(
    monkeypatch, available: set[str], failing: set[str] | None = None
) -> None:
    failing = failing or set()

    def make_factory(engine_id: str) -> type:
        class FakeEngine:
            id = engine_id
            device = "cpu"

            def __init__(self, request: EngineRequest) -> None:
                if engine_id in failing:
                    raise RuntimeError(f"{engine_id} factory failed")

        return FakeEngine

    engine_ids = ("silero", "edge", "qwen3tts")
    factories: dict[str, Any] = {
        engine_id: make_factory(engine_id) for engine_id in engine_ids
    }
    patch_engines(
        monkeypatch,
        available={engine_id: engine_id in available for engine_id in engine_ids},
        factories=factories,
    )


# ── Base contract ────────────────────────────────────────────────────────────


def test_engine_capabilities_is_frozen_with_expected_fields() -> None:
    caps = EngineCapabilities(
        max_chars=700,
        streaming=False,
        stress_marks="input",
        cloning=False,
        needs_gpu=False,
        supports_gpu=True,
        license="CC BY-NC-SA 4.0",
        owns_retry=False,
    )
    assert caps.max_chars == 700
    with pytest.raises(FrozenInstanceError):
        caps.max_chars = 100  # type: ignore[misc]


def test_engine_request_defaults_and_isolated_options() -> None:
    first = EngineRequest()
    second = EngineRequest()
    assert first.voice == "default"
    assert first.speed == 1.0
    assert first.use_gpu is True
    assert first.options == {}
    first.options["instruct"] = "x"
    assert second.options == {}


def test_voice_and_engine_unavailable() -> None:
    assert Voice("a", "B") == Voice("a", "B")
    err = EngineUnavailable("temporarily down")
    assert isinstance(err, Exception)
    assert str(err) == "temporarily down"


# ── /engines payload built from registry ─────────────────────────────────────


def test_list_engines_returns_registered_engines_with_capabilities_and_speakers(monkeypatch) -> None:
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])

    engines = list_engines()

    assert list(engines) == ["silero", "edge", "qwen3tts"]
    for legacy_id in LEGACY_ENGINE_IDS:
        assert legacy_id not in engines
    for engine_id, entry in engines.items():
        # /engines entries carry exactly name, capabilities and speakers.
        assert set(entry) == {"name", "capabilities", "speakers"}, engine_id
        assert isinstance(entry["name"], str) and entry["name"]
        assert set(entry["capabilities"]) == _CAPABILITY_FIELDS
        assert isinstance(entry["speakers"], list) and entry["speakers"]
        for speaker in entry["speakers"]:
            assert set(speaker) == {"id", "name"}
            assert isinstance(speaker["id"], str) and isinstance(speaker["name"], str)

    assert engines["silero"]["name"] == "Silero v5_6_ru"
    assert engines["qwen3tts"]["name"] == "Qwen3-TTS (voicy)"
    assert engines["edge"]["name"] == "Edge TTS (Microsoft Neural)"

    assert [s["id"] for s in engines["silero"]["speakers"]] == [
        "aidar", "baya", "kseniya", "eugene", "xenia",
    ]
    assert [s["id"] for s in engines["qwen3tts"]["speakers"]] == ["turgenev", "dostoevsky"]


def test_list_engines_capabilities_match_spec(monkeypatch) -> None:
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])
    caps = {engine_id: entry["capabilities"] for engine_id, entry in list_engines().items()}

    assert list(caps) == ["silero", "edge", "qwen3tts"]
    assert caps["silero"] == {
        "max_chars": 700,
        "streaming": False,
        "stress_marks": "input",
        "cloning": False,
        "needs_gpu": False,
        "supports_gpu": True,
        "license": "CC BY-NC-SA 4.0",
        "owns_retry": False,
    }
    assert caps["qwen3tts"] == {
        "max_chars": 2500,
        "streaming": False,
        "stress_marks": "input",
        "cloning": True,
        "needs_gpu": False,
        "supports_gpu": False,
        "license": "Apache-2.0",
        "owns_retry": False,
    }
    assert caps["edge"] == {
        "max_chars": 2500,
        "streaming": False,
        "stress_marks": "none",
        "cloning": False,
        "needs_gpu": False,
        "supports_gpu": False,
        "license": "Microsoft Edge TTS (сервис)",
        "owns_retry": True,
    }


# ── create() ────────────────────────────────────────────────────────────────


def test_create_returns_adapter_implementing_protocol(monkeypatch) -> None:
    patch_engines(monkeypatch, available={"edge": True})
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])

    engine = create("edge", EngineRequest(voice="ru-RU-DmitryNeural", use_gpu=False))

    assert isinstance(engine, Engine)
    assert engine.id == "edge"
    assert engine.capabilities == edge_mod.CAPABILITIES
    assert len(engine.voices()) == 2


def test_create_unknown_engine_raises() -> None:
    with pytest.raises(RuntimeError, match="not available"):
        create("does_not_exist", EngineRequest())


def test_known_engine_ids_and_has_engine() -> None:
    assert known_engine_ids() == ("silero", "edge", "qwen3tts")
    for engine_id in known_engine_ids():
        assert has_engine(engine_id) is True
    for removed_id in (*LEGACY_ENGINE_IDS, "does_not_exist"):
        assert has_engine(removed_id) is False


def test_create_explicitly_unavailable_engine_raises(monkeypatch) -> None:
    patch_engines(monkeypatch, available={"silero": False})

    with pytest.raises(RuntimeError, match="silero"):
        create("silero", EngineRequest(use_gpu=False))


# ── resolve_auto() ──────────────────────────────────────────────────────────


def test_resolve_auto_prefers_silero_then_edge(monkeypatch) -> None:
    request = EngineRequest(use_gpu=False)

    # qwen3tts is available but not in auto — it must never be chosen.
    _patch_engines(monkeypatch, {"silero", "edge", "qwen3tts"})
    assert resolve_auto(request).id == "silero"

    _patch_engines(monkeypatch, {"edge", "qwen3tts"})
    assert resolve_auto(request).id == "edge"

    _patch_engines(monkeypatch, {"qwen3tts"})
    with pytest.raises(RuntimeError, match="No TTS engine"):
        resolve_auto(request)


def test_resolve_auto_falls_through_when_factory_fails(monkeypatch) -> None:
    _patch_engines(
        monkeypatch,
        {"silero", "edge"},
        failing={"silero"},
    )
    engine = resolve_auto(EngineRequest(use_gpu=False))
    assert engine.id == "edge"


def test_resolve_auto_raises_when_no_engine_available(monkeypatch) -> None:
    _patch_engines(monkeypatch, set())
    with pytest.raises(RuntimeError, match="No TTS engine"):
        resolve_auto(EngineRequest(use_gpu=False))


def test_legacy_tts_engine_module_and_god_class_are_removed() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / "app" / "tts_engine.py").exists()

    pattern = re.compile(r"app\.tts_engine|\bTTSEngine\b|EdgeCircuitUnavailable")
    ignored = {"test_edge_tts_debug.py", "test_edge_tts_working.py", Path(__file__).name}
    for path in [
        *(repo_root / "app").rglob("*.py"),
        *(repo_root / "tests").rglob("*.py"),
    ]:
        if path.name in ignored:
            continue
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), f"stale legacy reference in {path}"
