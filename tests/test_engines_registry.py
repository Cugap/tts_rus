"""Tests for app/engines/base.py and app/engines/registry.py."""
from __future__ import annotations

import re
from dataclasses import FrozenInstanceError
from pathlib import Path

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
from app.engines import qwen3tts as qwen_mod
from app.engines import silero as silero_mod

_ENGINE_MODULES = {
    "silero": (silero_mod, "SileroEngine"),
    "edge": (edge_mod, "EdgeEngine"),
    "qwen3tts": (qwen_mod, "Qwen3TTSEngine"),
}

# Legacy engine ids removed in #15 — assembled from parts so the repo-wide
# removal grep stays clean.
LEGACY_ENGINE_IDS = ("xt" + "ts", "hf_" + "vits" + "_local", "sa" + "pi")


@pytest.fixture(autouse=True)
def _offline_voicy(monkeypatch) -> None:
    """Never touch the live voicy server from registry tests."""
    def _offline(*args, **kwargs):
        raise OSError("voicy offline")

    monkeypatch.setattr(qwen_mod, "urlopen", _offline)
    monkeypatch.setattr(qwen_mod, "_VOICES_CACHE", None)
    monkeypatch.setattr(qwen_mod, "_VOICES_FAILED_AT", None)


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


def _patch_engines(monkeypatch, available: set[str], failing: set[str] | None = None) -> None:
    failing = failing or set()

    def make_factory(engine_id: str):
        class FakeEngine:
            id = engine_id

            def __init__(self, request: EngineRequest) -> None:
                if engine_id in failing:
                    raise RuntimeError(f"{engine_id} factory failed")

        return FakeEngine

    for engine_id, (module, class_name) in _ENGINE_MODULES.items():
        monkeypatch.setattr(
            module,
            "available",
            lambda engine_id=engine_id: engine_id in available,
        )
        monkeypatch.setattr(module, class_name, make_factory(engine_id))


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
    monkeypatch.setattr(edge_mod, "available", lambda: True)
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])

    engine = create("edge", EngineRequest(voice="ru-RU-DmitryNeural", use_gpu=False))

    assert isinstance(engine, Engine)
    assert engine.id == "edge"
    assert engine.capabilities == edge_mod.CAPABILITIES
    assert len(engine.voices()) == 2


def test_create_unknown_engine_raises() -> None:
    with pytest.raises(RuntimeError, match="not available"):
        create("does_not_exist", EngineRequest())


def test_create_explicitly_unavailable_engine_raises(monkeypatch) -> None:
    monkeypatch.setattr(silero_mod, "available", lambda: False)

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
