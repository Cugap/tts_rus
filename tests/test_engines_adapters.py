"""Tests for the engine adapters in app/engines (edge)."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.engines import EngineRequest, EngineUnavailable, Voice
from app.engines import edge as edge_mod


@pytest.fixture(autouse=True)
def _no_accentizer(monkeypatch):
    """Keep text normalization deterministic and offline."""
    import app.text_processing as tp

    monkeypatch.setattr(tp, "get_accentizer", lambda: False)


# ── Normalization lives inside adapters ─────────────────────────────────────


def test_prepare_text_edge_normalizes_without_accents_or_extra_pauses(monkeypatch) -> None:
    import app.text_processing as tp

    monkeypatch.setattr(tp, "get_accentizer", lambda: (_ for _ in ()).throw(AssertionError("accentizer called")))
    assert edge_mod.prepare_text("Привет. Мир—123.") == "Привет. Мир — сто двадцать три."


# ── Edge adapter ─────────────────────────────────────────────────────────────


@pytest.fixture
def edge_state(monkeypatch):
    monkeypatch.setattr(edge_mod, "_BLACKLISTED_VOICES", {})
    monkeypatch.setattr(edge_mod, "_VOICE_NAR_STREAK", {})
    monkeypatch.setattr(
        edge_mod,
        "_fetch_service_voices",
        lambda: ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"],
    )
    monkeypatch.setattr(edge_mod, "_VOICE_CACHE", edge_mod._make_voice_cache())
    monkeypatch.setattr(
        edge_mod,
        "_CIRCUIT_BREAKER",
        edge_mod.CircuitBreaker(failure_threshold=4, recovery_timeout=120.0, window=300.0),
    )
    monkeypatch.setattr(edge_mod.settings, "edge_request_delay_ms", 0)
    monkeypatch.setattr(edge_mod.settings, "audio_validate_duration", False)
    return edge_mod


def _install_fake_communicate(monkeypatch) -> list[tuple[str, str]]:
    import edge_tts

    sent: list[tuple[str, str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            self.text = text
            self.voice = voice

        async def save(self, path: str) -> None:
            sent.append((self.text, self.voice))
            Path(path).write_bytes(b"\xff\xf3FAKE_EDGE_MP3")

    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    return sent


def test_edge_synthesize_normalizes_text_and_writes_mp3(tmp_path: Path, monkeypatch, edge_state) -> None:
    sent = _install_fake_communicate(monkeypatch)
    engine = edge_mod.EdgeEngine(
        EngineRequest(voice="ru-RU-DmitryNeural", speed=1.0, use_gpu=False)
    )
    out_path = tmp_path / "out.mp3"

    engine.synthesize("Привет. Мир—123.", out_path)

    assert engine.id == "edge"
    assert sent == [("Привет. Мир — сто двадцать три.", "ru-RU-DmitryNeural")]
    assert out_path.read_bytes() == b"\xff\xf3FAKE_EDGE_MP3"


@pytest.mark.parametrize("voice", ["", "0", " 0 ", "default", None])
def test_edge_default_voice_aliases_use_settings_edge_voice(
    voice: str | None, tmp_path: Path, monkeypatch, edge_state
) -> None:
    """The job form defaults speaker to "0"; edge must treat it as its default voice."""
    sent = _install_fake_communicate(monkeypatch)
    monkeypatch.setattr(edge_mod.settings, "edge_voice", "ru-RU-SvetlanaNeural")

    engine = edge_mod.EdgeEngine(
        EngineRequest(voice=voice, speed=1.0, use_gpu=False)  # type: ignore[arg-type]
    )
    out_path = tmp_path / "out.mp3"

    engine.synthesize("Привет.", out_path)

    assert sent == [("Привет.", "ru-RU-SvetlanaNeural")]
    assert out_path.read_bytes() == b"\xff\xf3FAKE_EDGE_MP3"


def test_edge_explicit_voice_overrides_settings_default(
    tmp_path: Path, monkeypatch, edge_state
) -> None:
    sent = _install_fake_communicate(monkeypatch)
    monkeypatch.setattr(edge_mod.settings, "edge_voice", "ru-RU-SvetlanaNeural")

    engine = edge_mod.EdgeEngine(
        EngineRequest(voice="ru-RU-DmitryNeural", speed=1.0, use_gpu=False)
    )

    engine.synthesize("Привет.", tmp_path / "out.mp3")

    assert sent == [("Привет.", "ru-RU-DmitryNeural")]


def test_edge_open_circuit_raises_engine_unavailable(tmp_path: Path, monkeypatch, edge_state) -> None:
    import edge_tts

    called = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            called.append(True)

        async def save(self, path: str) -> None:  # pragma: no cover - must not be reached
            raise AssertionError("request must not be sent while circuit is open")

    cb = edge_mod.CircuitBreaker(failure_threshold=1, recovery_timeout=1000.0, window=1000.0)
    cb.record_failure()
    monkeypatch.setattr(edge_mod, "_CIRCUIT_BREAKER", cb)
    monkeypatch.setattr(edge_mod.settings, "edge_cb_wait_limit_s", 0.0)
    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    engine = edge_mod.EdgeEngine(
        EngineRequest(voice="ru-RU-DmitryNeural", speed=1.0, use_gpu=False)
    )

    with pytest.raises(EngineUnavailable, match="недоступен"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")
    assert called == []


def test_edge_throttling_raises_engine_unavailable(tmp_path: Path, monkeypatch, edge_state) -> None:
    import edge_tts
    from edge_tts.exceptions import NoAudioReceived

    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            pass

        async def save(self, path: str) -> None:
            raise NoAudioReceived("no audio", close_code=1006)

    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(edge_mod.settings, "edge_max_retries", 1)
    engine = edge_mod.EdgeEngine(
        EngineRequest(voice="ru-RU-DmitryNeural", speed=1.0, use_gpu=False)
    )

    with pytest.raises(EngineUnavailable, match="троттлит"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


def test_edge_voices_live_list_filters_russian(monkeypatch) -> None:
    monkeypatch.setattr(
        edge_mod,
        "edge_available_voices",
        lambda: ["ru-RU-DmitryNeural", "en-US-GuyNeural", "ru-RU-SvetlanaNeural"],
    )
    assert edge_mod.voices() == [
        Voice("ru-RU-DmitryNeural", edge_mod.EDGE_VOICE_NAMES["ru-RU-DmitryNeural"]),
        Voice("ru-RU-SvetlanaNeural", edge_mod.EDGE_VOICE_NAMES["ru-RU-SvetlanaNeural"]),
    ]


def test_edge_voices_fall_back_to_static_list(monkeypatch) -> None:
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])
    assert edge_mod.voices() == [
        Voice(voice, edge_mod.EDGE_VOICE_NAMES[voice])
        for voice in edge_mod.EDGE_DEFAULT_VOICES
    ]


def test_edge_available_voices_caches_success_forever(monkeypatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        edge_mod,
        "_fetch_known_voices",
        lambda: calls.append(1) or ["ru-RU-DmitryNeural"],
    )
    monkeypatch.setattr(edge_mod, "_VOICE_CACHE", edge_mod._make_voice_cache())

    assert edge_mod.edge_available_voices() == ["ru-RU-DmitryNeural"]
    assert edge_mod.edge_available_voices() == ["ru-RU-DmitryNeural"]
    assert calls == [1]


def test_edge_available_voices_failure_returns_empty_and_cools_down(
    monkeypatch,
) -> None:
    calls: list[int] = []

    def fail() -> list[str]:
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr(edge_mod, "_fetch_known_voices", fail)
    monkeypatch.setattr(edge_mod, "_VOICE_CACHE", edge_mod._make_voice_cache())

    assert edge_mod.edge_available_voices() == []
    assert edge_mod.edge_available_voices() == []  # within the cool-down
    assert calls == [1]
