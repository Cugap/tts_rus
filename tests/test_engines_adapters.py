"""Tests for the engine adapters in app/engines (legacy adapters + edge)."""
from __future__ import annotations

import base64
import math
import struct
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.engines import EngineRequest, EngineUnavailable, Voice
from app.engines import edge as edge_mod
from app.engines import hf_vits as hf_vits_mod
from app.engines import sapi as sapi_mod
from app.engines import xtts as xtts_mod
from app.text_processing import normalize_text_no_accents


def _write_wav(path: Path, samples: list[int], sample_rate: int = 22050) -> None:
    data = b"".join(struct.pack("<h", value) for value in samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)


def _sine(samples: int, amplitude: int = 8000, sample_rate: int = 22050) -> list[int]:
    return [
        int(amplitude * math.sin(2 * math.pi * 440 * i / sample_rate))
        for i in range(samples)
    ]


def _is_mp3(data: bytes) -> bool:
    return len(data) > 4 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0 and not data.startswith(b"RIFF")


@pytest.fixture(autouse=True)
def _no_accentizer(monkeypatch):
    """Keep text normalization deterministic and offline."""
    import app.text_processing as tp

    monkeypatch.setattr(tp, "get_accentizer", lambda: False)


# ── Normalization lives inside adapters ─────────────────────────────────────


def test_prepare_text_legacy_normalization() -> None:
    for module in (xtts_mod, hf_vits_mod, sapi_mod):
        assert module.prepare_text("Привет. Мир.") == "Привет.  Мир."
        assert module.prepare_text("Привет—мир.") == "Привет — мир."


def test_prepare_text_edge_normalizes_without_accents_or_pause_hack(monkeypatch) -> None:
    import app.text_processing as tp

    monkeypatch.setattr(tp, "get_accentizer", lambda: (_ for _ in ()).throw(AssertionError("accentizer called")))
    assert edge_mod.prepare_text("Привет. Мир—123.") == "Привет. Мир — сто двадцать три."


# ── XTTS adapter ─────────────────────────────────────────────────────────────


class _FakeXTTSModel:
    """Fast fake XTTS model writing a 16-bit mono WAV."""

    def __init__(self, fail_times: int = 0, always_fail: bool = False) -> None:
        self.fail_times = fail_times
        self.always_fail = always_fail
        self.text_lengths: list[int] = []

    def tts_to_file(self, text: str, **kwargs) -> None:
        self.text_lengths.append(len(text))
        if self.always_fail or len(self.text_lengths) <= self.fail_times:
            raise MemoryError("simulated OOM")
        _write_wav(Path(kwargs["file_path"]), _sine(int(22050 * 0.2)))


def _prepare_xtts(tmp_path: Path, monkeypatch, model: _FakeXTTSModel):
    model_dir = tmp_path / "xtts_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    speaker = tmp_path / "speaker.wav"
    speaker.write_bytes(b"\x00" * 100)
    monkeypatch.setattr(xtts_mod, "XTTS_MODEL_DIR", model_dir)
    monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})
    monkeypatch.setattr(xtts_mod, "_load_xtts_model", lambda device, **kw: model)
    monkeypatch.setattr(xtts_mod, "_memory_guard", lambda: None)
    return speaker


def test_xtts_synthesize_writes_real_mp3(tmp_path: Path, monkeypatch) -> None:
    model = _FakeXTTSModel()
    speaker = _prepare_xtts(tmp_path, monkeypatch, model)
    engine = xtts_mod.XTTSEngine(EngineRequest(voice=str(speaker), use_gpu=False))
    out_path = tmp_path / "out.mp3"

    engine.synthesize("Привет.", out_path)

    assert engine.id == "xtts"
    assert model.text_lengths == [len("Привет.")]
    assert _is_mp3(out_path.read_bytes())
    assert not list(tmp_path.glob("*.wav")) or list(tmp_path.glob("*.wav")) == [speaker]


def test_xtts_memory_error_shrinks_chunk_and_retries(tmp_path: Path, monkeypatch) -> None:
    model = _FakeXTTSModel(fail_times=1)
    speaker = _prepare_xtts(tmp_path, monkeypatch, model)
    engine = xtts_mod.XTTSEngine(EngineRequest(voice=str(speaker), use_gpu=False))
    text = "а" * 299 + "."
    out_path = tmp_path / "out.mp3"

    engine.synthesize(text, out_path)

    assert model.text_lengths == [300, 210]
    assert _is_mp3(out_path.read_bytes())


def test_xtts_memory_error_raises_when_chunk_reaches_minimum(tmp_path: Path, monkeypatch) -> None:
    model = _FakeXTTSModel(always_fail=True)
    speaker = _prepare_xtts(tmp_path, monkeypatch, model)
    engine = xtts_mod.XTTSEngine(EngineRequest(voice=str(speaker), use_gpu=False))
    text = "а" * 299 + "."
    out_path = tmp_path / "out.mp3"

    with pytest.raises(MemoryError):
        engine.synthesize(text, out_path)

    assert model.text_lengths == [300, 210, 147, 102]
    assert not out_path.exists()


def test_memory_guard_raises_when_ram_is_low(monkeypatch) -> None:
    monkeypatch.setattr(
        xtts_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=100 * 1024 * 1024),
    )
    with pytest.raises(MemoryError, match="Low RAM"):
        xtts_mod._memory_guard()


def test_xtts_resolve_speaker_wav(tmp_path: Path, monkeypatch) -> None:
    custom = tmp_path / "custom.wav"
    custom.write_bytes(b"\x00" * 100)
    assert xtts_mod.resolve_speaker_wav(str(custom)) == str(custom)

    default = tmp_path / "my_voice.wav"
    default.write_bytes(b"\x00" * 100)
    monkeypatch.setattr(xtts_mod, "XTTS_DEFAULT_SPEAKER", default)
    assert xtts_mod.resolve_speaker_wav("nonexistent/speaker.wav") == str(default)


def test_xtts_resolve_speaker_wav_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(xtts_mod, "XTTS_DEFAULT_SPEAKER", tmp_path / "missing_default.wav")
    with pytest.raises(FileNotFoundError):
        xtts_mod.resolve_speaker_wav(str(tmp_path / "missing.wav"))


# ── HF VITS adapter ──────────────────────────────────────────────────────────


def _install_fake_transformers(monkeypatch):
    import torch

    created: dict[str, object] = {}

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def __call__(self, text: str, return_tensors: str = "pt") -> dict:
            self.texts.append(text)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    class _FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(sampling_rate=22050)
            self.speaker_ids: list[int | None] = []

        def to(self, device: str):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            self.speaker_ids.append(inputs.get("speaker_id"))
            n = 2205
            t = torch.arange(n, dtype=torch.float32) / 22050.0
            waveform = (0.5 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
            return SimpleNamespace(waveform=waveform)

    class _ModelFactory:
        @staticmethod
        def from_pretrained(path: str):
            model = _FakeModel()
            created["model"] = model
            return model

    class _TokenizerFactory:
        @staticmethod
        def from_pretrained(path: str):
            tokenizer = _FakeTokenizer()
            created["tokenizer"] = tokenizer
            return tokenizer

    fake_module = types.SimpleNamespace(
        AutoTokenizer=_TokenizerFactory,
        VitsModel=_ModelFactory,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    return created


def test_hf_vits_synthesize_writes_real_mp3(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "hf_vits_model"
    model_dir.mkdir()
    monkeypatch.setattr(hf_vits_mod, "HF_VITS_MODEL_DIR", model_dir)
    created = _install_fake_transformers(monkeypatch)

    engine = hf_vits_mod.HFVitsEngine(EngineRequest(voice="1", use_gpu=False))
    out_path = tmp_path / "out.mp3"
    engine.synthesize("Привет—мир.", out_path)

    assert engine.id == "hf_vits_local"
    assert created["tokenizer"].texts == ["Привет — мир."]
    assert created["model"].speaker_ids == [1]
    assert _is_mp3(out_path.read_bytes())
    assert not list(tmp_path.glob("out*.wav"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", 1), ("male", 1), ("Мужской", 1), ("0", 0), ("", 0), ("default", 0)],
)
def test_hf_vits_parse_speaker_id(value: str, expected: int) -> None:
    assert hf_vits_mod._parse_speaker_id(value) == expected


# ── SAPI adapter ─────────────────────────────────────────────────────────────


def test_sapi_synthesize_writes_real_mp3(tmp_path: Path, monkeypatch) -> None:
    out_path = tmp_path / "out.mp3"
    tmp_wav = out_path.with_suffix(".wav")
    commands: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        _write_wav(tmp_wav, _sine(int(22050 * 0.2)))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sapi_mod, "subprocess", SimpleNamespace(run=fake_run))
    engine = sapi_mod.SAPIEngine(EngineRequest(voice="default", speed=1.5, use_gpu=False))

    engine.synthesize("Привет. Мир.", out_path)

    assert engine.id == "sapi"
    script = " ".join(commands[0])
    assert "$s.Rate = 5" in script
    prepared = sapi_mod.prepare_text("Привет. Мир.")
    assert base64.b64encode(prepared.encode("utf-8")).decode("ascii") in script
    assert _is_mp3(out_path.read_bytes())
    assert not tmp_wav.exists()


def test_sapi_synthesis_error_is_raised(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        sapi_mod,
        "subprocess",
        SimpleNamespace(
            run=lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="boom")
        ),
    )
    engine = sapi_mod.SAPIEngine(EngineRequest(voice="default", use_gpu=False))
    with pytest.raises(RuntimeError, match="SAPI synthesis failed"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


# ── Edge adapter ─────────────────────────────────────────────────────────────


@pytest.fixture
def edge_state(monkeypatch):
    monkeypatch.setattr(edge_mod, "_BLACKLISTED_VOICES", {})
    monkeypatch.setattr(edge_mod, "_VOICE_NAR_STREAK", {})
    monkeypatch.setattr(
        edge_mod,
        "_KNOWN_VOICES",
        ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"],
    )
    monkeypatch.setattr(edge_mod, "_VOICE_LIST_FAILED_AT", 0.0)
    monkeypatch.setattr(
        edge_mod,
        "_CIRCUIT_BREAKER",
        edge_mod.CircuitBreaker(failure_threshold=4, recovery_timeout=120.0, window=300.0),
    )
    monkeypatch.setattr(edge_mod.settings, "edge_request_delay_ms", 0)
    monkeypatch.setattr(edge_mod.settings, "audio_validate_duration", False)
    return edge_mod


def test_edge_synthesize_normalizes_text_and_writes_mp3(tmp_path: Path, monkeypatch, edge_state) -> None:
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
    engine = edge_mod.EdgeEngine(
        EngineRequest(voice="ru-RU-DmitryNeural", speed=1.0, use_gpu=False)
    )
    out_path = tmp_path / "out.mp3"

    engine.synthesize("Привет. Мир—123.", out_path)

    assert engine.id == "edge"
    assert sent == [("Привет. Мир — сто двадцать три.", "ru-RU-DmitryNeural")]
    assert out_path.read_bytes() == b"\xff\xf3FAKE_EDGE_MP3"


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
