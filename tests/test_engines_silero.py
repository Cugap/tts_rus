"""Tests for the Silero v5_6_ru engine adapter (app/engines/silero.py)."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app import text_processing as tp
from app.engines import Engine, EngineRequest, create, list_engines, resolve_auto
from app.engines import edge as edge_mod
from app.engines import hf_vits as hf_vits_mod
from app.engines import qwen3tts as qwen_mod
from app.engines import sapi as sapi_mod
from app.engines import silero as silero_mod
from app.engines import xtts as xtts_mod

EXPECTED_VOICES = ["aidar", "baya", "kseniya", "eugene", "xenia"]

PAIR_SENTENCE = (
    "На холме стоял старинный замок. На двери висел тяжёлый замок. "
    "В замке было темно и тихо. Ключ от замка так и не нашли."
)
# Verified ruaccent output for PAIR_SENTENCE (see docs/migration-spec.md §3).
RUACCENT_PAIR_OUTPUT = (
    "Н+а холм+е сто+ял стар+инный з+амок. На двер+и вис+ел тяжёлый зам+ок. "
    "В з+амке б+ыло темн+о и т+ихо. Кл+юч от замк+а т+ак и н+е нашл+и."
)
_VOWELS = "аеёиоуыэюя"


@pytest.fixture(autouse=True)
def _offline_voicy(monkeypatch) -> None:
    """Never touch the live voicy server from Silero tests (/engines lists it)."""

    def _offline(*args, **kwargs):
        raise OSError("voicy offline")

    monkeypatch.setattr(qwen_mod, "urlopen", _offline)
    monkeypatch.setattr(qwen_mod, "_VOICES_CACHE", None)
    monkeypatch.setattr(qwen_mod, "_VOICES_FAILED_AT", None)


def _stressed_vowel_index(word: str) -> int:
    """Silero semantics: number of vowels before '+' = index of stressed vowel."""
    assert word.count("+") == 1
    before = word.split("+", 1)[0].lower()
    return sum(before.count(v) for v in _VOWELS)


def _is_mp3_bytes(data: bytes) -> bool:
    return len(data) > 4 and not data.startswith(b"RIFF") and (
        data.startswith(b"ID3") or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    )


def _install_fake_model(monkeypatch, apply_tts=None, device: str = "cpu"):
    """Patch model loading with a fake model that returns torch tensors."""
    torch = pytest.importorskip("torch")
    if apply_tts is None:
        def apply_tts(text: str):
            return torch.full((max(480, len(text) * 10),), 0.2, dtype=torch.float32)

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int]] = []

        def apply_tts(self, text: str, speaker: str, sample_rate: int):
            self.calls.append((text, speaker, sample_rate))
            return apply_tts(text)

    model = FakeModel()
    monkeypatch.setattr(
        silero_mod,
        "_load_model",
        lambda model_path, use_gpu: (model, device),
    )
    return model

EXPECTED_SILERO_CAPABILITIES = {
    "max_chars": 700,
    "streaming": False,
    "stress_marks": "input",
    "cloning": False,
    "needs_gpu": False,
    "supports_gpu": True,
    "license": "CC BY-NC-SA 4.0",
    "owns_retry": False,
}


# ── Registry & /engines ──────────────────────────────────────────────────────


def test_silero_voices_and_capabilities_match_spec() -> None:
    assert silero_mod.ID == "silero"
    voices = silero_mod.voices()
    assert [voice.id for voice in voices] == EXPECTED_VOICES
    assert voices[0].id == "aidar"
    assert all(voice.name for voice in voices)

    caps = silero_mod.CAPABILITIES
    assert caps.max_chars == EXPECTED_SILERO_CAPABILITIES["max_chars"]
    assert caps.streaming is EXPECTED_SILERO_CAPABILITIES["streaming"]
    assert caps.stress_marks == EXPECTED_SILERO_CAPABILITIES["stress_marks"]
    assert caps.cloning is EXPECTED_SILERO_CAPABILITIES["cloning"]
    assert caps.needs_gpu is EXPECTED_SILERO_CAPABILITIES["needs_gpu"]
    assert caps.supports_gpu is EXPECTED_SILERO_CAPABILITIES["supports_gpu"]
    assert caps.license == EXPECTED_SILERO_CAPABILITIES["license"]
    assert caps.owns_retry is EXPECTED_SILERO_CAPABILITIES["owns_retry"]


def test_list_engines_includes_silero_with_capabilities_and_voices(monkeypatch) -> None:
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])

    engines = list_engines()

    assert list(engines) == [
        "silero", "edge", "qwen3tts", "xtts", "hf_vits_local", "sapi",
    ]
    entry = engines["silero"]
    assert entry["name"] == "Silero v5_6_ru"
    assert entry["capabilities"] == EXPECTED_SILERO_CAPABILITIES
    assert [s["id"] for s in entry["speakers"]] == EXPECTED_VOICES
    for speaker in entry["speakers"]:
        assert set(speaker) == {"id", "name"}
        assert speaker["name"]
    assert "deepspeed_available" not in entry


def test_available_requires_both_model_file_and_torch(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "v5_6_ru.pt"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: object())

    monkeypatch.setattr(silero_mod.settings, "silero_model_path", tmp_path / "missing.pt")
    assert silero_mod.available() is False

    monkeypatch.setattr(silero_mod.settings, "silero_model_path", model)
    assert silero_mod.available() is True

    monkeypatch.setattr(silero_mod, "_import_torch", lambda: None)
    assert silero_mod.available() is False


def test_engines_endpoint_lists_silero_without_torch_or_model(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(edge_mod, "edge_available_voices", lambda: [])
    monkeypatch.setattr(silero_mod.settings, "silero_model_path", tmp_path / "missing.pt")
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: None)

    assert silero_mod.available() is False
    with TestClient(main.app) as client:
        response = client.get("/engines")

    assert response.status_code == 200
    data = response.json()
    assert "silero" in data
    assert data["silero"]["capabilities"] == EXPECTED_SILERO_CAPABILITIES
    assert [s["id"] for s in data["silero"]["speakers"]] == EXPECTED_VOICES


def test_auto_prefers_silero_when_available(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "v5_6_ru.pt"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(silero_mod.settings, "silero_model_path", model)
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: object())

    created: list[EngineRequest] = []

    class FakeSilero:
        id = "silero"

        def __init__(self, request: EngineRequest) -> None:
            created.append(request)

    monkeypatch.setattr(silero_mod, "SileroEngine", FakeSilero)
    monkeypatch.setattr(edge_mod, "available", lambda: True)
    monkeypatch.setattr(
        edge_mod,
        "EdgeEngine",
        lambda request: (_ for _ in ()).throw(AssertionError("edge must not be chosen")),
    )

    engine = resolve_auto(EngineRequest(voice="0", use_gpu=False))

    assert engine.id == "silero"
    assert len(created) == 1
    assert created[0].voice == "0"


def test_auto_falls_back_to_edge_when_silero_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(silero_mod.settings, "silero_model_path", tmp_path / "missing.pt")
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: None)

    class FakeEdge:
        id = "edge"

        def __init__(self, request: EngineRequest) -> None:
            pass

    monkeypatch.setattr(edge_mod, "available", lambda: True)
    monkeypatch.setattr(edge_mod, "EdgeEngine", FakeEdge)
    for module in (xtts_mod, hf_vits_mod, sapi_mod):
        monkeypatch.setattr(module, "available", lambda: False)

    engine = resolve_auto(EngineRequest(use_gpu=False))

    assert engine.id == "edge"


# ── Text preparation: ruaccent + U+0301 → '+' ────────────────────────────────


def test_convert_stress_marks_u0301_to_silero_plus() -> None:
    assert silero_mod.convert_stress_marks("за\u0301мок") == "з+амок"
    assert silero_mod.convert_stress_marks("замо\u0301к") == "зам+ок"
    # Existing '+' marks (ruaccent format) must be left intact.
    assert silero_mod.convert_stress_marks("з+амок зам+ок") == "з+амок зам+ок"
    assert (
        silero_mod.convert_stress_marks("з+амок замо\u0301к з+амке")
        == "з+амок зам+ок з+амке"
    )


def test_prepare_text_marks_zamok_homographs_for_silero(monkeypatch) -> None:
    class FakeAccentizer:
        def process_all(self, text: str) -> str:
            assert text == PAIR_SENTENCE
            return RUACCENT_PAIR_OUTPUT

    monkeypatch.setattr(tp, "get_accentizer", lambda: FakeAccentizer())

    prepared = silero_mod.prepare_text(PAIR_SENTENCE)

    assert prepared == RUACCENT_PAIR_OUTPUT
    words = [word.strip(".,!?;:—") for word in prepared.split()]
    assert "з+амок" in words
    assert "зам+ок" in words
    assert "з+амке" in words
    # "замка": ruaccent yields "замк+а"; ticket wording "зам+ка" is equivalent
    # for Silero (both stress the final 'а' — vowel index 1).
    zamka = [word for word in words if word.replace("+", "") == "замка"]
    assert len(zamka) == 1
    assert zamka[0] in {"замк+а", "зам+ка"}
    assert _stressed_vowel_index(zamka[0]) == 1


def test_prepare_text_converts_explicit_u0301(monkeypatch) -> None:
    monkeypatch.setattr(tp, "get_accentizer", lambda: False)

    assert silero_mod.prepare_text("за\u0301мок замо\u0301к") == "з+амок зам+ок"


# ── Engine: voices, synthesis, chunking, device ──────────────────────────────


@pytest.mark.parametrize(
    ("request_voice", "expected"),
    [
        ("", "aidar"),
        ("default", "aidar"),
        ("0", "aidar"),
        ("AIDAR", "aidar"),
        (" baya ", "baya"),
        ("kseniya", "kseniya"),
        ("eugene", "eugene"),
        ("xenia", "xenia"),
    ],
)
def test_voice_aliases_resolve_to_silero_speakers(
    monkeypatch, request_voice: str, expected: str
) -> None:
    _install_fake_model(monkeypatch)
    engine = silero_mod.SileroEngine(
        EngineRequest(voice=request_voice, use_gpu=False)
    )
    assert engine.voice == expected


def test_none_voice_resolves_to_aidar(monkeypatch) -> None:
    _install_fake_model(monkeypatch)
    engine = silero_mod.SileroEngine(
        EngineRequest(voice=None, use_gpu=False)  # type: ignore[arg-type]
    )
    assert engine.voice == "aidar"


def test_unknown_voice_raises(monkeypatch) -> None:
    monkeypatch.setattr(
        silero_mod,
        "_load_model",
        lambda model_path, use_gpu: (_ for _ in ()).throw(
            AssertionError("model must not be loaded for an invalid voice")
        ),
    )
    with pytest.raises(ValueError, match="bogus"):
        silero_mod.SileroEngine(EngineRequest(voice="bogus", use_gpu=False))


def test_engine_sets_device_and_implements_protocol(monkeypatch) -> None:
    _install_fake_model(monkeypatch, device="cuda")
    engine = silero_mod.SileroEngine(EngineRequest(voice="default", use_gpu=True))
    assert isinstance(engine, Engine)
    assert engine.id == "silero"
    assert engine.device == "cuda"
    assert engine.capabilities == silero_mod.CAPABILITIES


def test_synthesize_passes_prepared_text_and_writes_mp3(
    monkeypatch, tmp_path: Path
) -> None:
    class FakeAccentizer:
        def process_all(self, text: str) -> str:
            assert text == PAIR_SENTENCE
            return RUACCENT_PAIR_OUTPUT

    monkeypatch.setattr(tp, "get_accentizer", lambda: FakeAccentizer())
    model = _install_fake_model(monkeypatch)
    engine = silero_mod.SileroEngine(EngineRequest(voice="default", use_gpu=False))
    out_path = tmp_path / "out.mp3"

    engine.synthesize(PAIR_SENTENCE, out_path)

    assert len(model.calls) == 1
    sent_text, speaker, sample_rate = model.calls[0]
    assert speaker == "aidar"
    assert sample_rate == 48000
    assert sent_text == RUACCENT_PAIR_OUTPUT
    words = [word.strip(".,!?;:—") for word in sent_text.split()]
    assert "з+амок" in words
    assert "зам+ок" in words
    assert "з+амке" in words
    assert any(word in {"замк+а", "зам+ка"} for word in words)
    assert _is_mp3_bytes(out_path.read_bytes())
    assert not list(tmp_path.glob("*.wav"))


def test_synthesize_passes_requested_voice_to_model(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tp, "get_accentizer", lambda: False)
    model = _install_fake_model(monkeypatch)
    engine = silero_mod.SileroEngine(EngineRequest(voice="baya", use_gpu=False))
    out_path = tmp_path / "out.mp3"

    engine.synthesize("Привет.", out_path)

    assert [(speaker, rate) for _, speaker, rate in model.calls] == [
        ("baya", 48000)
    ]
    assert _is_mp3_bytes(out_path.read_bytes())


def test_synthesize_long_text_splits_at_700_and_concatenates_audio(
    monkeypatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    from app.engines import audio as audio_mod

    def apply_tts(text: str):
        return torch.full((len(text) * 10,), 0.2, dtype=torch.float32)

    monkeypatch.setattr(tp, "get_accentizer", lambda: False)
    model = _install_fake_model(monkeypatch, apply_tts=apply_tts)

    captured: dict[str, int] = {}
    real_wav_to_mp3 = audio_mod.wav_to_mp3

    def spy_wav_to_mp3(out_path: Path, render) -> None:
        def wrapped(wav_path: Path) -> None:
            render(wav_path)
            with wave.open(str(wav_path), "rb") as wav_file:
                captured["frames"] = wav_file.getnframes()
                captured["rate"] = wav_file.getframerate()
                captured["channels"] = wav_file.getnchannels()

        real_wav_to_mp3(out_path, wrapped)

    monkeypatch.setattr(silero_mod, "wav_to_mp3", spy_wav_to_mp3)

    sentence = "Это предложение для проверки нарезки длинного текста."
    text = " ".join([sentence] * 20)
    assert len(text) > 700

    engine = silero_mod.SileroEngine(EngineRequest(voice="aidar", use_gpu=False))
    out_path = tmp_path / "long.mp3"
    engine.synthesize(text, out_path)

    assert len(model.calls) >= 2
    assert all(len(sent) <= 700 for sent, _, _ in model.calls)
    expected_frames = sum(len(sent) * 10 for sent, _, _ in model.calls)
    assert captured["frames"] == expected_frames
    assert captured["frames"] > max(len(sent) * 10 for sent, _, _ in model.calls)
    assert captured["rate"] == 48000
    assert captured["channels"] == 1
    assert _is_mp3_bytes(out_path.read_bytes())
    assert not list(tmp_path.glob("*.wav"))


def test_load_model_selects_cuda_only_when_requested_and_available(
    tmp_path: Path, monkeypatch
) -> None:
    model_path = tmp_path / "v5_6_ru.pt"
    model_path.write_bytes(b"fake model")
    state = {"cuda": True, "loaded": None, "device": None}

    class FakeModel:
        def to(self, device):
            state["device"] = device
            return self

    class FakePackageImporter:
        def __init__(self, path: str) -> None:
            state["loaded"] = path

        def load_pickle(self, package: str, name: str):
            assert (package, name) == ("tts_models", "model")
            return FakeModel()

    fake_torch = SimpleNamespace(
        package=SimpleNamespace(PackageImporter=FakePackageImporter),
        cuda=SimpleNamespace(is_available=lambda: state["cuda"]),
        device=lambda value: value,
    )
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: fake_torch)

    model, device = silero_mod._load_model(model_path, use_gpu=True)
    assert isinstance(model, FakeModel)
    assert device == "cuda"
    assert state["device"] == "cuda"
    assert state["loaded"] == str(model_path)

    state["cuda"] = False
    _, device = silero_mod._load_model(model_path, use_gpu=True)
    assert device == "cpu"
    assert state["device"] == "cpu"

    state["cuda"] = True
    _, device = silero_mod._load_model(model_path, use_gpu=False)
    assert device == "cpu"


def test_load_model_raises_when_torch_or_model_missing(
    tmp_path: Path, monkeypatch
) -> None:
    model_path = tmp_path / "v5_6_ru.pt"
    model_path.write_bytes(b"fake model")

    monkeypatch.setattr(silero_mod, "_import_torch", lambda: None)
    with pytest.raises(RuntimeError, match="PyTorch"):
        silero_mod._load_model(model_path, use_gpu=False)

    monkeypatch.setattr(
        silero_mod,
        "_import_torch",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="модел"):
        silero_mod._load_model(tmp_path / "missing.pt", use_gpu=False)


def test_create_explicit_silero_instance(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "v5_6_ru.pt"
    model_path.write_bytes(b"fake model")
    monkeypatch.setattr(silero_mod.settings, "silero_model_path", model_path)
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: object())
    _install_fake_model(monkeypatch)

    engine = create("silero", EngineRequest(voice="baya", use_gpu=False))

    assert isinstance(engine, silero_mod.SileroEngine)
    assert isinstance(engine, Engine)
    assert engine.id == "silero"
    assert engine.voice == "baya"


def test_create_explicit_silero_unavailable_raises(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(silero_mod.settings, "silero_model_path", tmp_path / "missing.pt")
    monkeypatch.setattr(silero_mod, "_import_torch", lambda: None)

    with pytest.raises(RuntimeError, match="silero"):
        create("silero", EngineRequest(use_gpu=False))


def test_runner_auto_uses_silero_and_writes_valid_mp3_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("torch")
    from app import job_runner
    from app.config import settings
    from app.models import JobPayload, JobStatus
    from app.storage import get_job, init_db, insert_job

    db_path = tmp_path / "jobs.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "output_dir", output_dir)
    monkeypatch.setattr(settings, "concat_enabled", False)
    monkeypatch.setattr(tp, "get_accentizer", lambda: False)
    monkeypatch.setattr(silero_mod, "available", lambda: True)
    monkeypatch.setattr(
        job_runner,
        "wait_exponential",
        lambda *args, **kwargs: (lambda retry_state: 0),
    )
    model = _install_fake_model(monkeypatch)

    source = tmp_path / "book.txt"
    sentence = "Это предложение для проверки нарезки длинного текста."
    source.write_text("Глава 1\n" + " ".join([sentence] * 20), encoding="utf-8")
    job_id = "silero-runner-auto"
    init_db()
    insert_job(
        job_id=job_id,
        source_path=str(source),
        output_dir=str(output_dir),
        voice="0",
        speed=1.0,
        use_gpu=False,
    )
    payload = JobPayload(
        job_id=job_id,
        source_path=source,
        output_dir=output_dir,
        engine="auto",
        voice="0",
        speed=1.0,
        use_gpu=False,
        concat=False,
    )

    job_runner.JobRunner()._process_job(payload)

    job = get_job(job_id)
    assert job is not None
    assert job["status"] == JobStatus.DONE.value
    assert job["meta"]["engine"] == "silero"
    assert job["meta"]["chunk_size"] == 700
    assert len(job["meta"]["files"]) >= 2

    assert len(model.calls) == len(job["meta"]["files"])
    assert all(len(sent) <= 700 for sent, _, _ in model.calls)
    assert {speaker for _, speaker, _ in model.calls} == {"aidar"}
    for entry in job["meta"]["files"]:
        data = (output_dir / entry["file"]).read_bytes()
        assert _is_mp3_bytes(data)
    assert not list(output_dir.glob("*.tmp.mp3"))
    assert not list(output_dir.glob("*.wav"))


# ── Real model smoke test ────────────────────────────────────────────────────


@pytest.mark.slow
def test_silero_real_model_smoke(tmp_path: Path) -> None:
    if not silero_mod.available():
        pytest.skip("torch and/or Silero model file not available")

    repo_root = Path(__file__).resolve().parent.parent
    content = (repo_root / "book_example" / "smoke_short.txt").read_text(
        encoding="utf-8"
    )
    text = "Галактика в огне."
    assert text in content

    engine = silero_mod.SileroEngine(EngineRequest(voice="aidar", use_gpu=False))
    out_path = tmp_path / "smoke.mp3"
    engine.synthesize(text, out_path)

    data = out_path.read_bytes()
    assert len(data) > 2000
    assert _is_mp3_bytes(data)
    assert not data.startswith(b"RIFF")
    assert not list(tmp_path.glob("*.wav"))

    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        result = subprocess.run(
            [
                ffprobe, "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(out_path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            assert float(result.stdout.strip()) > 0.3
