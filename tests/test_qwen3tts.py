"""Tests for the Qwen3-TTS engine adapter (voicy HTTP client)."""
from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from app.engines import (
    Engine,
    EngineRequest,
    EngineUnavailable,
    create,
    list_engines,
)
from app.engines import qwen3tts as qwen_mod
from conftest import is_mp3_bytes, patch_engines

LIVE_VOICES_PAYLOAD = {
    "object": "list",
    "default": "turgenev",
    "data": [
        {"name": "dostoevsky", "note": "медленнее", "file": "dostoevsky.wav"},
        {"name": "turgenev", "note": "основной", "file": "turgenev.wav"},
    ],
}


def _wav_bytes(duration_s: float = 0.2, sample_rate: int = 24000) -> bytes:
    """A real 16-bit mono PCM WAV, like voicy returns (24 kHz)."""
    frames = int(sample_rate * duration_s)
    samples = [
        int(8000 * math.sin(2 * math.pi * 440 * i / sample_rate))
        for i in range(frames)
    ]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def _offline_urlopen(request: Request, timeout: float | None = None):
    raise URLError("connection refused")


@pytest.fixture(autouse=True)
def _reset_voicy_cache(monkeypatch):
    """Keep the voice-list cache isolated between tests."""
    monkeypatch.setattr(qwen_mod, "_VOICE_CACHE", qwen_mod._make_voice_cache())


# ── Registry & capabilities ──────────────────────────────────────────────────


def test_qwen3tts_registered_with_capabilities_and_offline_voices(offline_voicy) -> None:
    engines = list_engines()
    assert "qwen3tts" in engines
    entry = engines["qwen3tts"]
    assert entry["capabilities"] == {
        "max_chars": 2500,
        "streaming": False,
        "stress_marks": "input",
        "cloning": True,
        "needs_gpu": False,
        "supports_gpu": False,
        "license": "Apache-2.0",
        "owns_retry": False,
    }
    assert [s["id"] for s in entry["speakers"]] == ["turgenev", "dostoevsky"]
    for speaker in entry["speakers"]:
        assert set(speaker) == {"id", "name"}


def test_create_qwen3tts_returns_engine_implementing_protocol() -> None:
    engine = create("qwen3tts", EngineRequest(voice="turgenev"))
    assert isinstance(engine, Engine)
    assert engine.id == "qwen3tts"
    assert engine.capabilities == qwen_mod.CAPABILITIES


def test_resolve_auto_never_picks_qwen3tts(monkeypatch) -> None:
    from app.engines import resolve_auto

    patch_engines(
        monkeypatch,
        available={"silero": False, "edge": False, "qwen3tts": True},
    )

    with pytest.raises(RuntimeError, match="No TTS engine"):
        resolve_auto(EngineRequest(voice="default", use_gpu=False))


# ── Synthesis: request shape & output ────────────────────────────────────────


def test_qwen3tts_synthesize_posts_raw_text_and_writes_real_mp3(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: Request, timeout: float | None = None) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(_wav_bytes())

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080/")
    monkeypatch.setattr(qwen_mod.settings, "voicy_synthesis_timeout_s", 600.0)

    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice="turgenev"))
    out_path = tmp_path / "chapter.tmp.mp3"

    text = "Привет, мир! 123 — тест."
    engine.synthesize(text, out_path)

    assert captured["url"] == "http://voicy.test:8080/v1/audio/speech"
    assert captured["method"] == "POST"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["body"] == {
        "model": "tts-1",
        "voice": "turgenev",
        "input": text,
        "response_format": "wav",
    }
    assert captured["timeout"] == 600.0
    assert is_mp3_bytes(out_path.read_bytes())
    assert not list(tmp_path.glob("*.wav"))


@pytest.mark.parametrize("voice", ["", "default", "0", "  default  ", None])
def test_qwen3tts_default_voice_aliases_use_turgenev(
    voice: str | None, tmp_path: Path, monkeypatch
) -> None:
    sent: list[dict[str, object]] = []

    def fake_urlopen(request: Request, timeout: float | None = None) -> _FakeResponse:
        sent.append(json.loads(request.data.decode("utf-8")))
        return _FakeResponse(_wav_bytes())

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice=voice))  # type: ignore[arg-type]

    engine.synthesize("Привет.", tmp_path / "out.mp3")

    assert sent[0]["voice"] == "turgenev"


def test_qwen3tts_explicit_voice_passes_through(tmp_path: Path, monkeypatch) -> None:
    sent: list[dict[str, object]] = []

    def fake_urlopen(request: Request, timeout: float | None = None) -> _FakeResponse:
        sent.append(json.loads(request.data.decode("utf-8")))
        return _FakeResponse(_wav_bytes())

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)

    for voice in ("dostoevsky", "my_voice"):
        engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice=voice))
        engine.synthesize("Привет.", tmp_path / f"{voice}.mp3")

    assert [payload["voice"] for payload in sent] == ["dostoevsky", "my_voice"]


# ── Error mapping ────────────────────────────────────────────────────────────


def test_qwen3tts_connection_refused_raises_engine_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://127.0.0.1:1")
    monkeypatch.setattr(qwen_mod.settings, "voicy_synthesis_timeout_s", 1.0)
    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice="turgenev"))

    with pytest.raises(EngineUnavailable, match="voicy"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


def test_qwen3tts_http_5xx_raises_engine_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_urlopen(request: Request, timeout: float | None = None):
        raise HTTPError(
            request.full_url, 503, "Service Unavailable", hdrs=None,
            fp=io.BytesIO(b"model overloaded"),
        )

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice="turgenev"))

    with pytest.raises(EngineUnavailable, match="503"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


def test_qwen3tts_http_4xx_raises_runtime_error(tmp_path: Path, monkeypatch) -> None:
    def fake_urlopen(request: Request, timeout: float | None = None):
        raise HTTPError(
            request.full_url, 400, "Bad Request", hdrs=None,
            fp=io.BytesIO(b'{"error":"unknown voice"}'),
        )

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice="nobody"))

    with pytest.raises(RuntimeError, match="400"):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


def test_qwen3tts_timeout_raises_engine_unavailable(tmp_path: Path, monkeypatch) -> None:
    def fake_urlopen(request: Request, timeout: float | None = None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    engine = qwen_mod.Qwen3TTSEngine(EngineRequest(voice="turgenev"))

    with pytest.raises(EngineUnavailable):
        engine.synthesize("Привет.", tmp_path / "out.mp3")


# ── Voice list: live, cache, fallback ────────────────────────────────────────


def test_qwen3tts_voices_fetches_live_list_with_default_first(
    monkeypatch,
) -> None:
    calls: list[tuple[str, float | None]] = []

    def fake_urlopen(request: Request, timeout: float | None = None) -> _FakeResponse:
        calls.append((request.full_url, timeout))
        return _FakeResponse(json.dumps(LIVE_VOICES_PAYLOAD).encode("utf-8"))

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")
    monkeypatch.setattr(qwen_mod.settings, "voicy_voices_timeout_s", 3.0)

    voices = qwen_mod.voices()

    assert calls == [("http://voicy.test:8080/v1/voices", 3.0)]
    assert [v.id for v in voices] == ["turgenev", "dostoevsky"]
    assert all(v.name for v in voices)


def test_qwen3tts_voices_includes_added_voices(monkeypatch) -> None:
    payload = {
        "object": "list",
        "default": "turgenev",
        "data": [
            {"name": "my_voice"},
            {"name": "turgenev"},
        ],
    }
    monkeypatch.setattr(
        qwen_mod,
        "urlopen",
        lambda request, timeout=None: _FakeResponse(json.dumps(payload).encode("utf-8")),
    )
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")

    assert [v.id for v in qwen_mod.voices()] == ["turgenev", "my_voice"]


def test_qwen3tts_voices_fall_back_when_service_unreachable(monkeypatch) -> None:
    monkeypatch.setattr(qwen_mod, "urlopen", _offline_urlopen)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")

    voices = qwen_mod.voices()

    assert [v.id for v in voices] == ["turgenev", "dostoevsky"]


def test_qwen3tts_voices_real_unreachable_port_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://127.0.0.1:1")
    monkeypatch.setattr(qwen_mod.settings, "voicy_voices_timeout_s", 1.0)

    voices = qwen_mod.voices()

    assert [v.id for v in voices] == ["turgenev", "dostoevsky"]


def test_qwen3tts_voices_success_is_cached(monkeypatch) -> None:
    calls = 0

    def fake_urlopen(request: Request, timeout: float | None = None) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return _FakeResponse(json.dumps(LIVE_VOICES_PAYLOAD).encode("utf-8"))

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")
    monkeypatch.setattr(qwen_mod.settings, "voicy_voices_cache_s", 60.0)

    assert [v.id for v in qwen_mod.voices()] == ["turgenev", "dostoevsky"]
    assert [v.id for v in qwen_mod.voices()] == ["turgenev", "dostoevsky"]
    assert calls == 1


def test_qwen3tts_voices_failure_is_cached_to_avoid_hammering(monkeypatch) -> None:
    calls = 0

    def fake_urlopen(request: Request, timeout: float | None = None):
        nonlocal calls
        calls += 1
        raise URLError("offline")

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")

    assert [v.id for v in qwen_mod.voices()] == ["turgenev", "dostoevsky"]
    assert [v.id for v in qwen_mod.voices()] == ["turgenev", "dostoevsky"]
    assert calls == 1


# ── Runner integration: PAUSED on outage, resume from current chunk ─────────


@pytest.mark.parametrize(
    ("failure", "error_substring"),
    [("5xx", "503"), ("refused", "connection refused")],
)
def test_runner_pauses_on_voicy_outage_and_resumes_from_current_chunk(
    failure: str, error_substring: str, tmp_path: Path, monkeypatch
) -> None:
    from fastapi.testclient import TestClient

    from app import job_runner, main
    from app.config import settings
    from app.storage import init_db

    db_path = tmp_path / "jobs.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "uploads").mkdir()
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "output_dir", output_dir)
    monkeypatch.setattr(settings, "concat_enabled", False)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")
    monkeypatch.setattr(qwen_mod.settings, "voicy_synthesis_timeout_s", 30.0)

    state: dict[str, object] = {"posts": 0, "inputs": []}

    def fake_urlopen(request: Request, timeout: float | None = None):
        method = request.get_method()
        if method == "GET":
            return _FakeResponse(json.dumps(LIVE_VOICES_PAYLOAD).encode("utf-8"))
        state["posts"] = int(state["posts"]) + 1
        payload = json.loads(request.data.decode("utf-8"))
        inputs = state["inputs"]
        assert isinstance(inputs, list)
        inputs.append(payload["input"])
        if state["posts"] == 2:
            # voicy goes down after the first chunk completed.
            if failure == "5xx":
                raise HTTPError(
                    request.full_url, 503, "Service Unavailable", hdrs=None,
                    fp=io.BytesIO(b"overloaded"),
                )
            raise URLError("connection refused")
        return _FakeResponse(_wav_bytes())

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)
    init_db()
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())

    sentence = "Это предложение для проверки возобновления синтеза речи. "
    text = "Глава 1\n" + sentence * 60

    with TestClient(main.app) as client:
        response = client.post(
            "/jobs",
            files={"file": ("book.txt", text.encode("utf-8"), "text/plain")},
            data={"engine": "qwen3tts", "speaker": "turgenev", "use_gpu": "false"},
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]

        main.runner._queue.join()
        paused = client.get(f"/jobs/{job_id}").json()
        assert paused["status"] == "paused"
        assert "voicy" in paused["error"] and error_substring in paused["error"]
        assert [f["file"] for f in paused["meta"]["files"]] == [
            "chapter_001_part_001.mp3"
        ]

        # voicy is back up: resume continues from the current chunk.
        resume = client.post(f"/jobs/{job_id}/resume")
        assert resume.status_code == 200
        main.runner._queue.join()

        done = client.get(f"/jobs/{job_id}").json()

    assert done["status"] == "done"
    assert [f["file"] for f in done["meta"]["files"]] == [
        "chapter_001_part_001.mp3",
        "chapter_001_part_002.mp3",
    ]
    assert done["meta"]["engine"] == "qwen3tts"
    # chunk 1, failed chunk 2, resumed chunk 2 — chunk 1 is not re-synthesized.
    assert state["posts"] == 3
    inputs = state["inputs"]
    assert isinstance(inputs, list)
    assert inputs[1] == inputs[2]
    assert inputs[0] != inputs[1]
    job_output_dir = Path(done["output_dir"])
    for entry in done["meta"]["files"]:
        assert is_mp3_bytes((job_output_dir / entry["file"]).read_bytes())


def test_runner_paused_before_first_chunk_resumes_requested_qwen3tts(
    tmp_path: Path, monkeypatch
) -> None:
    """A qwen3tts job paused before chunk 1 must resume as qwen3tts, not auto.

    voicy being down on the first chunk leaves no manifest yet; the requested
    engine has to survive in the job metadata so resuming does not silently
    fall back to ``auto`` (e.g. Silero) instead of the explicitly chosen
    engine.
    """
    from fastapi.testclient import TestClient

    from app import job_runner, main
    from app.config import settings
    from app.engines import EngineCapabilities, EngineRequest
    from app.storage import init_db

    db_path = tmp_path / "jobs.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "uploads").mkdir()
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "output_dir", output_dir)
    monkeypatch.setattr(settings, "concat_enabled", False)
    monkeypatch.setattr(qwen_mod.settings, "voicy_url", "http://voicy.test:8080")
    monkeypatch.setattr(qwen_mod.settings, "voicy_synthesis_timeout_s", 30.0)

    state: dict[str, object] = {"online": False, "posts": 0}

    def fake_urlopen(request: Request, timeout: float | None = None):
        method = request.get_method()
        if method == "GET":
            return _FakeResponse(json.dumps(LIVE_VOICES_PAYLOAD).encode("utf-8"))
        if not state["online"]:
            raise URLError("connection refused")
        state["posts"] = int(state["posts"]) + 1
        return _FakeResponse(_wav_bytes())

    monkeypatch.setattr(qwen_mod, "urlopen", fake_urlopen)

    # Sentinel for a wrong auto fallback: if resume drops "qwen3tts", this
    # engine runs instead and the assertions below fail.
    class AutoSentinel:
        id = "auto_sentinel"
        device = "cpu"
        capabilities = EngineCapabilities(
            max_chars=2500,
            streaming=False,
            stress_marks="none",
            cloning=False,
            needs_gpu=False,
            supports_gpu=False,
            license="test",
            owns_retry=False,
        )

        def __init__(self, request: EngineRequest) -> None:
            pass

        def voices(self):
            return []

        def synthesize(self, text: str, out_path: Path) -> None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\xff\xf3AUTO_SENTINEL")

    monkeypatch.setattr(job_runner, "resolve_auto", lambda request: AutoSentinel(request))

    init_db()
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())

    with TestClient(main.app) as client:
        response = client.post(
            "/jobs",
            files={
                "file": (
                    "book.txt",
                    "Глава 1\nТекст для проверки возобновления qwen3tts.\n".encode("utf-8"),
                    "text/plain",
                )
            },
            data={"engine": "qwen3tts", "speaker": "turgenev", "use_gpu": "false"},
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]

        main.runner._queue.join()
        paused = client.get(f"/jobs/{job_id}").json()
        assert paused["status"] == "paused"
        assert "voicy" in paused["error"]
        assert paused["meta"]["engine"] == "qwen3tts"
        assert "files" not in paused["meta"]

        # voicy is back: resume must continue with the requested engine.
        state["online"] = True
        resume = client.post(f"/jobs/{job_id}/resume")
        assert resume.status_code == 200
        main.runner._queue.join()
        done = client.get(f"/jobs/{job_id}").json()

    assert done["status"] == "done"
    assert done["meta"]["engine"] == "qwen3tts"
    assert state["posts"] == 1
    job_output_dir = Path(done["output_dir"])
    for entry in done["meta"]["files"]:
        assert is_mp3_bytes((job_output_dir / entry["file"]).read_bytes())
