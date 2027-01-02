"""Tests for JobRunner on top of the app.engines layer."""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import job_runner, main, text_processing
from app.config import settings
from app.engines import EngineCapabilities, EngineRequest, EngineUnavailable
from app.models import JobPayload, JobStatus
from app.storage import get_job, init_db, insert_job, update_job
from conftest import patch_engines

_THREE_CHUNK_BOOK = (
    "Глава 1\n"
    "Первое предложение. Второе предложение. Третье предложение.\n"
)
_PLAN_FILES = [
    "chapter_001_part_001.mp3",
    "chapter_001_part_002.mp3",
    "chapter_001_part_003.mp3",
]
_CHUNK_TEXTS = [
    "Первое предложение.",
    "Второе предложение.",
    "Третье предложение.",
]


def _caps(**overrides) -> EngineCapabilities:
    base = {
        "max_chars": 300,
        "streaming": False,
        "stress_marks": "none",
        "cloning": False,
        "needs_gpu": False,
        "supports_gpu": False,
        "license": "test",
        "owns_retry": False,
    }
    base.update(overrides)
    return EngineCapabilities(**base)


class RecordingEngine:
    id = "fake_tts"
    device = "cpu"
    capabilities = _caps(max_chars=30)

    def __init__(self, request: EngineRequest) -> None:
        self.request = request
        self.calls: list[tuple[str, Path]] = []

    def voices(self):
        return []

    def synthesize(self, text: str, out_path: Path) -> None:
        self.calls.append((text, out_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\xff\xf3FAKE_MP3:" + text.encode("utf-8"))


def _setup_settings(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    db_path = tmp_path / "jobs_test.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "uploads").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "output_dir", output_dir)
    monkeypatch.setattr(settings, "concat_enabled", False)
    monkeypatch.setattr(text_processing, "get_accentizer", lambda: False)
    # Tenacity backoff is irrelevant for logic tests — make retries immediate.
    monkeypatch.setattr(
        job_runner,
        "wait_exponential",
        lambda *a, **kw: (lambda retry_state: 0),
    )
    init_db()
    return db_path, output_dir


def test_runner_passes_raw_chunks_and_writes_mp3_via_tmp_path(tmp_path: Path, monkeypatch) -> None:
    _, output_dir = _setup_settings(tmp_path, monkeypatch)
    created: list[RecordingEngine] = []

    def fake_resolve(request: EngineRequest) -> RecordingEngine:
        engine = RecordingEngine(request)
        created.append(engine)
        return engine

    monkeypatch.setattr(job_runner, "resolve_auto", fake_resolve)

    source = tmp_path / "book.txt"
    source.write_text(
        "Глава 1\n"
        "Привет—мир. 123 Привет. Мир. Ещё немного текста для проверки "
        "нарезки по лимиту движка, чтобы кусков было несколько.\n",
        encoding="utf-8",
    )
    job_id = "test-raw-chunks"
    insert_job(
        job_id=job_id,
        source_path=str(source),
        output_dir=str(output_dir),
        voice="ru-RU-DmitryNeural",
        speed=1.25,
        use_gpu=False,
    )
    payload = JobPayload(
        job_id=job_id,
        source_path=source,
        output_dir=output_dir,
        engine="auto",
        voice="ru-RU-DmitryNeural",
        speed=1.25,
        use_gpu=False,
        concat=False,
    )

    runner = job_runner.JobRunner()
    runner._process_job(payload)

    job = get_job(job_id)
    assert job is not None
    assert job["status"] == JobStatus.DONE.value

    assert len(created) == 1
    engine = created[0]
    assert engine.request.voice == "ru-RU-DmitryNeural"
    assert engine.request.speed == 1.25
    assert engine.request.use_gpu is False
    assert engine.request.options == {}

    received_texts = [text for text, _ in engine.calls]
    assert received_texts
    assert all(len(text) <= 30 for text in received_texts)
    # Raw chunks: numbers/punctuation/stress marks are NOT applied by the runner.
    assert any("123" in text for text in received_texts)
    assert not any("сто двадцать три" in text for text in received_texts)
    assert any("—" in text for text in received_texts)
    assert not any(" — " in text for text in received_texts)
    assert not any("  " in text for text in received_texts)

    # Temporary files keep the .mp3 suffix (".tmp.mp3") and are renamed away.
    for _, out_path in engine.calls:
        assert out_path.suffix == ".mp3"
        assert out_path.name.endswith(".tmp.mp3")
        assert not out_path.exists()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["engine"] == "fake_tts"
    assert manifest["device"] == "cpu"
    assert manifest["chunk_size"] == 30
    assert manifest["speaker"] == "ru-RU-DmitryNeural"
    assert len(manifest["files"]) == len(received_texts)

    expected_hashes = {
        hashlib.sha256(text.encode("utf-8")).hexdigest() for text in received_texts
    }
    assert {entry["text_sha256"] for entry in manifest["files"]} == expected_hashes

    for entry in manifest["files"]:
        out_file = output_dir / entry["file"]
        assert out_file.exists()
        assert out_file.read_bytes().startswith(b"\xff\xf3FAKE_MP3:")
    assert not list(output_dir.glob("*.tmp.mp3"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _start_three_chunk_job(
    tmp_path: Path, monkeypatch, job_id: str, *, concat: bool = False
) -> tuple[job_runner.JobRunner, JobPayload, Path, list[RecordingEngine]]:
    _, output_dir = _setup_settings(tmp_path, monkeypatch)
    created: list[RecordingEngine] = []

    def fake_resolve(request: EngineRequest) -> RecordingEngine:
        engine = RecordingEngine(request)
        created.append(engine)
        return engine

    monkeypatch.setattr(job_runner, "resolve_auto", fake_resolve)
    source = tmp_path / "book.txt"
    source.write_text(_THREE_CHUNK_BOOK, encoding="utf-8")
    insert_job(
        job_id=job_id,
        source_path=str(source),
        output_dir=str(output_dir),
        voice="default",
        speed=1.0,
        use_gpu=False,
        concat=concat,
        meta={"engine": "auto"},
    )
    payload = JobPayload(
        job_id=job_id,
        source_path=source,
        output_dir=output_dir,
        engine="auto",
        voice="default",
        speed=1.0,
        use_gpu=False,
        concat=concat,
    )
    runner = job_runner.JobRunner()
    runner._process_job(payload)
    assert len(created) == 1
    assert len(created[0].calls) == len(_PLAN_FILES)
    created.clear()
    return runner, payload, output_dir, created


def _stub_ffmpeg(monkeypatch) -> dict[str, str]:
    """Replace ffmpeg concat with a stub that records the concat list."""
    recorded: dict[str, str] = {}
    monkeypatch.setattr(
        job_runner.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(args, capture_output=False, text=False, timeout=None):
        concat_list = Path(args[args.index("-i") + 1])
        recorded["list"] = concat_list.read_text(encoding="utf-8")
        Path(args[-1]).write_bytes(b"FAKE_CONCAT_MP3")
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(job_runner.subprocess, "run", fake_run)
    return recorded


def test_resume_hash_mismatch_replaces_entry_without_duplicates(
    tmp_path: Path, monkeypatch
) -> None:
    runner, payload, output_dir, created = _start_three_chunk_job(
        tmp_path, monkeypatch, "test-hash-mismatch"
    )
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [entry["file"] for entry in manifest["files"]] == _PLAN_FILES
    assert [entry["text_sha256"] for entry in manifest["files"]] == [
        _sha256(text) for text in _CHUNK_TEXTS
    ]

    tampered = json.loads(json.dumps(manifest))
    tampered["files"][1]["text_sha256"] = "0" * 64
    update_job(payload.job_id, status=JobStatus.PAUSED, meta=tampered)

    runner._process_job(payload)

    # Only the middle chunk needed regeneration.
    assert len(created) == 1
    assert [text for text, _ in created[0].calls] == [_CHUNK_TEXTS[1]]

    job = get_job(payload.job_id)
    assert job is not None
    assert job["status"] == JobStatus.DONE.value
    assert job["progress"] == 1.0
    files = job["meta"]["files"]
    assert [entry["file"] for entry in files] == _PLAN_FILES
    assert [entry["text_sha256"] for entry in files] == [
        _sha256(text) for text in _CHUNK_TEXTS
    ]
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [entry["file"] for entry in written["files"]] == _PLAN_FILES
    assert [entry["text_sha256"] for entry in written["files"]] == [
        _sha256(text) for text in _CHUNK_TEXTS
    ]


def test_resume_missing_file_regenerates_once_and_concat_has_plan_order(
    tmp_path: Path, monkeypatch
) -> None:
    recorded = _stub_ffmpeg(monkeypatch)
    runner, payload, output_dir, created = _start_three_chunk_job(
        tmp_path, monkeypatch, "test-missing-file", concat=True
    )
    monkeypatch.setattr(settings, "concat_enabled", True)
    recorded.pop("list", None)
    (output_dir / _PLAN_FILES[1]).unlink()

    runner._process_job(payload)

    # Only the missing middle chunk needed regeneration.
    assert len(created) == 1
    assert [text for text, _ in created[0].calls] == [_CHUNK_TEXTS[1]]

    job = get_job(payload.job_id)
    assert job is not None
    assert job["status"] == JobStatus.DONE.value
    assert job["progress"] == 1.0
    assert job["meta"]["concat_file"] == "book_full.mp3"
    files = job["meta"]["files"]
    assert [entry["file"] for entry in files] == _PLAN_FILES
    assert len({entry["file"] for entry in files}) == len(_PLAN_FILES)
    assert [entry["text_sha256"] for entry in files] == [
        _sha256(text) for text in _CHUNK_TEXTS
    ]
    assert recorded["list"].splitlines() == [
        f"file '{name}'" for name in _PLAN_FILES
    ]


def test_runner_uses_create_for_explicit_engine(tmp_path: Path, monkeypatch) -> None:
    _, output_dir = _setup_settings(tmp_path, monkeypatch)
    calls: list[tuple[str, EngineRequest]] = []

    def fake_create(name: str, request: EngineRequest) -> RecordingEngine:
        calls.append((name, request))
        return RecordingEngine(request)

    monkeypatch.setattr(job_runner, "create", fake_create)
    monkeypatch.setattr(
        job_runner,
        "resolve_auto",
        lambda request: (_ for _ in ()).throw(AssertionError("resolve_auto must not be called")),
    )

    source = tmp_path / "book.txt"
    source.write_text("Глава 1\nТестовый текст главы.\n", encoding="utf-8")
    job_id = "test-explicit-engine"
    insert_job(
        job_id=job_id,
        source_path=str(source),
        output_dir=str(output_dir),
        voice="default",
        speed=1.0,
        use_gpu=False,
    )
    payload = JobPayload(
        job_id=job_id,
        source_path=source,
        output_dir=output_dir,
        engine="edge",
        voice="default",
        speed=1.0,
        use_gpu=False,
        concat=False,
    )
    job_runner.JobRunner()._process_job(payload)

    assert [name for name, _ in calls] == ["edge"]
    assert calls[0][1].voice == "default"
    assert get_job(job_id)["status"] == JobStatus.DONE.value


# ── Retry policy & EngineUnavailable via the runner loop ─────────────────────


def _client_setup(tmp_path: Path, monkeypatch, engine_factory) -> TestClient:
    _setup_settings(tmp_path, monkeypatch)
    monkeypatch.setattr(
        job_runner,
        "create",
        lambda name, request: engine_factory(name, request),
    )
    monkeypatch.setattr(
        job_runner,
        "resolve_auto",
        lambda request: engine_factory("auto", request),
    )
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())
    return TestClient(main.app)


def _submit(client: TestClient, engine: str) -> str:
    response = client.post(
        "/jobs",
        files={
            "file": (
                "book.txt",
                "Глава 1\nТестовый текст главы для синтеза.\n".encode("utf-8"),
                "text/plain",
            )
        },
        data={"engine": engine, "speaker": "default", "use_gpu": "false"},
    )
    assert response.status_code == 200
    return response.json()["job_id"]


def test_runner_retries_non_retrying_engine_three_times(tmp_path: Path, monkeypatch) -> None:
    class FailingEngine:
        id = "fake_fail"
        device = "cpu"
        capabilities = _caps(owns_retry=False)
        calls = 0

        def __init__(self, request: EngineRequest) -> None:
            pass

        def voices(self):
            return []

        def synthesize(self, text: str, out_path: Path) -> None:
            FailingEngine.calls += 1
            raise RuntimeError("boom")

    with _client_setup(
        tmp_path, monkeypatch, lambda name, request: FailingEngine(request)
    ) as client:
        job_id = _submit(client, engine="fake")
        main.runner._queue.join()
        data = client.get(f"/jobs/{job_id}").json()

    assert data["status"] == JobStatus.FAILED.value
    assert data["error"] == "boom"
    assert FailingEngine.calls == 3


def test_runner_retry_recovers_for_non_retrying_engine(tmp_path: Path, monkeypatch) -> None:
    class FlakyEngine:
        id = "fake_flaky"
        device = "cpu"
        capabilities = _caps(owns_retry=False)
        calls = 0

        def __init__(self, request: EngineRequest) -> None:
            pass

        def voices(self):
            return []

        def synthesize(self, text: str, out_path: Path) -> None:
            FlakyEngine.calls += 1
            if FlakyEngine.calls < 3:
                raise RuntimeError("transient")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\xff\xf3FLAKY_MP3")

    with _client_setup(
        tmp_path, monkeypatch, lambda name, request: FlakyEngine(request)
    ) as client:
        job_id = _submit(client, engine="fake")
        main.runner._queue.join()
        data = client.get(f"/jobs/{job_id}").json()

    assert data["status"] == JobStatus.DONE.value
    assert FlakyEngine.calls == 3


def test_runner_single_attempt_for_engine_owning_retry(tmp_path: Path, monkeypatch) -> None:
    class FailingEngine:
        id = "edge"
        device = "cpu"
        capabilities = _caps(owns_retry=True)
        calls = 0

        def __init__(self, request: EngineRequest) -> None:
            pass

        def voices(self):
            return []

        def synthesize(self, text: str, out_path: Path) -> None:
            FailingEngine.calls += 1
            raise RuntimeError("edge boom")

    with _client_setup(
        tmp_path, monkeypatch, lambda name, request: FailingEngine(request)
    ) as client:
        job_id = _submit(client, engine="edge")
        main.runner._queue.join()
        data = client.get(f"/jobs/{job_id}").json()

    assert data["status"] == JobStatus.FAILED.value
    assert data["error"] == "edge boom"
    assert FailingEngine.calls == 1


@pytest.mark.parametrize("engine", ["edge", "auto"])
def test_api_job_with_default_speaker_uses_edge_default_voice(
    engine: str, tmp_path: Path, monkeypatch
) -> None:
    """POST /jobs with the form default speaker "0" must synthesize via edge.

    With Silero unavailable, auto resolves to edge; both engine=edge and
    engine=auto must treat the default speaker value as settings.edge_voice.
    """
    import edge_tts

    from app.engines import edge as edge_mod

    _setup_settings(tmp_path, monkeypatch)
    patch_engines(monkeypatch, available={"silero": False, "edge": True})
    monkeypatch.setattr(
        edge_mod,
        "edge_available_voices",
        lambda: ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"],
    )
    monkeypatch.setattr(edge_mod, "_BLACKLISTED_VOICES", {})
    monkeypatch.setattr(edge_mod, "_VOICE_NAR_STREAK", {})
    monkeypatch.setattr(
        edge_mod,
        "_CIRCUIT_BREAKER",
        edge_mod.CircuitBreaker(failure_threshold=4, recovery_timeout=120.0, window=300.0),
    )
    monkeypatch.setattr(edge_mod.settings, "edge_request_delay_ms", 0)
    monkeypatch.setattr(edge_mod.settings, "audio_validate_duration", False)
    monkeypatch.setattr(edge_mod.settings, "edge_voice", "ru-RU-DmitryNeural")

    sent: list[tuple[str, str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            self.text = text
            self.voice = voice

        async def save(self, path: str) -> None:
            sent.append((self.text, self.voice))
            Path(path).write_bytes(b"\xff\xf3FAKE_EDGE_MP3")

    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())

    with TestClient(main.app) as client:
        response = client.post(
            "/jobs",
            files={
                "file": (
                    "book.txt",
                    "Глава 1\nТестовый текст главы.\n".encode("utf-8"),
                    "text/plain",
                )
            },
            # speaker is omitted on purpose: the form default is "0".
            data={"engine": engine, "speed": "1.0", "use_gpu": "false", "concat": "false"},
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]
        main.runner._queue.join()
        data = client.get(f"/jobs/{job_id}").json()

    assert data["status"] == JobStatus.DONE.value
    assert data["meta"]["engine"] == "edge"
    assert sent, "edge synthesis was not attempted"
    assert all(voice == "ru-RU-DmitryNeural" for _, voice in sent)


def test_runner_engine_unavailable_pauses_job_without_retry(tmp_path: Path, monkeypatch) -> None:
    class UnavailableEngine:
        id = "edge"
        device = "cpu"
        capabilities = _caps(owns_retry=False)
        calls = 0

        def __init__(self, request: EngineRequest) -> None:
            pass

        def voices(self):
            return []

        def synthesize(self, text: str, out_path: Path) -> None:
            UnavailableEngine.calls += 1
            raise EngineUnavailable("Edge TTS временно недоступен: сервис Microsoft деградировал")

    with _client_setup(
        tmp_path, monkeypatch, lambda name, request: UnavailableEngine(request)
    ) as client:
        job_id = _submit(client, engine="edge")
        main.runner._queue.join()
        data = client.get(f"/jobs/{job_id}").json()

    assert data["status"] == JobStatus.PAUSED.value
    assert "недоступен" in data["error"]
    assert UnavailableEngine.calls == 1
