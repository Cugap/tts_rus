from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import job_runner, main, text_processing
from app.engines import EngineCapabilities, EngineRequest
from app.engines.xtts import XTTS_DEFAULT_SPEAKER, resolve_speaker_wav
from app.models import JobStatus
from app.storage import init_db


class FakeEngine:
    id = "fake_tts"
    device = "cpu"
    capabilities = EngineCapabilities(
        max_chars=300,
        streaming=False,
        stress_marks="none",
        cloning=False,
        needs_gpu=False,
        supports_gpu=False,
        license="test",
        owns_retry=False,
    )

    def __init__(self, request: EngineRequest | None = None) -> None:
        self.request = request

    def voices(self):
        return []

    def synthesize(self, text: str, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(f"FAKE_MP3:{len(text)}".encode("utf-8"))


def test_api_create_job_and_get_status(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "jobs_test.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "uploads").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main.settings, "db_path", db_path)
    monkeypatch.setattr(main.settings, "output_dir", output_dir)
    monkeypatch.setattr(main.settings, "concat_enabled", False)
    monkeypatch.setattr(job_runner, "create", lambda name, request: FakeEngine(request))
    monkeypatch.setattr(job_runner, "resolve_auto", lambda request: FakeEngine(request))
    monkeypatch.setattr(text_processing, "get_accentizer", lambda: False)

    init_db()
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())

    with TestClient(main.app) as client:
        book_text = (
            "Глава 1\n"
            "Это первая глава. Тут немного текста для синтеза.\n\n"
            "Глава 2\n"
            "Это вторая глава. Еще немного текста.\n"
        )
        response = client.post(
            "/jobs",
            files={"file": ("book.txt", book_text.encode("utf-8"), "text/plain")},
            data={"speaker_id": "1", "speed": "1.0", "use_gpu": "false"},
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]

        # Wait for background queue completion in test environment.
        main.runner._queue.join()

        status_resp = client.get(f"/jobs/{job_id}")
        assert status_resp.status_code == 200
        job_data = status_resp.json()
        assert job_data["status"] == JobStatus.DONE.value
        assert job_data["progress"] == 1.0
        assert job_data["meta"]["engine"] == "fake_tts"
        assert Path(job_data["output_dir"]).name == "book"

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Конвертер книги в аудио" in ui_resp.text

    out_job_dir = output_dir / "book"
    manifest_path = out_job_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["chapters"]) == 2
    assert len(manifest["files"]) >= 2

    for item in manifest["files"]:
        chapter = item["chapter"]
        part = item["part"]
        sub_part = item.get("sub_part", 0)
        filename = item["file"]
        if sub_part:
            assert filename == f"chapter_{chapter:03d}_part_{part:03d}_{sub_part:03d}.mp3"
        else:
            assert filename == f"chapter_{chapter:03d}_part_{part:03d}.mp3"
        generated = out_job_dir / filename
        assert generated.exists()


def test_tts_engine_resolve_speaker_wav(tmp_path: Path) -> None:
    custom = tmp_path / "my_voice.wav"
    custom.write_bytes(b"\x00" * 100)
    assert resolve_speaker_wav(str(custom)) == str(custom)

    if not XTTS_DEFAULT_SPEAKER.exists():
        pytest.skip(f"Default XTTS speaker WAV not found: {XTTS_DEFAULT_SPEAKER}")
    assert resolve_speaker_wav("default") == str(XTTS_DEFAULT_SPEAKER)
