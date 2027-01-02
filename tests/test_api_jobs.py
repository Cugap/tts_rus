from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import job_runner, main, text_processing
from app.engines import EngineCapabilities, EngineRequest
from app.models import JobPayload, JobStatus
from app.storage import get_job, init_db, insert_job
from conftest import LEGACY_ENGINE_A, LEGACY_FORM_FIELDS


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


def _setup_runner(tmp_path: Path, monkeypatch, resolve=None) -> tuple[Path, Path]:
    db_path = tmp_path / "jobs_test.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "uploads").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main.settings, "db_path", db_path)
    monkeypatch.setattr(main.settings, "output_dir", output_dir)
    monkeypatch.setattr(main.settings, "concat_enabled", False)
    monkeypatch.setattr(job_runner, "create", lambda name, request: FakeEngine(request))
    monkeypatch.setattr(
        job_runner,
        "resolve_auto",
        resolve if resolve is not None else (lambda request: FakeEngine(request)),
    )
    monkeypatch.setattr(text_processing, "get_accentizer", lambda: False)
    return db_path, output_dir


def test_api_create_job_and_get_status(tmp_path, monkeypatch) -> None:
    _setup_runner(tmp_path, monkeypatch)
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

    out_job_dir = main.settings.output_dir / "book"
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


def test_create_job_works_without_legacy_fields_and_ignores_extra_form_fields(
    tmp_path, monkeypatch
) -> None:
    requests: list[EngineRequest] = []

    def capture(request: EngineRequest) -> FakeEngine:
        requests.append(request)
        return FakeEngine(request)

    _setup_runner(tmp_path, monkeypatch, resolve=capture)
    init_db()
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())

    # Neither JobPayload nor the removed form fields are part of the API model.
    payload_fields = set(JobPayload.model_fields)
    assert payload_fields.isdisjoint(LEGACY_FORM_FIELDS)
    assert {"engine", "voice", "speed", "use_gpu", "concat"} <= payload_fields

    with TestClient(main.app) as client:
        response = client.post(
            "/jobs",
            files={"file": ("book.txt", "Глава 1\nТекст для синтеза.\n".encode("utf-8"), "text/plain")},
            data={
                "engine": "auto",
                "speaker": "default",
                "speed": "1.0",
                "use_gpu": "false",
                # Old clients may still send the removed fields: ignored.
                LEGACY_FORM_FIELDS[0]: "true",
                LEGACY_FORM_FIELDS[1]: "true",
            },
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]
        main.runner._queue.join()
        job_data = client.get(f"/jobs/{job_id}").json()

    assert job_data["status"] == JobStatus.DONE.value
    assert job_data["progress"] == 1.0
    assert len(requests) == 1
    assert requests[0].options == {}


def _create_old_schema_db(db_path: Path) -> None:
    """Create jobs.db with the pre-#15 schema (incl. legacy columns)."""
    legacy_a, legacy_b = LEGACY_FORM_FIELDS
    conn = sqlite3.connect(db_path)
    conn.execute(
        f"""
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            voice TEXT NOT NULL,
            speed REAL NOT NULL,
            use_gpu INTEGER NOT NULL,
            concat INTEGER NOT NULL DEFAULT 1,
            {legacy_a} INTEGER NOT NULL DEFAULT 0,
            {legacy_b} INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            progress REAL NOT NULL,
            error TEXT,
            meta_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def test_old_schema_jobs_db_opens_inserts_and_resumes(tmp_path, monkeypatch) -> None:
    db_path, output_dir = _setup_runner(tmp_path, monkeypatch)
    _create_old_schema_db(db_path)

    source = tmp_path / "old_book.txt"
    source.write_text("Глава 1\nТекст старого задания.\n", encoding="utf-8")
    old_output = output_dir / "old_book"
    old_output.mkdir(parents=True, exist_ok=True)

    legacy_a, legacy_b = LEGACY_FORM_FIELDS
    conn = sqlite3.connect(db_path)
    conn.execute(
        f"""
        INSERT INTO jobs (id, source_path, output_dir, voice, speed, use_gpu, concat,
                          {legacy_a}, {legacy_b}, status, progress, error, meta_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "old-job", str(source), str(old_output), "default", 1.0, 0, 1,
            1, 1, JobStatus.PAUSED.value, 0.0, "old pause", '{"engine": "auto"}',
        ),
    )
    conn.commit()
    conn.close()

    # Opening the old database keeps the legacy columns (no DROP COLUMN) and
    # lets new-code inserts proceed without touching them.
    init_db()
    conn = sqlite3.connect(db_path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    conn.close()
    assert set(LEGACY_FORM_FIELDS) <= columns

    # Legacy columns are no longer read into job dicts/API responses.
    old_job = get_job("old-job")
    assert old_job is not None
    assert set(LEGACY_FORM_FIELDS).isdisjoint(old_job)

    new_source = tmp_path / "new_book.txt"
    new_source.write_text("Глава 1\nНовый текст.\n", encoding="utf-8")
    insert_job(
        job_id="new-job",
        source_path=str(new_source),
        output_dir=str(output_dir / "new_book"),
        voice="default",
        speed=1.0,
        use_gpu=False,
    )
    assert get_job("new-job")["status"] == JobStatus.PENDING.value

    # An old paused job resumes through the current runner.
    runner = job_runner.JobRunner()
    monkeypatch.setattr(main, "runner", runner)
    assert runner.resume_job("old-job") is True
    runner._queue.join()

    resumed = get_job("old-job")
    assert resumed is not None
    assert resumed["status"] == JobStatus.DONE.value
    assert resumed["progress"] == 1.0


@pytest.mark.parametrize("stored_engine", [LEGACY_ENGINE_A, "unknown-engine-id"])
def test_paused_job_with_removed_or_unknown_engine_resumes_via_auto(
    stored_engine: str, tmp_path: Path, monkeypatch
) -> None:
    db_path, output_dir = _setup_runner(tmp_path, monkeypatch)
    _create_old_schema_db(db_path)

    source = tmp_path / "old_book.txt"
    source.write_text("Глава 1\nТекст старого задания.\n", encoding="utf-8")
    old_output = output_dir / "old_book"
    old_output.mkdir(parents=True, exist_ok=True)

    legacy_a, legacy_b = LEGACY_FORM_FIELDS
    conn = sqlite3.connect(db_path)
    conn.execute(
        f"""
        INSERT INTO jobs (id, source_path, output_dir, voice, speed, use_gpu, concat,
                          {legacy_a}, {legacy_b}, status, progress, error, meta_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "old-engine-job", str(source), str(old_output), "default", 1.0, 0, 1,
            1, 1, JobStatus.PAUSED.value, 0.0, "old pause",
            json.dumps({"engine": stored_engine}),
        ),
    )
    conn.commit()
    conn.close()

    def _forbidden_create(name: str, request: EngineRequest) -> FakeEngine:
        raise AssertionError(f"create() must not be called for {name!r}")

    monkeypatch.setattr(job_runner, "create", _forbidden_create)
    init_db()
    runner = job_runner.JobRunner()
    monkeypatch.setattr(main, "runner", runner)

    assert runner.resume_job("old-engine-job") is True
    runner._queue.join()

    resumed = get_job("old-engine-job")
    assert resumed is not None
    assert resumed["status"] == JobStatus.DONE.value
    assert resumed["progress"] == 1.0
    # The fallback engine resolved via auto is recorded in the manifest/meta.
    assert resumed["meta"]["engine"] == "fake_tts"
    manifest = json.loads((old_output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["engine"] == "fake_tts"
