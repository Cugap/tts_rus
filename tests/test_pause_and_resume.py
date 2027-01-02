from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import job_runner, main, text_processing
from app.config import settings
from app.engines import EngineCapabilities, EngineRequest, EngineUnavailable
from app.models import JobStatus
from app.storage import init_db


def _edge_like_capabilities() -> EngineCapabilities:
    return EngineCapabilities(
        max_chars=2500,
        streaming=False,
        stress_marks="none",
        cloning=False,
        needs_gpu=False,
        supports_gpu=False,
        license="Microsoft Edge TTS (сервис)",
        owns_retry=True,
    )


class FakeCircuitBrokenEngine:
    """Fake engine whose every synthesis hits an OPEN circuit breaker."""

    id = "edge"
    device = "cpu"
    capabilities = _edge_like_capabilities()

    def __init__(self, request: EngineRequest | None = None) -> None:
        pass

    def voices(self):
        return []

    def synthesize(self, text: str, out_path: Path) -> None:
        raise EngineUnavailable(
            "Edge TTS временно недоступен: сервис Microsoft деградировал"
        )


class FakeFlakyEngine:
    """Fake engine that fails once, then works (for FAILED → resume test)."""

    id = "edge"
    device = "cpu"
    capabilities = _edge_like_capabilities()
    calls: int = 0

    def __init__(self, request: EngineRequest | None = None) -> None:
        pass

    def voices(self):
        return []

    def synthesize(self, text: str, out_path: Path) -> None:
        FakeFlakyEngine.calls += 1
        if FakeFlakyEngine.calls == 1:
            raise RuntimeError("boom")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(f"FAKE_MP3:{len(text)}".encode("utf-8"))


def _setup(tmp_path, monkeypatch, engine_cls) -> TestClient:
    db_path = tmp_path / "jobs_test.db"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "uploads").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main.settings, "db_path", db_path)
    monkeypatch.setattr(main.settings, "output_dir", output_dir)
    monkeypatch.setattr(main.settings, "concat_enabled", False)
    monkeypatch.setattr(
        job_runner, "create", lambda name, request: engine_cls(request)
    )
    monkeypatch.setattr(
        job_runner, "resolve_auto", lambda request: engine_cls(request)
    )
    monkeypatch.setattr(text_processing, "get_accentizer", lambda: False)

    init_db()
    monkeypatch.setattr(main, "runner", job_runner.JobRunner())
    return TestClient(main.app)


def _submit_book(client: TestClient) -> str:
    response = client.post(
        "/jobs",
        files={"file": ("book.txt", "Глава 1\nТестовый текст главы.\n".encode("utf-8"), "text/plain")},
        data={"engine": "edge", "speaker": "ru-RU-DmitryNeural", "use_gpu": "false"},
    )
    assert response.status_code == 200
    return response.json()["job_id"]


def test_circuit_open_pauses_job_not_fails(tmp_path, monkeypatch) -> None:
    with _setup(tmp_path, monkeypatch, FakeCircuitBrokenEngine) as client:
        job_id = _submit_book(client)
        main.runner._queue.join()

        job_data = client.get(f"/jobs/{job_id}").json()
        assert job_data["status"] == JobStatus.PAUSED.value
        assert "недоступен" in job_data["error"]

        # A paused job is resumable via the endpoint
        res = client.post(f"/jobs/{job_id}/resume")
        assert res.status_code == 200
        # Дожидаемся, пока background-поток обработает повторный payload —
        # иначе он «выстрелит» в следующем тесте, когда движок уже
        # подменён другим фейком. Фейковый движок снова упирается в цепь,
        # так что джоб проходит running → paused.
        import time
        for _ in range(50):
            if client.get(f"/jobs/{job_id}").json()["status"] == JobStatus.RUNNING.value:
                break
            time.sleep(0.1)
        for _ in range(50):
            if client.get(f"/jobs/{job_id}").json()["status"] == JobStatus.PAUSED.value:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("resumed job did not pause again in time")
        main.runner._queue.join()


def test_failed_job_can_be_resumed_from_manifest(tmp_path, monkeypatch) -> None:
    FakeFlakyEngine.calls = 0
    with _setup(tmp_path, monkeypatch, FakeFlakyEngine) as client:
        job_id = _submit_book(client)
        main.runner._queue.join()

        job_data = client.get(f"/jobs/{job_id}").json()
        assert job_data["status"] == JobStatus.FAILED.value
        assert job_data["error"] == "boom"
        assert FakeFlakyEngine.calls == 1

        # Resume endpoint accepts failed jobs and continues generation
        res = client.post(f"/jobs/{job_id}/resume")
        assert res.status_code == 200

        import time
        # Ждём, пока resume реально стартует (status уходит из failed)
        for _ in range(50):
            if client.get(f"/jobs/{job_id}").json()["status"] != JobStatus.FAILED.value:
                break
            time.sleep(0.1)
        # И затем — пока не завершится
        for _ in range(50):
            job_data = client.get(f"/jobs/{job_id}").json()
            if job_data["status"] in (JobStatus.DONE.value, JobStatus.FAILED.value):
                break
            time.sleep(0.1)
        main.runner._queue.join()
        assert job_data["status"] == JobStatus.DONE.value
        assert job_data["progress"] == 1.0
