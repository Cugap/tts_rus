from __future__ import annotations

import hashlib
import json
import queue as _queue_module
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from queue import Queue

from loguru import logger
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import settings
from app.engines import EngineRequest, EngineUnavailable
from app.engines.registry import create, has_engine, resolve_auto
from app.models import JobStatus, JobPayload, ShutdownRequested
from app.storage import get_job, insert_job, update_job
from app.text_processing import load_chapters, split_text_safely


def _retryable_exception(exc: BaseException) -> bool:
    """EngineUnavailable is transient — pause the job instead of retrying."""
    return not isinstance(exc, EngineUnavailable)


def _normalize_engine_name(engine_name: str) -> str:
    """Fall back to ``auto`` for engine ids that are no longer registered.

    Old jobs.db files may store engine ids removed in #15 (or any unknown id).
    They must still resume: fall back to ``auto`` with a warning; existing
    chunks regenerate once because text hashes no longer match (§2.4).
    """
    if engine_name != "auto" and not has_engine(engine_name):
        logger.warning(
            f"Engine '{engine_name}' is not registered — falling back to auto"
        )
        return "auto"
    return engine_name


def _chunk_filename(chapter_num: int, part_num: int, sub_part_num: int) -> str:
    if sub_part_num:
        return f"chapter_{chapter_num:03d}_part_{part_num:03d}_{sub_part_num:03d}.mp3"
    return f"chapter_{chapter_num:03d}_part_{part_num:03d}.mp3"


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JobRunner:
    def __init__(self) -> None:
        self._queue: Queue[JobPayload] = Queue()
        self._shutdown_requested = False
        self._cancelled_jobs: set[str] = set()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def submit(
        self, source_path: Path, engine: str, voice: str, speed: float,
        use_gpu: bool, concat: bool = True,
    ) -> str:
        job_id = str(uuid.uuid4())
        output_dir = self._allocate_output_dir(source_path.stem)

        insert_job(
            job_id=job_id,
            source_path=str(source_path),
            output_dir=str(output_dir),
            voice=voice,
            speed=speed,
            use_gpu=use_gpu,
            concat=concat,
            # Persist the requested engine so resume_job can restore it even
            # when the job paused before the first chunk (no manifest yet).
            meta={"engine": engine},
        )

        payload = JobPayload(
            job_id=job_id,
            source_path=source_path,
            output_dir=output_dir,
            engine=engine,
            voice=voice,
            speed=speed,
            use_gpu=use_gpu,
            concat=concat,
        )
        self._queue.put(payload)
        logger.info(f"Job {job_id} submitted and added to queue.")
        return job_id

    def shutdown(self) -> None:
        """Request graceful shutdown after the current chunk finishes."""
        self._shutdown_requested = True
        logger.info("JobRunner shutdown requested — will finish current chunk")

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running/pending job. Returns True if the job was running."""
        self._cancelled_jobs.add(job_id)
        logger.info(f"Job {job_id} cancelled by user")
        return True

    def resume_job(self, job_id: str) -> bool:
        """Resume an interrupted job by re-queuing it.

        Returns True if the job was queued for resume, False if resume is
        impossible (missing source file, job not in a resumable state, etc.).
        """
        job = get_job(job_id)
        if job is None:
            logger.warning(f"resume_job: job {job_id} not found")
            return False

        if job["status"] not in (
            JobStatus.PENDING.value,
            JobStatus.RUNNING.value,
            JobStatus.PAUSED.value,
            JobStatus.FAILED.value,
        ):
            logger.warning(f"resume_job: job {job_id} has status {job['status']}, not resumable")
            return False

        source_path = Path(job["source_path"])
        if not source_path.exists():
            logger.warning(f"resume_job: source file missing for {job_id}: {source_path}")
            update_job(job_id, status=JobStatus.FAILED, error="Source file deleted — cannot resume")
            return False

        meta = job.get("meta", {})
        engine_name = _normalize_engine_name(meta.get("engine", "auto") or "auto")
        voice = job.get("voice", "default")
        speed = job.get("speed", 1.0)
        use_gpu = bool(job.get("use_gpu", True))
        concat = bool(job.get("concat", True))

        payload = JobPayload(
            job_id=job_id,
            source_path=source_path,
            output_dir=Path(job["output_dir"]),
            engine=engine_name,
            voice=voice,
            speed=speed,
            use_gpu=use_gpu,
            concat=concat,
        )
        self._queue.put(payload)
        logger.info(f"Job {job_id} re-queued for resume "
                    f"(engine={engine_name}, voice={voice}, "
                    f"{len(meta.get('files', []))} chunks already done)")
        return True

    @staticmethod
    def _allocate_output_dir(base_name: str) -> Path:
        INITIAL_DIR_SUFFIX = 1
        safe_name = base_name.strip() or "book"
        candidate = settings.output_dir / safe_name
        suffix = INITIAL_DIR_SUFFIX
        while candidate.exists():
            candidate = settings.output_dir / f"{safe_name}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def _run_loop(self) -> None:
        while True:
            try:
                payload = self._queue.get(timeout=1.0)
            except _queue_module.Empty:
                if self._shutdown_requested:
                    return  # Exit thread cleanly
                continue
            try:
                self._process_job(payload)
            except ShutdownRequested as s:
                if s.job_id in self._cancelled_jobs:
                    self._cancelled_jobs.discard(s.job_id)
                    logger.info(f"Job {s.job_id} cancelled by user")
                    update_job(s.job_id, status=JobStatus.FAILED, error="Cancelled by user")
                else:
                    logger.info(f"Job {s.job_id} paused due to shutdown")
                    update_job(s.job_id, status=JobStatus.PAUSED, error="Server shutdown — job can be resumed")
            except EngineUnavailable as err:
                # Движок временно недоступен (троттлинг edge, незапущенный
                # сервис и т.п.). Это не провал: пауза + кнопка «Возобновить»
                # в UI — генерация продолжится по манифесту с текущего места.
                logger.warning(f"Job {payload.job_id} paused: {err}")
                update_job(payload.job_id, status=JobStatus.PAUSED, error=str(err))
            except Exception as err:  # pragma: no cover
                logger.exception(f"Job {payload.job_id} failed with error: {err}")
                update_job(payload.job_id, status=JobStatus.FAILED, error=str(err))
            finally:
                self._queue.task_done()

    @staticmethod
    def _concat_mp3_files(output_dir: Path, book_name: str, manifest: dict) -> str | None:
        """Склеить все MP3-файлы в output_dir в один через FFmpeg concat demuxer."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            logger.warning("FFmpeg не найден в PATH. Склеивание пропущено.")
            return None

        # Собираем все файлы из manifest в правильном порядке
        mp3_files: list[Path] = []
        for entry in manifest.get("files", []):
            fname = entry.get("file", "")
            mp3_files.append(output_dir / fname)

        # Проверяем, что файлы существуют
        existing = [f for f in mp3_files if f.exists()]
        if len(existing) < 2:
            logger.info("Меньше 2 файлов — склеивание не требуется.")
            return None

        # Создаём временный файл списка для concat demuxer
        concat_list = output_dir / "_concat_list.txt"
        try:
            concat_list.write_text(
                "\n".join(
                    f"file '{f.name}'" for f in existing
                ),
                encoding="utf-8",
            )

            concat_name = settings.concat_filename.format(book_name=book_name)
            concat_path = output_dir / concat_name

            logger.info(f"Склеивание {len(existing)} файлов в {concat_name}...")
            result = subprocess.run(
                [
                    ffmpeg, "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", str(concat_list),
                    "-c", "copy",
                    str(concat_path),
                ],
                capture_output=True, text=True, timeout=3600,
            )
            if result.returncode != 0:
                logger.error(f"FFmpeg concat не удался: {result.stderr[:500]}")
                return None

            logger.info(f"Склеивание завершено: {concat_name}")
            return concat_name

        except Exception as exc:
            logger.error(f"Ошибка при склеивании: {exc}")
            return None
        finally:
            concat_list.unlink(missing_ok=True)

    def _process_job(self, payload: JobPayload) -> None:
        job_id = payload.job_id
        source_path = payload.source_path
        output_dir = payload.output_dir
        engine_name = _normalize_engine_name(payload.engine)
        voice = payload.voice
        speed = payload.speed
        use_gpu = payload.use_gpu

        # ── Load existing state for resume ────────────────────────────────
        existing_job = get_job(job_id)
        existing_meta: dict = (existing_job or {}).get("meta", {}) or {}
        existing_files: list[dict] = existing_meta.get("files", []) or []
        completed_files: set[str] = {
            entry.get("file", "") for entry in existing_files if entry.get("file")
        }

        is_resume = len(completed_files) > 0
        if is_resume:
            logger.info(
                f"Resuming job {job_id}: {len(completed_files)} chunks already done, "
                f"skipping to next incomplete chunk"
            )
            # Clean up any stale temp files from a previous interrupted chunk
            # (current naming keeps the suffix: chapter_..._part_....tmp.mp3;
            # the legacy *.mp3.tmp pattern is also cleaned up).
            for pattern in ("*.tmp.mp3", "*.mp3.tmp"):
                for tmp_file in output_dir.glob(pattern):
                    tmp_file.unlink(missing_ok=True)
                    logger.debug(f"Cleaned up stale temp file: {tmp_file.name}")
        else:
            logger.info(f"Starting job {job_id} for {source_path}")

        update_job(job_id, status=JobStatus.RUNNING, progress=0.0, error="")

        chapters = load_chapters(source_path)
        if not chapters:
            raise ValueError("Book text is empty after parsing.")

        request = EngineRequest(
            voice=voice,
            speed=speed,
            use_gpu=use_gpu,
        )
        if engine_name == "auto":
            engine = resolve_auto(request)
        else:
            engine = create(engine_name, request)
        engine_id = engine.id

        # Chunk size comes from the engine's declared capabilities. The text
        # is passed raw: normalization (numbers/punctuation, stress marks)
        # happens inside each engine adapter.
        chunk_size = engine.capabilities.max_chars

        # Plan: list of (chapter_num, part_num, sub_part_num, raw_text)
        plan: list[tuple[int, int, int, str]] = []
        planned_filenames: list[str] = []
        planned_text: dict[str, str] = {}

        for chapter in chapters:
            chunks = split_text_safely(
                chapter.text, max_chars=chunk_size
            )
            for part_idx, chunk in enumerate(chunks, start=1):
                plan.append((chapter.number, part_idx, 0, chunk))
                filename = _chunk_filename(chapter.number, part_idx, 0)
                planned_filenames.append(filename)
                planned_text[filename] = chunk

        total = len(plan)
        current_filenames = set(planned_filenames)

        # Only count previously-completed files that match the current plan.
        stale_completed = completed_files - current_filenames
        if stale_completed:
            logger.warning(
                f"Manifest has {len(stale_completed)} stale entries not in current plan "
                f"— chunk size or splitting may have changed"
            )

        # Deduplicate existing manifest entries by filename (the latest entry
        # wins) and keep only chunks that are still valid: the file must exist
        # and its text hash must match the current chunk text.
        existing_by_name: dict[str, dict] = {}
        for entry in existing_files:
            filename = entry.get("file", "")
            if filename in current_filenames:
                existing_by_name[filename] = entry

        manifest_entries: dict[str, dict] = {}
        for filename in planned_filenames:
            entry = existing_by_name.get(filename)
            if entry is None:
                continue
            out_file = output_dir / filename
            if not out_file.exists():
                logger.info(
                    f"Chunk {filename} is in manifest but file is missing — regenerating"
                )
                continue
            stored_hash = entry.get("text_sha256", "")
            text_hash = _text_sha256(planned_text[filename])
            if stored_hash and stored_hash != text_hash:
                logger.warning(
                    f"Text hash mismatch for {filename} — "
                    f"regenerating (splitting may have changed)"
                )
                continue
            manifest_entries[filename] = entry

        done = len(manifest_entries)

        # Восстанавливаем прогресс при возобновлении: после
        # update_job(status=RUNNING, progress=0.0) выше UI показывал бы 0%,
        # пока не синтезируется первый новый чанк.
        if done:
            update_job(job_id, progress=min(done / total, 1.0) if total else 1.0)

        def ordered_manifest_files() -> list[dict]:
            # Plan order (chapter, part, sub_part) — concat relies on it.
            return [
                manifest_entries[name]
                for name in planned_filenames
                if name in manifest_entries
            ]

        manifest: dict = {
            "engine": engine_id,
            "device": engine.device,
            "speaker": voice,
            "chunk_size": chunk_size,
            "chapters": existing_meta.get("chapters", []),
            "files": ordered_manifest_files(),
        }

        # Verify stored chunk_size matches (warn if resume with different size)
        stored_chunk_size = existing_meta.get("chunk_size")
        if stored_chunk_size is not None and stored_chunk_size != chunk_size:
            logger.warning(
                f"Chunk size changed ({stored_chunk_size} → {chunk_size}) — "
                f"existing chunks may not align with new splitting"
            )

        # Always rebuild chapter list from source (handles file changes)
        if not manifest["chapters"]:
            for chapter in chapters:
                manifest["chapters"].append(
                    {"number": chapter.number, "title": chapter.title}
                )

        # Engines with owns_retry=True (edge) run their own retry/backoff
        # loop — re-running it here would multiply the request storm against
        # the service. Other engines get one generic 3-attempt retry.
        # EngineUnavailable is never retried: the job is paused instead.
        outer_attempts = 1 if engine.capabilities.owns_retry else 3

        @retry(
            stop=stop_after_attempt(outer_attempts),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_retryable_exception),
            reraise=True,
        )
        def synthesize_with_retry(chunk_text: str, out_path: Path) -> None:
            engine.synthesize(chunk_text, out_path)

        for chapter_num, part_num, sub_part_num, text in plan:
            filename = _chunk_filename(chapter_num, part_num, sub_part_num)
            out_file = output_dir / filename
            # Temporary path keeps the .mp3 suffix (real MP3 is written by
            # the engine) and is renamed atomically to the final target.
            tmp_file = out_file.with_name(f"{out_file.stem}.tmp{out_file.suffix}")

            # ── Skip already-completed chunks ──────────────────────────────
            if filename in manifest_entries:
                logger.debug(f"Skipping {filename} (already done)")
                continue

            # Clean up any stale tmp file from a previous run
            tmp_file.unlink(missing_ok=True)

            logger.debug(f"Synthesizing {filename}...")
            # Atomic write: synthesize to .tmp.mp3 first, then rename
            synthesize_with_retry(text, tmp_file)
            tmp_file.replace(out_file)

            manifest_entry: dict = {
                "chapter": chapter_num,
                "part": part_num,
                "file": filename,
                "text_sha256": _text_sha256(text),
            }
            if sub_part_num:
                manifest_entry["sub_part"] = sub_part_num
            # Replace any previous entry for this filename; the ordered list
            # is rebuilt from the plan so there are no duplicates and concat
            # sees files in chapter/part/sub_part order.
            manifest_entries[filename] = manifest_entry
            manifest["files"] = ordered_manifest_files()
            progress = min(len(manifest_entries) / total, 1.0) if total else 1.0
            update_job(job_id, progress=progress, meta=manifest)

            # ── Cooperative shutdown / cancel check ────────────────────────
            if self._shutdown_requested:
                raise ShutdownRequested(job_id)
            if job_id in self._cancelled_jobs:
                raise ShutdownRequested(job_id)

        # ── Склеивание всех частей в один файл ────────────────────────────
        concat_file: str | None = None
        if payload.concat and settings.concat_enabled:
            concat_file = self._concat_mp3_files(output_dir, source_path.stem, manifest)

        # Write manifest once at the end
        manifest_data = {**manifest}
        if concat_file:
            manifest_data["concat_file"] = concat_file
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(f"Job {job_id} completed successfully.")
        update_job(job_id, status=JobStatus.DONE, progress=1.0, meta=manifest_data, error="")
