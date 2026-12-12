from __future__ import annotations

import hashlib
import json
import queue as _queue_module
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from queue import Queue

from loguru import logger
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.config import settings
from app.models import JobStatus, JobPayload, ShutdownRequested
from app.storage import get_job, insert_job, update_job
from app.text_processing import (
    load_chapters,
    split_text_safely,
    normalize_text,
    normalize_text_for_xtts,
    normalize_text_no_accents,
)
from app.tts_engine import EdgeCircuitUnavailable, TTSEngine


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
        use_deepspeed: bool = False, low_vram: bool = False,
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
            use_deepspeed=use_deepspeed,
            low_vram=low_vram,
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
            use_deepspeed=use_deepspeed,
            low_vram=low_vram,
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
        engine_name = meta.get("engine", "auto") or "auto"
        voice = job.get("voice", "default")
        speed = job.get("speed", 1.0)
        use_gpu = bool(job.get("use_gpu", True))
        concat = bool(job.get("concat", True))
        use_deepspeed = bool(job.get("use_deepspeed", False))
        low_vram = bool(job.get("low_vram", False))

        payload = JobPayload(
            job_id=job_id,
            source_path=source_path,
            output_dir=Path(job["output_dir"]),
            engine=engine_name,
            voice=voice,
            speed=speed,
            use_gpu=use_gpu,
            concat=concat,
            use_deepspeed=use_deepspeed,
            low_vram=low_vram,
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
            except EdgeCircuitUnavailable as err:
                # Служба Edge TTS деградировала (троттлинг/блокировка IP).
                # Это не провал: пауза + кнопка «Возобновить» в UI — генерация
                # продолжится по манифесту с текущего места.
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
        engine_name = payload.engine
        voice = payload.voice
        speed = payload.speed
        use_gpu = payload.use_gpu
        use_deepspeed = payload.use_deepspeed
        low_vram = payload.low_vram

        # ── Load existing state for resume ────────────────────────────────
        existing_job = get_job(job_id)
        existing_meta: dict = (existing_job or {}).get("meta", {}) or {}
        completed_files: set[str] = set()
        for entry in existing_meta.get("files", []):
            completed_files.add(entry["file"])

        is_resume = len(completed_files) > 0
        if is_resume:
            logger.info(
                f"Resuming job {job_id}: {len(completed_files)} chunks already done, "
                f"skipping to next incomplete chunk"
            )
            # Clean up any stale .tmp files from a previous interrupted chunk
            for tmp_file in output_dir.glob("*.mp3.tmp"):
                tmp_file.unlink(missing_ok=True)
                logger.debug(f"Cleaned up stale temp file: {tmp_file.name}")
        else:
            logger.info(f"Starting job {job_id} for {source_path}")

        update_job(job_id, status=JobStatus.RUNNING, progress=0.0, error="")

        chapters = load_chapters(source_path)
        if not chapters:
            raise ValueError("Book text is empty after parsing.")

        engine = TTSEngine(
            engine=engine_name, voice=voice, speed=speed,
            use_gpu=use_gpu, use_deepspeed=use_deepspeed, low_vram=low_vram,
        )
        is_xtts = engine.engine_mode == "xtts"
        is_edge = engine.engine_mode == "edge"

        # Choose chunk size per engine.
        # Edge TTS supports up to ~3000 chars — use larger chunks
        # to reduce request count and avoid rate limits.
        chunk_size = (
            settings.edge_max_chars_per_chunk if is_edge
            else settings.max_chars_per_chunk
        )

        # Plan: list of (chapter_num, part_num, sub_part_num, raw_text)
        plan: list[tuple[int, int, int, str]] = []

        for chapter in chapters:
            chunks = split_text_safely(
                chapter.text, max_chars=chunk_size
            )
            for part_idx, chunk in enumerate(chunks, start=1):
                plan.append((chapter.number, part_idx, 0, chunk))

        # Normalize text and add pauses.
        # XTTS: numbers only (BPE tokenizer drops stress marks) + pause hack.
        # VITS: full normalization with ruaccent stress and ё + pause hack.
        # Edge TTS: no stress marks, no pause hack (neural TTS handles prosody).
        _PAUSE_MARKER_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-Z])")

        sub_plan: list[tuple[int, int, int, str]] = []
        for chapter_num, part_num, _, chunk in plan:
            if is_edge:
                normalized = normalize_text_no_accents(chunk)
            elif is_xtts:
                normalized = normalize_text_for_xtts(chunk)
                normalized = _PAUSE_MARKER_RE.sub("  ", normalized)
            else:
                normalized = normalize_text(chunk)
                normalized = _PAUSE_MARKER_RE.sub("  ", normalized)
            sub_plan.append((chapter_num, part_num, 0, normalized))

        total = len(sub_plan)

        # ── Build filename set for current plan (for resume integrity) ────
        current_filenames: set[str] = set()
        for chapter_num, part_num, sub_part_num, _ in sub_plan:
            if sub_part_num:
                current_filenames.add(
                    f"chapter_{chapter_num:03d}_part_{part_num:03d}_{sub_part_num:03d}.mp3"
                )
            else:
                current_filenames.add(
                    f"chapter_{chapter_num:03d}_part_{part_num:03d}.mp3"
                )

        # Only count previously-completed files that match the current plan
        valid_completed = completed_files & current_filenames
        stale_completed = completed_files - current_filenames
        if stale_completed:
            logger.warning(
                f"Manifest has {len(stale_completed)} stale entries not in current plan "
                f"— chunk size or splitting may have changed"
            )

        done = len(valid_completed)

        # Восстанавливаем прогресс при возобновлении: после
        # update_job(status=RUNNING, progress=0.0) выше UI показывал бы 0%,
        # пока не синтезируется первый новый чанк.
        if done:
            update_job(job_id, progress=min(done / total, 1.0))

        # Build manifest from existing state (resume) or fresh
        # Strip stale entries — only keep valid ones
        existing_files = existing_meta.get("files", [])
        manifest: dict = {
            "engine": getattr(engine, "engine_mode", "unknown"),
            "device": getattr(engine, "device", "cpu"),
            "speaker": voice,
            "chunk_size": chunk_size,
            "chapters": existing_meta.get("chapters", []),
            "files": [f for f in existing_files if f.get("file", "") in valid_completed],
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

        # Edge has its own 10-attempt retry loop (with backoff, voice rotation
        # and cool-downs) inside TTSEngine — re-running that whole loop here
        # only multiplies the request storm against Microsoft (up to ~90
        # connections per chunk) and worsens IP throttling. One outer attempt
        # for edge; other engines keep the original 3.
        outer_attempts = 1 if is_edge else 3

        @retry(
            stop=stop_after_attempt(outer_attempts),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )
        def synthesize_with_retry(chunk_text: str, out_path: Path):
            current_max = len(chunk_text)
            while True:
                try:
                    engine.synthesize_to_file(chunk_text[:current_max], out_path)
                    break
                except MemoryError:
                    current_max = max(
                        settings.min_chars_per_chunk,
                        int(current_max * settings.memory_reduction_factor),
                    )
                    if current_max <= settings.min_chars_per_chunk:
                        raise

        for chapter_num, part_num, sub_part_num, text in sub_plan:
            if sub_part_num:
                filename = f"chapter_{chapter_num:03d}_part_{part_num:03d}_{sub_part_num:03d}.mp3"
            else:
                filename = f"chapter_{chapter_num:03d}_part_{part_num:03d}.mp3"
            out_file = output_dir / filename
            tmp_file = output_dir / f"{filename}.tmp"

            # ── Skip already-completed chunks ──────────────────────────────
            if filename in valid_completed and out_file.exists():
                # Verify text hash matches (detect splitting changes)
                text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                stored_hash = next(
                    (e.get("text_sha256", "") for e in manifest["files"]
                     if e.get("file") == filename), ""
                )
                if stored_hash and text_hash != stored_hash:
                    logger.warning(
                        f"Text hash mismatch for {filename} — "
                        f"regenerating (splitting may have changed)"
                    )
                else:
                    logger.debug(f"Skipping {filename} (already done)")
                    continue

            # Clean up any stale tmp file from a previous run
            tmp_file.unlink(missing_ok=True)

            logger.debug(f"Synthesizing {filename}...")
            # Atomic write: synthesize to .tmp first, then rename
            synthesize_with_retry(text, tmp_file)
            tmp_file.rename(out_file)

            done += 1
            progress = min(done / total, 1.0)
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            manifest_entry: dict = {
                "chapter": chapter_num,
                "part": part_num,
                "file": filename,
                "text_sha256": text_hash,
            }
            if sub_part_num:
                manifest_entry["sub_part"] = sub_part_num
            manifest["files"].append(manifest_entry)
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
