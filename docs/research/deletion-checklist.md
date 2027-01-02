# Чек-лист удаления XTTS / HF VITS / Windows SAPI

Решение по issue #8 (wayfinder), 2027-01-01. Сверено с §6.4
`docs/research/tts-engine-research.md`, архитектурой #6 (`app/engines/`), решением #7
(рефакторинг Python) и итогами A/B #4 (локальный движок подтверждён — Silero
v5_6_ru, 4/5 = edge).

## Условие старта

A/B #4 подтвердил локальный движок (Silero v5_6_ru на голосах aidar/kseniya/
baya — 4/5, вровень с edge; 1/RTF ≈ 35–180×). Удаление XTTS / HF VITS / SAPI
выполняется **после** появления Silero-адаптера в `app/engines/` (в одном
миграционном заходе с #6) — до этого старые движки остаются офлайн-фолбэком на
случай недоступности edge.

## 1. UI/API (`use_deepspeed`, `low_vram`)

- `app/main.py`: убрать form-поля `use_deepspeed`, `low_vram` из `POST /jobs`
  (строки 192–193, 220). `use_gpu`, `speed`, `concat`, `voice` остаются
  (`use_gpu` — по capability `supports_gpu` из `/engines`).
- `app/templates/index.html`: удалить чекбоксы/лейблы `deepspeed-label`,
  `lowvram-label` (строки 51–56) и JS-логику `deepspeedAvail` / `isXTTS` /
  ветки deepspeed-lowvram в `updateSpeakers()` (строки 130–185), поля
  `fd.append("use_deepspeed"…)` / `fd.append("low_vram"…)` (строки 353–354);
  захардкоженный `gpuEngines = new Set(["xtts","hf_vits_local"])` (строка 137)
  заменить на capability `supports_gpu` из `/engines`. Список движков в форме
  уже строится из `/engines` — legacy-движки исчезнут вместе с реестром.
- `app/models.py`: убрать `use_deepspeed`, `low_vram` из `JobPayload`.
- `app/job_runner.py`: убрать `use_deepspeed`/`low_vram` из `submit()`,
  `resume_job()`, `_process_job()`, конструктора движка (строки 46, 59–60,
  72–73, 122–123, 134–135, 251–252, 282).
- `app/storage.py`: убрать `use_deepspeed`/`low_vram` из `insert_job()`
  (строки 62–63, 69, 80–81) и миграций (строки 41–49). Legacy-колонки в
  существующих `jobs.db` не трогаем (перестаём читать/писать; `DROP COLUMN`
  не делаем).

## 2. XTTS v2

- `app/tts_engine.py` (файл целиком уходит в `app/engines/` по #6): удалить всё
  XTTS — `XTTS_MODEL_DIR`, `XTTS_DEFAULT_SPEAKER`, `XTTS_HELPER_SCRIPT`,
  `XTTS_PYTHON`/`_xtts_python`, `_XTTS_MODEL_CACHE`, `_XTTS_MARKER`,
  `_load_xtts_model*`, `_check_xtts_subprocess`, `_resolve_speaker_wav`,
  `_move_xtts_to_gpu/cpu`, `_get_xtts_latents`, `_xtts_to_file`,
  `_xtts_low_level_to_file`, `_xtts_subprocess_to_file`, `_validate_xtts_text`,
  `_apply_tts_shims`, shims DeepSpeed/CUDA_HOME/FFmpeg DLL, `_memory_guard`
  (psutil — только для старых локальных движков), XTTS-ветку `_init_engine` /
  `synthesize_to_file`.
- `app/_xtts_synthesize.py` — удалить файл.
- `app/config.py`: удалить `max_chars_per_chunk=300` (строка 11),
  `min_chars_per_chunk` (12), `memory_reduction_factor` (13), `xtts_max_chars`
  (16), `xtts_temperature/top_k/top_p/repetition_penalty` (25–28),
  `use_deepspeed` (31), `low_vram` (34). Лимит чанка — из
  `capabilities.max_chars` (#6); `edge_max_chars_per_chunk` читает
  edge-адаптер.
- `app/job_runner.py`: удалить MemoryError-shrink-цикл (по #6 общий retry
  остаётся, shrink уходит), `is_xtts`-ветку нормализации (строки 284, 315–317),
  pause hack (`_PAUSE_MARKER_RE`, строки 309–321), импорт
  `normalize_text_for_xtts` (строка 29).
- `app/text_processing.py`: удалить `normalize_text_for_xtts` (строки 164–173);
  `normalize_punctuation` оставить, поправить docstring (убрать упоминание
  XTTS BPE vocab — функция общая, строки 125–145).
- `requirements-gpu-py311.txt` — удалить файл.
- `tests/test_xtts.py` — удалить файл.
- README: удалить разделы XTTS, установки XTTS, `XTTS_PYTHON`, настроек
  `xtts_*`, `use_deepspeed`, `low_vram`.

## 3. HF VITS

- `app/tts_engine.py`: удалить `_hf_vits_to_file` (строки 1131–1155), блок
  загрузки VITS в `_init_engine` (строки 483–508), `_hf_model`/`_hf_tokenizer`,
  `_parse_speaker_id` (строки 1389–1394), ветку `hf_vits_local` в
  `synthesize_to_file`.
- `app/job_runner.py`: удалить ветку нормализации `else` (`normalize_text` +
  pause hack) — сама `normalize_text` с ruaccent остаётся (нужна Silero и
  новым движкам, см. раздел 5).
- `setup.py` — удалить (скрипт скачивания VITS-модели
  `utrobinmv/tts_ru_free_hf_vits_high_multispeaker`).
- Каталог `tts_ru_free_hf_vits_high_multispeaker/` (gitignored, в репо
  отсутствует) — удалить локально; строку из `.gitignore` убрать.
- Запись `hf_vits_local` в `/engines` уходит с реестром (#6).

## 4. Windows SAPI

- `app/tts_engine.py`: удалить `_sapi_to_file` (строки 721–750), финальный
  fallback `sapi` в `_init_engine` (строки 521–524), ветку `sapi` в
  `synthesize_to_file`; `import base64` (только SAPI) убрать.
- Запись `sapi` в `/engines` уходит с реестром (#6).

## 5. Что переживает удаление (ассеты §6.2, сверено)

- `split_text_safely` (razdel) — чанкинг, движко-агностичен.
- FB2-валидация и главы, manifest/resume/sha256, WAV-постобработка, lameenc,
  ffmpeg concat — пайплайн книги.
- Circuit breaker / retry / блэклист голосов — остаются с edge (в
  `app/engines/edge.py` по #6).
- `ruaccent` + `normalize_text` (с ударениями) и `normalize_text_no_accents`:
  нужны — Silero требует внешней разметки омографов (авто-решатель путает
  за́мок→замо́к на всех голосах; явный `+` работает — #4), edge — без
  ударений. `ruaccent` из зависимостей не удалять.
- `speakers/` (gitignored) + `scripts/prepare_speaker.py` — оставить как
  референсы для клонирования (Qwen/voicy); скрипт переориентировать на
  voicy/Qwen (8–14 с, без ресемпла 22050). `speakers/*` в `.gitignore`
  оставить.
- `XTTS_PYTHON` / субпроцесс-изоляция — удалить без замены: Qwen идёт через
  внешний Rust-сервис voicy (HTTP), Silero — in-process PyTorch (#6).

## 6. Зависимости

- В основной `requirements.txt` добавить `torch>=2.0` и `numpy` (нужны Silero —
  основному локальному движку); в README — установка лёгкого CPU-колеса:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
  `torchaudio`/`transformers` не нужны.
- `psutil` убрать из `requirements.txt` (использовался только `_memory_guard`).
- `requirements-gpu-py311.txt` удалить; отдельный GPU-профиль не нужен.

## 7. Тесты и документация

- Удалить `tests/test_xtts.py`.
- `tests/test_api_fb2.py`: `test_engines_endpoint_lists_xtts` переписать на
  реестр новых движков (`/engines` без `xtts`/`hf_vits_local`/`sapi`; ключи из
  реестра #6).
- `tests/test_api_jobs.py`: убрать импорты `XTTS_DEFAULT_SPEAKER`,
  `XTTS_MODEL_DIR`, `TTSEngine`; удалить `test_tts_engine_resolve_speaker_wav`;
  фейковый движок — под `app.engines` (#6).
- `tests/test_pause_and_resume.py`, `tests/test_circuit_breaker.py`,
  `tests/test_book_example_pipeline.py`: обновить импорты/фейки
  (`app.engines`, `EngineUnavailable`).
- README: переписать разделы движков/установки/настроек; `GET /engines` — новые
  движки.
- `pyproject.toml`: mypy overrides — убрать `transformers`; `torch` оставить
  (Silero).

## 8. Пост-проверка

- `pytest` зелёный.
- `GET /engines` содержит только движки реестра (edge + Silero + по #11), без
  `xtts`, `hf_vits_local`, `sapi`.
- `POST /jobs` работает без `use_deepspeed`/`low_vram`; старые поля формы
  игнорируются.
- Поиск по репо не находит `xtts`, `hf_vits`, `sapi`, `deepspeed`,
  `low_vram`, `XTTS_PYTHON` вне исторических `docs/research/*`.

## Порядок выполнения

0. Пререквизит: `app/engines/` (#6) + Silero-адаптер.
1. UI/API (раздел 1).
2. XTTS (раздел 2).
3. HF VITS (раздел 3).
4. SAPI (раздел 4).
5. Пост-чистка: конфиг, зависимости, `.gitignore`, README,
   `prepare_speaker.py`, тесты, прогон `pytest`.
