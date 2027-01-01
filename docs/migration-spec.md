# Спецификация миграции TTS-движков

Итоговый артефакт карты wayfinder (issue #1), 2027-01-01. Собрана из решений
билетов #2–#8, #10, #11. Открытых решений не осталось; выполнение миграции —
за пределами этой карты, по данной спеке.

## 1. Цель и итоговый набор движков

Новый набор движков:

| Движок | Id | Роль | Статус |
|---|---|---|---|
| **Silero v5_6_ru** | `silero` | основной локальный | в наборе, `auto` первый |
| **edge-tts** | `edge` | облачный фолбэк | в наборе, `auto` второй |
| **Qwen3-TTS 1.7B Base + ru-stress LoRA** (через voicy) | `qwen3tts` | опциональный (клонирование голоса, GPU-режим, эксперименты) | в наборе, **не в `auto`** |

Удаляются: **XTTS v2** (`xtts`), **HF VITS** (`hf_vits_local`), **Windows
SAPI** (`sapi`).

`auto` = порядок предпочтения `silero` → `edge` (первый доступный движок;
автоматического переключения на другой движок посреди задания нет — при сбое
задание встаёт на паузу). Явно запрошенный недоступный движок — ошибка, не
тихий фолбэк.

### 1.1. Silero v5_6_ru — основной локальный движок

- Модель `v5_6_ru.pt` (147 664 410 байт, официальная), рантайм — PyTorch
  (CPU или CUDA), 48 кГц, `torch.package.PackageImporter`.
- Голоса (5 фиксированных): `aidar` (по умолчанию), `baya`, `kseniya` —
  предпочтительные (4/5 в A/B); `eugene`, `xenia` — 3/5 (темп выше).
- Лицензия CC BY-NC-SA 4.0 (некоммерческое использование — допустимо).
- Клонирования голоса нет.
- Скорость: 1/RTF ≈ 34,5–34,7× (замер `silero_bench.py`, 570 знаков, 1/4/8/32
  потока), синтез главы (~100 с звука, 3 чанка) за 0,5–1,0 с.
- Ударения: встроенный авто-акцентор ошибается на омографах (за́мок→замо́к,
  за́мке — на всех 5 голосах); явная разметка `+` перед ударной гласной даёт
  4/4. Поэтому адаптер перед синтезом прогоняет существующий `ruaccent` и
  конвертирует его разметку U+0301 в формат Silero (`+` перед ударной
  гласной) — см. §3.

### 1.2. edge-tts — облачный фолбэк

- Без изменений поведения: `ru-RU-DmitryNeural` (дефолт), `ru-RU-SvetlanaNeural`,
  живой список голосов с кэшем/фолбэком на статический.
- Circuit breaker, retry/backoff, cool-down, блэклист голосов, валидация
  длительности, задержка между запросами — личная обвязка edge (в
  `app/engines/edge.py`, состояние уровня сервиса, см. §2.7).
- Ударения: не поддерживаются (знаки ударения не передаются); омографы
  читаются неверно (за́мок в обоих контекстах — 2/4 в #4).

### 1.3. Qwen3-TTS — опциональный движок `qwen3tts`

- Рантайм — внешний сервис **voicy** v1.11.0 (olluorg/voicy, Rust-бинарник,
  OpenAI-совместимый HTTP API), модель
  `sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf` (Qwen3-TTS-12Hz-1.7B-Base +
  LoRA v3, q5_k). Адрес — `VOICY_URL`, по умолчанию `http://127.0.0.1:8080`;
  адаптер процесс не запускает и не останавливает.
- Замеры: CPU (voicy `--cpu`) RTF 0,67, пик RAM ~3,2 GiB; iGPU Vulkan
  (Radeon 8060S, `voicy up` без `--cpu`) RTF 0,49, ~2,8 GiB; CPU под
  посторонней нагрузкой деградировал до RTF 2,20.
- Качество A/B (#4): хуже edge — `turgenev` 1/5 (брак на 51–53 с, ускорение),
  `dostoevsky` 2/5 (тихо, запинается, интонации). Поэтому движок не в `auto`;
  в спеке остаётся ради клонирования голоса и GPU-режима из destination.
- Клонирование: голоса voicy — встроенные `turgenev`, `dostoevsky` (референсы
  LibriVox) и добавленные через `voicy add-voice` (в т.ч. `speakers/my_voice.wav`,
  8–14 с). Дефолтный голос — `turgenev`.
- Ударения: voicy сам ставит U+0301 (RUAccent) — plain-текст даёт 4/4 в #4;
  явные U+0301 тоже отрабатывают (первые три слова теста — верно).
- Известное ограничение voicy: RUAccent падает на фразе >512 токенов (ONNX
  `BroadcastIterator … 512 by 588`; фраза остаётся без знаков ударения) —
  воспроизводится на списках без знаков конца предложения.
- GPU-режим (опционально, **не проверен**, NVIDIA-железа нет): по research #2
  — vLLM-Omni (offline inference) или тот же GGUF на CUDA/Vulkan; стоковый
  `qwen-tts` (PyTorch bf16) медленный даже на GPU. В приёмку миграции не
  входит.

## 2. Архитектура слоя движков (`app/engines/`)

Полное решение — ADR 0001 (ветка `arch/engine-layer`,
`docs/adr/0001-engine-layer.md`). Ключевое:

### 2.1. Контракт (`app/engines/base.py`)

- `Engine` — структурный `typing.Protocol` (без наследования):
  - `id: str`, `device: str` — идентификатор движка и устройство (пишутся в
    манифест)
  - `capabilities: EngineCapabilities`
  - `voices() -> list[Voice]` (может быть динамическим — у edge)
  - `synthesize(text: str, out_path: Path) -> None` — пишет готовый mp3 в
    `out_path`.
- `EngineCapabilities` (frozen dataclass): `max_chars: int`,
  `streaming: bool` (декларативный флаг, метода в Protocol нет),
  `stress_marks: "none" | "input" | "own"`, `cloning: bool`,
  `needs_gpu: bool`, `supports_gpu: bool`, `license: str`, `owns_retry: bool`.
- `Voice` — `id`, `name`.
- `EngineUnavailable(Exception)` — транзиентная недоступность (открытая
  цепь/троттлинг edge, незапущенный сервис voicy). Runner превращает её в
  PAUSED (задание возобновляется по манифесту); прочие исключения → FAILED
  после ретраев.
- `EngineRequest(voice, speed, use_gpu, options={})`; создание —
  `create(name, request)`. `voice`/`speed`/`use_gpu` — общие; специфика
  движка — в `options` (будущие `instruct` и т.п.). Экземпляр движка — на
  задание.

### 2.2. Capabilities движков

| Поле | `silero` | `edge` | `qwen3tts` | legacy (до удаления) |
|---|---|---|---|---|
| `max_chars` | **700** | 2500 | 2500 | xtts 300, vits/sapi 300 |
| `streaming` | false | false (батч) | false (батч) | false |
| `stress_marks` | `input` | `none` | `input` | xtts `none`, vits/sapi `input` |
| `cloning` | false | false | **true** | xtts true |
| `needs_gpu` | false | false | false | false |
| `supports_gpu` | true | false | false (устройство выбирает voicy) | xtts/vits true |
| `license` | CC BY-NC-SA 4.0 | Microsoft Edge TTS (сервис) | Apache-2.0 (модель) | CPML / — / Windows SAPI |
| `owns_retry` | false | **true** | false | false |

`max_chars=700` для Silero — из находки #4: `aidar` падает с «probably it's
too long» (внутренний RuntimeError 5406 vs 5000) на чанке 980 знаков, при ≤900
работает; 700 стабильно для всех 5 голосов. Практический лимит зависит от
диктора — не закладывать ~1000.

### 2.3. Вывод и постобработка

- Движок пишет готовый mp3 в `out_path`. Локальные движки (WAV) вызывают общие
  хелперы `postprocess_wav` и `encode_mp3` из `app/engines/audio.py`; edge
  пишет mp3 напрямую без постобработки.
- Runner передаёт временный путь с сохранением суффикса (`.tmp.mp3`) и
  атомарно переименовывает в целевой `.mp3`. Это чинит латентный баг: раньше
  временный файл назывался `chapter_…_part_….mp3.tmp` (суффикс `.tmp`),
  `is_mp3` был `False`, локальные движки писали WAV-байты в файл с расширением
  `.mp3`, mp3-конвертация не срабатывала, ffmpeg concat `-c copy` ломался.

### 2.4. Подготовка текста

- Нормализация (числа/пунктуация, ударения, pause hack) — **внутри движка**:
  runner передаёт сырой чанк (нарезанный по `capabilities.max_chars`), движок
  сам вызывает нужные функции `app/text_processing`.
- edge — `normalize_text_no_accents`; Silero — `normalize_text` (ruaccent) с
  конвертацией U+0301→`+` (см. §3); Qwen/voicy — plain-текст (RUAccent делает
  voicy), допустимы и явные знаки; legacy — как раньше до удаления.
- `text_sha256` манифеста считается по сырому чанку (старые незавершённые
  задания один раз регенерируют чанк при возобновлении).
- `ruaccent` + `normalize_text` (с ударениями) и `normalize_text_no_accents`
  остаются в `text_processing.py`; `normalize_text_for_xtts` и pause hack
  удаляются в этапе 4 (§7).

### 2.5. Реестр и `/engines`

- `app/engines/registry.py` — явный упорядоченный список (id → фабрика +
  метаданные), без декораторов и автоимпорта. API: `list_engines()`,
  `create(name, request)`, `resolve_auto(request)`.
- `GET /engines` = `{id: {name, capabilities: {...}, speakers: [{id, name}]}}` —
  обход реестра; `speakers` из `engine.voices()` (edge — живой список с
  кэшем/фолбэком). `deepspeed_available` — только у `xtts` до этапа 4.
  Health-проб нет; GET остаётся быстрым.
- Движок, чьи зависимости/модель отсутствуют (например, нет `torch` или
  `v5_6_ru.pt`), не попадает в `resolve_auto` (и не должен ронять `/engines`).

### 2.6. Внешний сервис (voicy) для `qwen3tts`

- Тонкий HTTP-клиент: `POST {VOICY_URL}/v1/audio/speech` (OpenAI-совместимый,
  `model="tts-1"`, `voice`, `input`, `response_format`); адрес из
  `VOICY_URL` (default `http://127.0.0.1:8080`).
- Соединение/5xx → `EngineUnavailable` (job PAUSED).
- Адаптер не запускает и не останавливает voicy; запуск сервиса — вне движка
  (скрипт/сервис-менеджер/вручную). Отдельный venv/субпроцесс не нужен.
- Клонирование: `speakers/my_voice.wav` (подготовка `scripts/prepare_speaker.py`,
  переориентировать на voicy: 8–14 с, без ресемпла 22050) добавляется в voicy
  командой `voicy add-voice`; движок видит его как голос.

### 2.7. Надёжность edge и слои retry

- CircuitBreaker, блэклист голосов, кэш списка голосов, backoff/cool-down,
  валидация длительности, задержка — только в `app/engines/edge.py`;
  состояние уровня сервиса (модульный объект), переживает экземпляр движка и
  задание.
- В `job_runner` — один общий tenacity-retry (3 попытки) для движков с
  `owns_retry=False`; edge — `owns_retry=True` (одна внешняя попытка).
- MemoryError-shrink чанка — XTTS-специфика: на этапе 1 переезжает в
  XTTS-адаптер, на этапе 4 удаляется вместе с XTTS; runner про MemoryError не
  знает.

### 2.8. Структура пакета

`app/engines/`: `base.py`, `registry.py`, `audio.py`, `edge.py`, `silero.py`,
`qwen3tts.py` (`silero.py` — этап 2, `qwen3tts.py` — этап 3); legacy-адаптеры
`xtts.py`, `hf_vits.py`, `sapi.py` — временно до этапа 4. `app/tts_engine.py`
удаляется целиком на этапе 1 (без фасада-шима); `job_runner.py`, `main.py`,
тесты переключаются на `app.engines`.

## 3. Ударения и омографы

- `ruaccent` (существующая зависимость) остаётся; его разметка U+0301 —
  внутренний формат `text_processing` и путь Qwen (`qwen3tts`).
- **Silero-адаптер**: внутри подготовки текста прогоняет `ruaccent` и
  конвертирует разметку в формат Silero: `гласная + U+0301` → `+` перед этой
  гласной (`за́мок` → `з+амок`, `замо́к` → `зам+ок`). Capability
  `stress_marks: input`. Отдельный `silero-stress` не тянем.
- edge — без разметки ударений (`normalize_text_no_accents`).
- Qwen/voicy — plain-текст, voicy сам размечает RUAccent (или явные знаки).
- Обязательный тест приёмки Silero-адаптера: пара за́мок/замо́к («На холме
  стоял старинный замок. На двери висел тяжёлый замок. В замке было темно и
  тихо. Ключ от замка так и не нашли.») — все 4 слова с верным ударением;
  и тест конвертации U+0301→`+`.

## 4. Результаты замеров и A/B (обоснование)

### 4.1. RTF и RAM (voicy, глава 1568 знаков, 3 чанка ≤2500)

| Режим | RTF | Пик RAM | Время на книгу 8–12 ч |
|---|---|---|---|
| Qwen3-TTS CPU, чистая машина (#5) | 0,67 | ~3,2 GiB | 5,4–8,1 ч |
| Qwen3-TTS CPU под нагрузкой (#5) | 2,20 | ~3,2 GiB | 17,6–26,4 ч |
| Qwen3-TTS iGPU Vulkan (#10) | 0,49 | ~2,8 GiB | 3,9–5,9 ч |
| Silero v5_6_ru, torch CPU (#4) | ≈0,006–0,029 (1/RTF 34,5–180×) | — | минуты |
| edge-tts | ≈1 (облако, поток) | — | — |

Машина: AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 16 ядер / 32 потока, 107 GiB
RAM, без NVIDIA GPU. Бюджет «2–3 ч на книгу» формально не выполняет ни один
локальный путь; владелец считает время приемлемым — решающий критерий
качество.

### 4.2. Слепое A/B (слушатель 1, #4; по решению владельца достаточно одного)

- Глава «Легендарное время» (`book_example/smoke_short.txt`, 1568 знаков):
  Silero `aidar`, `kseniya`, `baya` — 4/5 (вровень с edge `Dmitry`/`Svetlana`
  — 4/5); Silero `xenia`, `eugene` — 3/5 (ускорение); Qwen/voicy `turgenev` —
  1/5 (брак на 51–53 с, ускорение), `dostoevsky` — 2/5 (тихо, запинается,
  интонации).
- Ударения: Silero plain — неверно (за́мок, за́мке); Silero explicit `+` —
  4/4 (все голоса); Qwen/voicy plain — 4/4; Qwen U+0301 — 3/3 (4-е слово
  теста было некорректной формой); edge plain — 2/4 (за́мок верно, замо́к
  неверно).
- Замечания: edge читает латинскую «V» («Истваан V») как «Ви» — нужна
  нормализация римских цифр (известное ограничение, §9); сырые сэмплы voicy
  в A/B не нормализовались по громкости (в приложении WAV-ответ voicy
  проходит тот же trim/normalize через `audio.wav_to_mp3`, что и локальные
  движки).
- Артефакты: ветка `prototype/ab-listening` (`kit/`, `mapping.json`,
  `verdict.md`, `results/listener_1.json`, `notes.md`).

## 5. UI/API и форма

- `POST /jobs`: убрать поля `use_deepspeed`, `low_vram`; `use_gpu`, `speed`,
  `concat`, `voice/speaker` остаются (`use_gpu` — по capability
  `supports_gpu`). Старые клиенты с лишними полями формы продолжают работать
  (FastAPI их игнорирует).
- `index.html`: список движков и голосов — из `/engines` (как сейчас); удалить
  чекбоксы/лейблы `DeepSpeed` и `Low VRAM` и всю связанную JS-логику;
  хардкоженный `gpuEngines = new Set(["xtts","hf_vits_local"])` и `isXTTS`
  заменить на capability `supports_gpu` из `/engines`.
- `license` и `max_chars` в UI не показываем.
- `JobPayload`, `job_runner` (`submit`/`resume_job`/`_process_job`), `storage`
  (`insert_job`, миграции): убрать `use_deepspeed`/`low_vram`. Legacy-колонки
  в существующих `jobs.db` не трогаем (перестаём читать/писать, `DROP COLUMN`
  не делаем).
- Ручки `instruct` (темп/эмоция) — вне объёма миграции, будущая фича.

## 6. Чек-лист удаления XTTS / HF VITS / SAPI

Полный чек-лист — ветка `plan/deletion-checklist`,
`docs/research/deletion-checklist.md`. Условие старта: Silero-адаптер в
`app/engines/` (этап 2); удаление — этап 4.

- **XTTS**: все функции/константы/шимы XTTS из `tts_engine.py`,
  `app/_xtts_synthesize.py`, `XTTS_PYTHON`; конфиг `max_chars_per_chunk=300`,
  `min_chars_per_chunk`, `memory_reduction_factor`, `xtts_*`, `use_deepspeed`,
  `low_vram`; `normalize_text_for_xtts` (сам `normalize_punctuation` остаётся,
  docstring поправить); pause hack в `job_runner`; MemoryError-shrink;
  `requirements-gpu-py311.txt`; `tests/test_xtts.py`; README-разделы XTTS;
  `_memory_guard`/`psutil`; каталог модели (gitignored).
- **HF VITS**: `_hf_vits_to_file`, блок загрузки, `_parse_speaker_id`, ветка
  нормализации `else`; `setup.py` (VITS-загрузчик); каталог модели (gitignored,
  строку из `.gitignore` убрать).
- **SAPI**: `_sapi_to_file`, fallback, `import base64`.
- **Переживает удаление**: `split_text_safely`, FB2/главы/manifest/resume,
  WAV-постобработка, lameenc, ffmpeg concat, breaker/retry/блэклист edge,
  `ruaccent` + `normalize_text`/`normalize_text_no_accents`, `speakers/` +
  `scripts/prepare_speaker.py` (переориентировать на voicy).
- **Зависимости**: `torch>=2.0` + `numpy` — в основной `requirements.txt`
  (README: CPU-колесо `pip install torch --index-url
  https://download.pytorch.org/whl/cpu`); `torchaudio`/`transformers` не
  нужны; `psutil` убрать; `requirements-gpu-py311.txt` удалить.
- **Тесты/документация**: удалить `test_xtts.py`; `test_engines_endpoint_lists_xtts`
  переписать на реестр новых движков; в `test_api_jobs.py` убрать XTTS-импорты
  и `test_tts_engine_resolve_speaker_wav`; обновить
  `test_pause_and_resume.py`, `test_circuit_breaker.py`,
  `test_book_example_pipeline.py` под `app.engines`; README переписать;
  `pyproject.toml` mypy overrides — убрать `transformers`.

## 7. Порядок работ

1. **Слой движков** (`app/engines/` по ADR 0001): `base.py`, `registry.py`,
   `audio.py`, `edge.py` (перенос всей edge-обвязки с модульным состоянием),
   legacy-адаптеры `xtts.py`, `hf_vits.py`, `sapi.py` (включая перенос
   MemoryError-shrink в XTTS-адаптер); `job_runner.py`, `main.py`, тесты —
   на `app.engines`; `app/tts_engine.py` удаляется. Поведение не меняется.
2. **Silero-адаптер** `silero.py`: загрузка `v5_6_ru.pt` (torch, ленивый
   импорт), 5 голосов (дефолт `aidar`), `max_chars=700`, подготовка текста
   `ruaccent` → U+0301→`+`, capabilities (§2.2), постобработка WAV → mp3;
   регистрация в реестре; `auto`: `silero` → `edge` → legacy (до этапа 4).
   Тесты: за́мок/замо́к, конвертация U+0301→`+`, smoke-синтез.
3. **Qwen-адаптер** `qwen3tts.py`: HTTP-клиент voicy (`VOICY_URL`,
   `/v1/audio/speech`), голоса (turgenev/dostoevsky + добавленные через
   `voicy add-voice`), `EngineUnavailable` при недоступном сервисе,
   клонирование через `speakers/my_voice.wav`, capabilities (§2.2); в `auto`
   не входит.
4. **Удаление legacy** по чек-листу §6 (UI/API-поля, XTTS, HF VITS, SAPI,
   конфиг, зависимости, тесты, README, `.gitignore`).
5. **Приёмка**: прогон проверок §8, финальная вычитка README.

## 8. Критерии готовности (definition of done)

- `pytest` зелёный.
- `GET /engines` = `{silero, qwen3tts, edge}` с capabilities и speakers; без
  `xtts`, `hf_vits_local`, `sapi`.
- `auto` выбирает `silero`; явный `edge` работает; `qwen3tts` при поднятом
  voicy синтезирует, при недоступном — задание уходит в PAUSED
  (`EngineUnavailable`).
- Smoke-прогон книги (`book_example/sample.fb2` / `smoke_short.txt`) на Silero:
  чанки ≤700, mp3-файлы валидны, concat работает, пара за́мок/замо́к читается
  верно.
- `POST /jobs` работает без `use_deepspeed`/`low_vram`; поля формы с ними
  игнорируются.
- Поиск по репо не находит `xtts`, `hf_vits`, `sapi`, `deepspeed`, `low_vram`,
  `XTTS_PYTHON` вне исторических `docs/research/*`.

## 9. Вне объёма миграции и известные ограничения

- Выполнение миграции — за пределами карты (эта спека — для исполнителя).
- Платные облачные TTS (Azure и др.) — исключены владельцем.
- Коммерческое использование — проект некоммерческий.
- UI-редизайн сверх минимального (§5), ручки `instruct` (темп/эмоция).
- Сглаживание границ чанков reference-аудио (§5.3 исследования) — только для
  reference-движка Qwen, он опциональный; возможное будущее улучшение.
- Проверка Qwen3-TTS GPU-режима (bf16/vLLM) — нет NVIDIA-железа; опциональный
  раздел-задел.
- Нормализация римских цифр/латиницы («Истваан V» → «Ви» у edge) — известное
  ограничение, отдельная задача.
- RUAccent в voicy падает на фразе >512 токенов (фраза без ударений) —
  известное ограничение voicy.
- `speed` сейчас применяется только edge-tts (SSML `<prosody rate>`); Silero
  и qwen3tts принимают и сохраняют поле `speed` (API/UI/`EngineRequest`), но
  не применяют его к синтезу — аудио-тайм-стретчинг не выполняется.
- `GET /engines` для `qwen3tts` делает живой `GET /v1/voices` voicy с
  коротким таймаутом (`voicy_voices_timeout_s`, 3 с): в худшем случае первый
  вызов или зависший сервис добавляет до ~3 с. Результат кэшируется
  (`voicy_voices_cache_s`), после ошибки действует cool-down
  (`voicy_voices_retry_s`), при недоступности — статический fallback
  (`turgenev`, `dostoevsky`); health-проб нет.
- Мерж веток карты в `main` — делает исполнитель при миграции; ветки карты:
  `research/qwen3-tts-cpu`, `research/silero-v5`, `task/qwen3-tts-rtf-bench`,
  `prototype/ab-listening`, `arch/engine-layer`, `arch/python-refactor`,
  `arch/engine-set`, `plan/deletion-checklist`, `spec/migration`.
- Исторические документы карты (`docs/research/*`, `docs/adr/*`,
  `docs/migration-spec.md`) упоминают удалённые движки (XTTS, HF VITS, SAPI) и
  их настройки по построению — как обоснование решений и историю удаления.
  Критерий поиска §8 относится к коду, тестам, конфигурации, скриптам и
  README.
- Обработчики SIGTERM/SIGINT в `app.main` перехватывают сигналы uvicorn и
  запрашивают graceful shutdown `JobRunner`, но не останавливают сам процесс
  сервера (обнаружено при приёмке; поведение до миграции, вне её объёма).

## 10. Первоисточники решений

| Билет | Решение | Артефакт |
|---|---|---|
| #2, #3 | Research: Qwen3-TTS; Silero v5_6_ru | `research/qwen3-tts-cpu`, `research/silero-v5` |
| #5, #10 | Замеры RTF/ RAM: CPU 0,67 / Vulkan 0,49 / RAM 3,2–2,8 GiB | `task/qwen3-tts-rtf-bench` |
| #4 | Слепое A/B: Silero ≈ edge, Qwen хуже | `prototype/ab-listening` |
| #6 | Архитектура слоя движков (Protocol, реестр, capabilities) | `arch/engine-layer`, ADR 0001 |
| #7 | Рефакторинг Python вместо переписывания | `arch/python-refactor`, ADR 0002 |
| #11 | Состав движков, приоритет, ударения | `arch/engine-set`, ADR 0003 |
| #8 | Чек-лист удаления XTTS / HF VITS / SAPI | `plan/deletion-checklist` |
| #9 | Эта спецификация | `spec/migration` |
