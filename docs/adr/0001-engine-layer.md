# Слой движков: Protocol, реестр, capabilities

Решение по issue #6 (wayfinder), 2027-01-01.

`TTSEngine` — god-class на 1394 строки: if-цепочка `_init_engine()` выбирает
движок, edge-обвязка (retry, breaker, блэклист голосов) занимает ~60% файла
и перемешана с XTTS/VITS/SAPI, а `job_runner` знает имена движков (`is_xtts`,
`is_edge`, `edge_max_chars_per_chunk`, `outer_attempts = 1 if is_edge`).
Мы выносим каждый движок в отдельный модуль `app/engines/`, описываем контракт
структурным `Protocol` с дескриптором возможностей (capabilities) и заменяем
if-цепочку явным реестром. Движок — глубокий модуль «сырой текст → готовый
mp3»: всё специфичное для движка (подготовка текста, постобработка аудио,
ретраи, надёжность) живёт внутри него; runner знает только контракт и
capabilities.

## Контракт (`app/engines/base.py`)

- `Engine` — `typing.Protocol` (структурный, без наследования):
  - `capabilities: EngineCapabilities`
  - `voices() -> list[Voice]` — может быть динамическим (edge — живой список
    с кэшем/фолбэком на статический)
  - `synthesize(text: str, out_path: Path) -> None` — пишет готовый аудиофайл
    (mp3) в `out_path`.
- `EngineCapabilities` (frozen dataclass):
  - `max_chars: int` — лимит чанка в знаках (edge 2500, qwen3tts 2500,
    silero ~1000, legacy xtts 300);
  - `streaming: bool` — декларация; метода в Protocol нет (батчу не нужен);
  - `stress_marks: "none" | "input" | "own"` — нужны ли знаки ударения на
    входе / движок ставит их сам;
  - `cloning: bool` — клонирование голоса из референса;
  - `needs_gpu: bool` — требует GPU для работы (у планируемых движков `False`);
  - `supports_gpu: bool` — учитывает `use_gpu`/выбор устройства (для UI);
  - `license: str` — Apache-2.0 / CC BY-NC-SA 4.0 / сервис Microsoft и т.п.;
  - `owns_retry: bool` — движок сам ретраит (edge `True` → runner не
    оборачивает вызов во внешний retry).
- `Voice` — `id`, `name` (для `/engines`).
- `EngineUnavailable(Exception)` — транзиентная недоступность (открытая
  цепь/троттлинг edge, незапущенный сервис voicy). Runner превращает её в
  PAUSED — задание возобновляется по манифесту. Прочие исключения → FAILED
  после ретраев.
- Создание: `create(name, EngineRequest(voice, speed, use_gpu, options={})) ->
  Engine`. `voice`/`speed`/`use_gpu` — общие; специфика движка — в `options`
  (туда же `use_deepspeed`/`low_vram` XTTS до его удаления в #8 и будущие
  `instruct`). Экземпляр движка — на задание.

## Формат вывода и постобработка

Движок пишет готовый mp3 в `out_path`. Локальные движки (WAV) вызывают общие
хелперы из `app/engines/audio.py` (`postprocess_wav`, `encode_mp3`); edge
пишет mp3 напрямую без постобработки. Runner передаёт временный путь с
сохранением суффикса (`.tmp.mp3`) и атомарно переименовывает в целевой `.mp3`.

Попутно чинится латентный баг: раньше временный файл назывался
`chapter_..._part_....mp3.tmp` (суффикс `.tmp`), поэтому у локальных движков
`is_mp3` был `False`: в файл писались WAV-байты, mp3-конвертация не
срабатывала, а ffmpeg concat `-c copy` на таких файлах ломался.

## Подготовка текста

Нормализация (числа/пунктуация, ударения, pause hack) — внутри движка: runner
передаёт сырой чанк (нарезанный по `capabilities.max_chars`), движок сам
вызывает нужные функции `app/text_processing` (edge — `normalize_text_no_accents`;
qwen3tts — voicy сам ставит ударения RUAccent; silero — без ruaccent; legacy
xtts/vits — как раньше). `stress_marks` — декларативная capability для
`/engines`/доков. `text_sha256` манифеста считается по сырому чанку: старые
незавершённые задания при возобновлении один раз регенерируют чанк.

## Реестр и `auto`

`app/engines/registry.py` — явный упорядоченный список (id → фабрика +
метаданные), без декораторов и автоимпорта. API: `list_engines()`,
`create(name, request)`, `resolve_auto(request)`. `auto` — выбор движка на
старте задания по порядку предпочтения (первый доступный), без
рантайм-фейловера: упавший посреди работы движок переводит задание в паузу.
Порядок предпочтения: основной локальный (победитель A/B #4) → второй
локальный → edge → legacy (xtts/vits/sapi, пока не удалены #8). Id:
`qwen3tts`, `silero`, `edge`; legacy id (`xtts`, `hf_vits_local`, `sapi`) не
переименовываются. Явно запрошенный недоступный движок — ошибка, не тихий
фолбэк.

## Надёжность edge и слои retry

CircuitBreaker, блэклист голосов, кэш списка голосов, backoff/cool-down,
валидация длительности, задержка между запросами — только в
`app/engines/edge.py`; состояние уровня сервиса (модульный объект), переживает
экземпляр движка и задание. В `job_runner` остаётся один общий tenacity-retry
(3 попытки) для движков с `owns_retry=False`; edge — `owns_retry=True` (одна
внешняя попытка). MemoryError-shrink чанка — XTTS-специфика: уезжает в
XTTS-адаптер (или удаляется в #8), runner про MemoryError не знает.

## `/engines`

`GET /engines` = `{id: {name, capabilities: {...}, speakers: [{id, name}]}}`,
обход реестра; `speakers` из `engine.voices()` (edge — живой список с
кэшем/фолбэком). `deepspeed_available` остаётся только у xtts-записи до #8.
Проб доступности/health в `/engines` нет — GET остаётся быстрым; переделка UI —
отдельно (fog карты). Форма ответа совместима с текущим UI.

## Внешний сервис (voicy)

qwen3tts-адаптер — тонкий HTTP-клиент: сервис voicy уже запущен, адрес из
конфига (`VOICY_URL`, по умолчанию `http://127.0.0.1:8080`); движок не
запускает и не останавливает процесс. Недоступен → `EngineUnavailable`
(пауза). Запуск voicy — вне движка (скрипт/сервис-менеджер/вручную).

## Структура пакета и миграция

`app/engines/`: `base.py`, `registry.py`, `audio.py`, `edge.py`, `xtts.py`,
`hf_vits.py`, `sapi.py`; новые `qwen3tts.py`, `silero.py` добавляются при
интеграции. `app/tts_engine.py` удаляется целиком (без фасада-шима);
`job_runner.py`, `main.py` и тесты переключаются на `app.engines`;
`tests/test_xtts.py` уходит вместе с XTTS в #8.

## Рассмотренные альтернативы

- **ABC (`BaseEngine`) вместо `Protocol`** — отвергнуто: общего кода у
  движков мало; общие аудио-хелперы вынесены в `audio.py`, композиция вместо
  наследования.
- **Нормализация по capability-флагам в runner** — сохраняет хеши манифеста,
  но оставляет ветвление по движку в runner; выбрана нормализация внутри
  движка.
- **Отдельный venv/субпроцесс на движок (как `XTTS_PYTHON`)** — не нужен:
  Qwen3-TTS идёт через внешний Rust-сервис voicy (HTTP), Silero — обычная
  PyTorch-зависимость.
