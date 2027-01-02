# Исследование TTS-движков для озвучки книг (русский)

Дата: 2027-01-01. Проверялось по первичным источникам (model cards, репозитории, официальная документация) — ссылки в разделе 4.

Задача пользователя: максимальное качество звука + достаточно большой контекст синтеза (≥500 символов), чтобы предложения не рвались; edge-tts единственный приемлемый вариант, но это внешний облачный API.

---

## 1. Краткий вывод

1. **Qwen3-TTS (1.7B, 12Hz)** — главный кандидат на роль основного локального движка. Apache-2.0 (коммерческое использование свободно), 10 языков включая русский, клонирование голоса по 3 секундам аудио, управление стилем/эмоциями инструкциями, стриминг. В бенчмарке производителя на русском WER 3.212 против 3.878 у ElevenLabs (см. §4.1). Есть русская LoRA, научившая модель слушать знак ударения `U+0301` — идеально ложится на уже встроенный в репозиторий `ruaccent`.
2. **Silero TTS v5 (`v5_6_ru`)** — лучшее качество русского среди «лёгких» движков, 48 кГц, авто-ударения и омографы, SSML, реалтайм на CPU (в 36–85 раз быстрее реального времени). **Но: CC BY-NC 4.0 — некоммерческая лицензия** (MIT-варианты есть только для CIS-базовых моделей). Если проект некоммерческий — сильный кандидат.
3. **Azure Speech API** — прямой «наследник» edge-tts: тот же сервис Microsoft, те же голоса Dmitry/Svetlana/Dariya, но платно, без троттлинга IP, плюс HD-голоса `ru-RU-Lev/Masha/Grant/Harper:MAI-Voice-2` со стилями (adventurous, excited, serious…). Это дешёвый апгрейд облачной ветки без переделки пайплайна.
4. Запас: **VoxCPM2** (Apache-2.0, 2B, 30 языков с русским, VRAM ~8 ГБ) и **Fun-CosyVoice3** (Apache-2.0, 9 языков с русским, zero-shot клонирование) — оба активны, оба подходят как «движок-альтернатива» для A/B-оценки качества.

**Решение по текущим движкам (январь 2027):** из имеющихся в репо остаётся только edge-tts; XTTS, HF VITS и Windows SAPI удаляются — их качество не признано достаточным для реального использования. Аудит «что удалять, что из обвязки оставить» — §6.

**Важно про «контекст ≥500 символов»:** для edge-tts чанки уже 2500 символов и `razdel` не рвёт предложения (`app/text_processing.py:700-755`, `app/config.py:45`). Предложения рвутся только у XTTS — из-за аппаратного лимита GPT-декодера (~402 токена ≈ 300 символов, `app/tts_engine.py:1155-1198`). То есть проблема не в чанкинге как таковом, а в выборе движка: у современных LLM-движков (Qwen3-TTS, CosyVoice3, VoxCPM2) лимит на порядок выше, а просодия на границах чанков лечится передачей аудио предыдущего чанка как контекста (см. §5.3).

---

## 2. Анализ текущего состояния репозитория

### 2.1 Архитектура

FastAPI-сервис (`app/main.py`) + очередь задач в одном потоке (`app/job_runner.py:35-41`) + SQLite (`app/storage.py`). Движки выбираются в `TTSEngine._init_engine()` (`app/tts_engine.py:432-524`) по приоритету: XTTS → HF VITS → Edge → Windows SAPI. Единая точка синтеза — `TTSEngine.synthesize_to_file()` (`app/tts_engine.py:596-636`).

Пайплайн книги: загрузка `.txt`/`.fb2` → валидация FB2 (`app/text_processing.py:437-620`) → главы → чанки → нормализация → синтез по чанкам → WAV-постобработка (обрезка тишины, нормализация пика, `app/tts_engine.py:638-691`) → MP3 lameenc (`app/tts_engine.py:693-719`) → склейка ffmpeg concat (`app/job_runner.py:186-241`). Резюмирование — по manifest + sha256 текста чанка (`app/job_runner.py:254-271, 408-453`).

### 2.2 Чанкинг (главный вопрос пользователя)

`split_text_safely()` (`app/text_processing.py:700-755`): `razdel.sentenize` режет текст на предложения, предложения жадно упаковываются в чанки до `max_chars`; предложение длиннее лимита дорезается по пунктуации с порогом 60% (`PUNCTUATION_FALLBACK_RATIO`, `app/text_processing.py:707-726`).

Размер чанка на движок (`app/job_runner.py:287-293`):
- **Edge: 2500 символов** (`app/config.py:45`) — требование «≥500 символов без разрыва предложений» уже выполняется;
- **XTTS/VITS: 300 символов** (`app/config.py:11,16`) — узкое место.

Нормализация по движкам (`app/job_runner.py:309-321`): edge — только числа/пунктуация без ударений (нейросеть MS сама ставит просодию); XTTS — числа без ударений (BPE отбрасывает диакритику) + «pause hack» двойными пробелами; VITS — полный `ruaccent` + pause hack.

### 2.3 Боль: edge-tts

`docs/edge-tts.md` — подробные рабочие заметки; там же причина, почему вокруг edge накручен целый слой надёжности:

- Microsoft ротирует DRM-схему `Sec-MS-GEC-Version` — старые версии edge-tts получают 403 на каждый запрос (`docs/edge-tts.md` §1);
- стрим идёт в реальном времени — фиксированный таймаут резал здоровые запросы, таймаут сделан динамическим (`app/tts_engine.py:919-926`);
- троттлинг/блокировки IP по признаку `ConnectionClosedBeforeAudio` close 1006 — лечатся временем, а не ретраями (`docs/edge-tts.md` §4);
- Microsoft снимает голоса с продажи: `ru-RU-DariyaNeural` исчез в 2026-12, у ru-RU осталось 2 голоса (Dmitry, Svetlana) — `app/tts_engine.py:384-393, 826-832`;
- против деградации стоят: circuit breaker (`app/tts_engine.py:69-231`), блэклист голосов (`app/tts_engine.py:756-766, 1040-1063`), retry-цикл из 10 попыток с backoff и cool-down (`app/tts_engine.py:834-1129`), валидация длительности аудио ffprobe (`app/tts_engine.py:1362-1387`), пауза между запросами (`app/config.py:44`). При деградации джоб уходит в PAUSED, а не FAILED (`app/tts_engine.py:224-230`, `app/job_runner.py:173-178`).

Итог: **качество edge устраивает, но это чужой бесплатный эндпоинт без SLA** — весь код выше существует только чтобы переживать чужие блокировки. Плюс просодия не контролируется (нет SSML-управления, только `<prosody rate>` для темпа, `app/tts_engine.py:908-917`), и голосов всего два.

### 2.4 Боль: XTTS

- Модель заморожена: HF-репозиторий `coqui/XTTS-v2` последний раз обновлялся 2023-12-11, компания Coqui закрылась; веса под **Coqui Public Model License (некоммерческая)** — https://huggingface.co/coqui/XTTS-v2. Поддержку несёт форк `coqui-tts` (Idiap, https://github.com/idiap/coqui-ai-TTS, PyPI 0.29.0) — его репозиторий и использует (`requirements-gpu-py311.txt`).
- Жёсткий лимит GPT-декодера ~402 токена: в коде он обходится усечением текста до ~380 токенов (`app/tts_engine.py:1155-1198`) и monkey-patch'ем `char_limits["ru"]=600` (`app/tts_engine.py:272-287`). Отсюда чанки по 300 символов → просодия «обрывается» на каждом чанке, ударения модель ставит сама и ошибается (диакритика для неё невидима).
- Совместимость с новыми torch/transformers держится на шимах (`app/tts_engine.py:233-287`, `app/_xtts_synthesize.py`).

### 2.5 Среда исполнения

На этой машине GPU нет (`nvidia-smi` отсутствует, torch не установлен). При этом код нацелен на Windows-машину с NVIDIA: PowerShell-SAPI фолбэк (`app/tts_engine.py:721-750`), пути `%USERPROFILE%` (`app/tts_engine.py:22-48`), опции DeepSpeed/low_vram (`app/config.py:31-34`). XTTS-модель лежит в `xtts_models/v2.0.2/`, VITS — `utrobinmv/tts_ru_free_hf_vits_high_multispeaker` (`setup.py`). Значит, целевое железо пользователя — потребительский GPU (судя по low_vram — вероятно, 6–8 ГБ VRAM, разделённой с LLM).

---

## 3. Сравнительная таблица движков

Оценка «Качество RU» — по бенчмаркам производителей/сообщества и статусу поддержки (MOS/WER), не по личному слуху; источники в §4. «Контекст» — сколько текста можно подать за один вызов без разрыва предложений.

| Движок | Качество RU | Контекст / вызов | Стриминг | Лицензия | VRAM | Статус (янв 2027) |
|---|---|---|---|---|---|---|
| **Qwen3-TTS 1.7B** | очень высокое (RU WER 3.21 vs ElevenLabs 3.88, карточка) | длинный текст; стриминг от 1 символа; строгого лимита нет | ✅ (97 мс до первого пакета) | **Apache-2.0** | ~4–6 ГБ (оценка, bf16) | активен (push 2026-03) |
| **Silero v5_6_ru** | высокое (UTMOS-таблицы, 48 кГц, авто-ударения) | без жёсткого лимита; примеры режут по предложениям | ✅ | **CC BY-NC 4.0** (CIS-base — MIT) | CPU-реалтайм | активен (push 2026-10) |
| **VoxCPM2 (2B)** | высокое, 30 языков вкл. RU | длинный текст, стриминг | ✅ (RTF ~0.3 на 4090) | **Apache-2.0** | ~8 ГБ (карточка) | активен (push 2026-11) |
| **Fun-CosyVoice3 0.5B** | высокое, 9 языков вкл. RU | стриминг текста и аудио (150 мс) | ✅ | **Apache-2.0** | ~4–6 ГБ (оценка) | активен (push 2026-12) |
| **Chatterbox Multilingual V3** | хорошее, 23 языка вкл. RU | не документирован жёстко | частично | **MIT** | 0.5B, потреб. GPU | **архив** (объявлен unmaintained 2026) |
| **F5-TTS + F5-TTS_RUSSIAN** | хорошее для RU (стресс-метки `+`) | длинный текст | нет (по карточке) | код MIT; **веса CC-BY-NC** | потреб. GPU | очень активен (push 2027-01) |
| **OmniVoice (k2-fsa)** | RU есть (600+ языков) | zero-shot, длинный текст | ✅ | код Apache-2.0; **веса CC-BY-NC** | 0.6B backbone | активен (push 2026-11) |
| **XTTS-v2 (нынешний)** | среднее для RU | **~300 символов** (402 токена) | ❌ | **CPML (некоммерч.)** | ~4–8 ГБ | мёртв (2023), форк Idiap |
| **Piper (ru)** | базовое (5 голосов, все «medium») | по предложениям | ✅ | MIT | CPU | полумёртв (push 2025-08) |
| **Kokoro-82M** | **русского нет** | — | — | Apache-2.0 | CPU | без RU-голосов |
| **Bark** | слабый для RU | ~30 сек аудио за генерацию | ❌ | MIT | ~4 ГБ | заброшен (2024-08) |
| **Orpheus / Dia / MegaTTS3 / Voxtral TTS** | **русского нет** | — | — | Apache-2.0 / CC-BY-NC | — | — |
| **Azure Speech** (облако) | очень высокое (те же MS-голоса + HD MAI со стилями) | SDK сам режет длинный текст | ✅ | платно (за символ) | — | активно |
| **Google Cloud TTS** | высокое (Chirp3-HD для ru-RU) | **5000 байт/запрос** (~2500 симв.) | ✅ (10 КБ/поток) | платно | — | активно |
| **ElevenLabs** | очень высокое (v3/v4, 90+ языков) | не проверено (docs geo-blocked) | ✅ | платно, кредиты | — | активно |
| **Yandex SpeechKit** | высокое (русские голоса, neural) | не проверено (docs с капчей) | ✅ | платно | — | активно |

---

## 4. Детальный разбор кандидатов

### 4.1 Qwen3-TTS — рекомендуемый №1

- Карточка: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (Apache-2.0, paper arXiv:2601.15621). Линейка: 0.6B/1.7B, варианты Base (клонирование по 3 с аудио), CustomVoice (9 тембров + управление инструкциями), VoiceDesign (голос из текстового описания). Языки: zh, en, ja, ko, de, fr, **ru**, pt, es, it. Стриминг «от одного символа», задержка 97 мс.
- Бенчмарк карточки (TTS multilingual test set, WER↓ / speaker SIM↑), русский: 12Hz-1.7B — **WER 3.212, SIM 0.792**; ElevenLabs — 3.878 / 0.676; MiniMax — 4.281 / 0.761. (Оценка производителя, но с методикой и тестовым сетом.)
- Русский специфик: **sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf** (Apache-2.0, https://huggingface.co/sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf) — LoRA, после которой модель слушает `U+0301` (за́мок/замо́к); базовая модель знак не понимает. Формат GGUF/ONNX (llama.cpp + ONNX Runtime, без PyTorch), замер на RTX 3080. Использует `istupakov/russian_librispeech`. Это ложится на уже подключённый в репо `ruaccent`: та же диакритика, что в `normalize_text()` (`app/text_processing.py:148-154`).
- Инфраструктура: vLLM-Omni day-0 поддержка (карточка), 1.4M загрузок на HF.

### 4.2 Silero TTS v4/v5 — лучший «бесплатный русский», но NC

- Репозиторий: https://github.com/snakers4/silero-models (push 2026-10). Русский: `v5_6_ru` — 5 дикторов (aidar, baya, kseniya, xenia, eugene), 8/24/48 кГц, SSML, автоматические ударения и омографы; v4_ru — то же без v5-исправлений.
- Лицензия: **CC BY-NC 4.0** (бейдж и LICENSE в репо); явно: «All of the models are published under the main repo license (i.e. CC-NC-BY) except for the `base` cis-tts models, which are under MIT». Для личного некоммерческого использования — ок; для продажи аудиокниг — нет.
- Скорость/качество: wiki «Публичная документация по скорости и качеству работы» (https://github.com/snakers4/silero-models/wiki) — UTMOS по языкам CIS и 1/RTF 36–85× реального времени на 1–4 ядрах CPU (i9-10940X). То есть книга озвучивается быстрее, чем читается.
- Контекст: жёсткого лимита в документации нет; официальные примеры режут текст по предложениям (Colab в README). Для книги — тот же `split_text_safely`.

### 4.3 VoxCPM2 (OpenBMB)

- https://openbmb/VoxCPM2 (Apache-2.0, paper arXiv:2509.24650): 2B параметров, 30 языков включая русский, 48 кГц, 2M+ часов обучения, voice design + клонирование, стриминг RTF ~0.3 на RTX 4090, **VRAM ~8 ГБ** (карточка). Активно (push 2026-11, 47k звёзд). Ограничение карточки: «performance varies across languages» — для русского нужен слепой A/B.

### 4.4 Fun-CosyVoice3 (Alibaba)

- https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (Apache-2.0, paper arXiv:2505.17589): 9 языков (включая русский), zero-shot кросс-языковое клонирование, bi-streaming (текст-во-текст и аудио-во-аудио, 150 мс), инструкции (эмоция/темп/громкость). Репозиторий активен (push 2026-12).
- CosyVoice2 (предшественник) русского **не** поддерживал (zh/en/ja/ko + китайские диалекты) — русский появился только в v3.

### 4.5 Chatterbox (Resemble AI) — MIT, но архив

- https://huggingface.co/ResembleAI/chatterbox + https://github.com/resemble-ai/chatterbox: MIT, 23 языка включая русский, V3 multilingual 0.5B (голосоклонирование, сниженные галлюцинации), Turbo 350M / Nano 110M — только английский. README прямо: «this repository is not a Resemble AI product. The code stays public as an archive under the MIT license, with no support, updates, or paid tier» — то есть движок «заморожен при жизни». Брать можно (MIT!), но без надежды на апстрим.

### 4.6 F5-TTS и F5-TTS_RUSSIAN

- https://github.com/SWivid/F5-TTS: код MIT, **веса CC-BY-NC** («due to the training data Emilia»). Репозиторий очень активен (push 2027-01).
- Русская дообученная версия: https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN — **CC-BY-NC-4.0**, 5000 часов RU+EN, управление ударением символом `+` перед гласной (совместимо с `ruaccent`), сравнение демо с XTTS и FishSpeech: https://misha24-10.github.io/Misha24-10/. Актуальна версия v2 (2026-01).

### 4.7 XTTS-v2 (текущий локальный движок)

- https://huggingface.co/coqui/XTTS-v2: лицензия «coqui-public-model-license» (ссылка coqui.ai/cpml — сайт мёртв вместе с компанией), последний коммит 2023-12-11. Поддерживается только форком Idiap: https://github.com/idiap/coqui-ai-TTS (PyPI `coqui-tts` 0.29.0). Русский в 17 языках, но лимит 402 токена GPT-декодера — источник 300-символьных чанков в этом репо.

### 4.8 Piper

- https://github.com/rhasspy/piper (MIT) + голоса https://huggingface.co/rhasspy/piper-voices: для русского 5 голосов — denis, dmitri, irina, natasha, ruslan, **все качества «medium»** (VITS, 22.05 кГц). Реалтайм на CPU. Репозиторий последнего пуша 2025-08 — фактически сопровождение минимальное. Для «максимального качества» не подходит; подходит как офлайн-фолбэк без GPU.

### 4.9 Kokoro — русского нет

- https://github.com/hexgrad/kokoro, https://huggingface.co/hexgrad/Kokoro-82M (Apache-2.0, 82M): 54 голоса — только en/ja/es/fr/hi/it/pt/zh; `language` в карточке — `en`; русскоязычных файн-тюнов на HF не нашлось (поиск `kokoro russian` пуст). Исключить.

### 4.10 Bark — слабый русский, заброшен

- https://github.com/suno-ai/bark (MIT): в таблице языков Russian отмечен ✅, но README сам пишет «English quality is best for the time being» и «outputs could be anything from perfect speech to multiple people arguing at a baseball game» (галлюцинации — известная проблема для неродных языков). Последний пуш 2024-08. Для аудиокниг на русском не подходит.

### 4.11 Orpheus, Dia, MegaTTS3, Voxtral TTS — русского нет

- Orpheus (https://github.com/canopyai/Orpheus-TTS, Apache-2.0): multilingual-релиз покрывает zh, hi, ko, es/it, fr, de — русского нет (https://huggingface.co/collections/canopylabs/orpheus-multilingual-research-release-67f5894cd16794db163786ba).
- Dia (https://github.com/nari-labs/dia, Apache-2.0): «The model only supports English generation at the moment».
- MegaTTS3 (https://github.com/bytedance/MegaTTS3, Apache-2.0): «Supports both Chinese and English».
- Voxtral TTS (https://huggingface.co/mistralai/Voxtral-4B-TTS-2603, **CC-BY-NC-4.0**): языки en, fr, es, pt, it, nl, de, ar, hi — русского нет; ≥16 ГБ VRAM.
- StyleTTS2 (https://github.com/antoni-banrew/styletts2, MIT): заметных русских файн-тюнов на HF не обнаружено (поиск пуст); архитектура живёт дальше в Kokoro (у которого русского тоже нет).

### 4.12 Облако (помимо edge-tts)

- **Azure Speech** — то, чем edge-tts является на самом деле (тот же голосовой стек Microsoft). По https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts для ru-RU: стандартные neural `DmitryNeural`, `SvetlanaNeural`, `DariyaNeural` (тот же набор, что в edge) **плюс Neural HD `ru-RU-Lev:MAI-Voice-2`, `Masha`, `Grant`, `Harper` со стилями** (adventurous, caring, excited, serious…). Оплата за символ, SLA, SSML-просодия, стриминг (https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech). Даёт то, чего у edge нет: стабильность, больше голосов, управление просодией.
- **Google Cloud TTS** — лимит **5000 байт на запрос** (~2500 русских символов в UTF-8), стриминг 10 КБ/поток (https://cloud.google.com/text-to-speech/quotas). Голоса ru-RU: Standard A–E, Wavenet, и Chirp3-HD (Aoede, Charon, Fenrir, Kore, Leda, Orus, Puck, Zephyr) — https://cloud.google.com/text-to-speech/docs/list-voices-and-types.
- **ElevenLabs** — по README официального SDK (https://github.com/elevenlabs/elevenlabs-python): v4 — флагман, v3/v3-flash — 90+ языков, multilingual v2 — 29 языков; русский поддерживается. Точный лимит символов на запрос и цены с этой сети не проверялись (elevenlabs.io geo-restricted) — проверить на https://elevenlabs.io/docs/overview/models и https://elevenlabs.io/pricing.
- **Yandex SpeechKit** — русские голоса (включая neural и voice-design), оплата за символ; документация (https://yandex.cloud/en/docs/speechkit/concepts/voices) с этой сети не открылась (капча) — проверить вручную.

---

## 5. Рекомендации по развитию

### 5.1 Слой абстракции движка (сделать первым)

`TTSEngine` — это «бог-класс»: edge-логика (retry, breaker, блэклист) занимает ~60% файла и перемешана с XTTS/VITS/SAPI. Предложить:

```
app/engines/base.py      # Protocol: synthesize(text, out_path) -> None; capabilities: max_chars, streaming, voices()
app/engines/edge.py      # текущая edge-ветка как есть (breaker, retry)
app/engines/qwen3tts.py  # новый
app/engines/silero.py    # новый (если устроит NC-лицензия)
app/engines/xtts.py      # текущий XTTS (заморожен, без развития)
```

Реестр движков вместо if-цепочки в `_init_engine()` (`app/tts_engine.py:432-524`); `/engines` (`app/main.py:106-151`) строится из реестра. Manifest/resume (`app/job_runner.py`) не трогаем — они движко-агностичны. Это же даёт дешёвый A-B: одна книга, N движков, сравнение.

### 5.2 Первый новый движок: Qwen3-TTS 1.7B (+ ru-stress LoRA)

- Лицензия свободная, качество RU по публичному бенчмарку выше ElevenLabs, клонирование 3-сек референсом заменяет XTTS (`speakers/my_voice.wav` переиспользуется как есть).
- Интеграция: `transformers`-путь (`qwen-tts` пакет, bf16) или GGUF-путь через llama.cpp/voicy (без PyTorch — снимает конфликт зависимостей, который в этом репо решён отдельным venv `XTTS_PYTHON`).
- Ударения: включить `ruaccent` для этого движка (сейчас он выключен для edge/XTTS) — с LoRA-версией `U+0301` исполняется моделью; без LoRA — не включать (базовая модель знак коверкает).
- Стриминг и `instruct` (темп/эмоция) — будущие ручки UI поверх текущей `speed`.

### 5.3 Долгий контекст и просодия на границах чанков

- Правило чанкинга не менять: никогда не рвать предложение (уже так), целить в 1500–2500 символов для LLM-движков; для Qwen3-TTS/CosyVoice3/VoxCPM2 лимит — в токенах, а не символах, так что 2500 символов (~600–800 токенов) проходят свободно.
- Сглаживание границ: для движков с референсным аудио (Qwen3-TTS Base, CosyVoice3, VoxCPM2) подавать в качестве reference последние 5–10 секунд предыдущего чанка (или первый чанк главы как «якорь» тембра) — тембр и интонация перестают «перещёлкиваться» на стыках. Это то, что XTTS делает внутри себя и чего нет у edge.
- Для облачной ветки (Azure) — SSML `<break>` и стили HD-голосов вместо «pause hack» двойными пробелами (`app/job_runner.py:309-320`).

### 5.4 Облачная ветка: добавить Azure вместо роста ставок на edge

Держать edge как бесплатный фолбэк, но основным облаком сделать Azure Speech (тот же голосовой движок, те же Dmitry/Svetlana + HD-голоси со стилями, без IP-троттлинга и DRM-роллетки). Адаптер Azure тоньше edge-адаптера: breaker/блэклист остаются только у edge.

### 5.5 Очистка

Решение принято (январь 2027): из текущих движков остаётся **только edge-tts**, XTTS / HF VITS / SAPI удаляются — их качество не признано достаточным для реального использования. Полный аудит «что удалять, что оставить» — §6.

### 5.6 Порядок работ (предложение)

1. Адаптер Qwen3-TTS (transformers, bf16) + прогон `book_example/sample.fb2`, сравнение с edge вслепую (MOS 5 баллов, 3 слушателя). **До удаления старых движков** — они остаются фолбэком, пока новый не подтверждён.
2. Если качество подтвердится — ru-stress LoRA + интеграция `ruaccent` для этого движка.
3. Удаление XTTS / HF VITS / SAPI по чек-листу §6.4.
4. Рефакторинг: `app/engines/` + реестр — после удаления это три адаптера (edge, qwen3tts, +запасные), а не пять.
5. Адаптер Azure Speech (облачный SLA-путь).
6. По желанию: Silero v5 (если лицензия устраивает) как сверхбыстрый CPU-режим «черновик книги», VoxCPM2/CosyVoice3 — в A/B.

---

## 6. Аудит текущих движков: удаляем всё, кроме edge-tts

Решение владельца: результаты XTTS, HF VITS и Windows SAPI не признаны достаточными для реального использования; озвучка книг их не делается. Ниже — footprint каждого удаляемого движка, что из их обвязки полезно и должно пережить удаление, и порядок чистки.

### 6.1 Что удаляем: footprint по движкам

**XTTS v2 — самый тяжёлый балласт (≈660 строк кода + отдельный venv):**

| Что | Где |
|---|---|
| 12 функций: загрузка модели (fp16 / DeepSpeed / in-process), GPU↔CPU-переезд, latents, валидация текста под 402 токена, 3 пути синтеза (in-process, low-level, subprocess) — ~350 строк | `app/tts_engine.py:62-87, 290-395, 554-595, 1156-1332` |
| Subprocess-мост в отдельный venv (`XTTS_PYTHON`) | `app/_xtts_synthesize.py` (281 строка) |
| Конфиг: `xtts_max_chars=300`, `xtts_temperature/top_k/top_p/repetition_penalty`, `use_deepspeed`, `low_vram`, `max_chars_per_chunk=300` | `app/config.py:11-40`; `low_vram`/`use_deepspeed` тянутся через API → `app/main.py:193,220`, `app/job_runner.py:46,122,251` |
| Механизм отдельного venv (`XTTS_PYTHON`, coqui-tts требует Python <3.14) | `app/tts_engine.py:59-63`, `requirements-gpu-py311.txt` (coqui-tts, deepspeed) |
| Нормализация под BPE-вокаб XTTS + `normalize_text_for_xtts` | `app/text_processing.py:126-175` |
| Pause hack (двойные пробелы после `.!?`) — используется только VITS/XTTS-ветками | `app/job_runner.py:309-321` |
| Тесты | `tests/test_xtts.py` (+ упоминания в `test_api_fb2.py`, `test_api_jobs.py`) |
| Модель и реестр | `xtts_models/v2.0.2/`, `/engines` (`app/main.py:131-135`), README §3 и раздел XTTS-настроек |

**HF VITS (≈60 строк):** `_hf_vits_to_file` (`app/tts_engine.py:1131-1155`) + блок загрузки в `_init_engine` (`app/tts_engine.py:483-508`) + `/engines`-запись (`app/main.py:136-141`) + модель `tts_ru_free_hf_vits_high_multispeaker/` + «полная» ветка нормализации в `job_runner.py:319-321` (сам `normalize_text` с ruaccent остаётся — см. §6.2).

**Windows SAPI (≈60 строк):** `_sapi_to_file` (`app/tts_engine.py:721-768`) + финальный fallback в `_init_engine` (`app/tts_engine.py:521-524`) + `/engines`-запись (`app/main.py:147-150`).

### 6.2 Что полезно и должно пережить удаление

| Актив | Почему остаётся |
|---|---|
| Чанкинг `split_text_safely` (razdel, 2500 символов) | движко-агностичен, нужен всем новым движкам |
| FB2-валидация, главы, manifest/resume/sha256, WAV-постобработка, lameenc, ffmpeg concat | пайплайн книги не зависит от движка |
| Circuit breaker / retry / blacklist голоса | живут только ради edge — остаются с edge |
| Пайплайн `ruaccent` (полная нормализация с ударениями) | нужен для Qwen3-TTS + ru-stress LoRA (`U+0301`); сейчас эта ветка «задействована» лишь VITS — после удаления движков не удалять вместе с ними |
| `speakers/my_voice.wav` + `scripts/prepare_speaker.py` | референс клонирования; Qwen3-TTS Base принимает 3-сек референс — переиспользуется как есть (поправить целевую частоту 22050→что требует модель) |
| Идея subprocess/venv-изоляции (`XTTS_PYTHON`) | пригодится для GGUF-пути Qwen3-TTS (llama.cpp без PyTorch) — но как образец, не как код XTTS |

Удалять **нельзя** раньше времени: сегодня XTTS/VITS/SAPI — единственные офлайн-фолбэки, когда edge лежит (а он лежит: §2.3). После чистки сервис на 100 % зависит от сети — поэтому удаление идёт **после** подтверждения Qwen3-TTS (см. §5.6), и в идеале локальный движок уже занимает его место.

### 6.3 Что теряем и чем замещаем

| Функция | Кто давал | Замещение |
|---|---|---|
| Клонирование голоса | XTTS (CPML, мёртв) | Qwen3-TTS Base — 3-сек референс, Apache-2.0, качество выше |
| Офлайн-синтез при недоступном edge | XTTS / VITS / SAPI | Qwen3-TTS (GPU) или Silero v5 (CPU, если устроит NC-лицензия) |
| Pause hack | VITS/XTTS-ветки | edge в нём не нуждался; для новых движков — `instruct`/SSML вместо костыля |
| «Полная» нормализация с ударениями | ветка VITS | перепривязать к Qwen3-TTS + stress-LoRA |

### 6.4 Чек-лист удаления (порядок)

1. **UI/API:** убрать движки из `/engines` (`app/main.py:131-150`), убрать `use_deepspeed`/`low_vram` из формы (`app/main.py:193,220`) и из `job_runner` (поля payload).
2. **XTTS:** функции из `tts_engine.py` (см. таблицу §6.1), `app/_xtts_synthesize.py`, конфиг-ключи `xtts_*`/`use_deepspeed`/`low_vram`/`max_chars_per_chunk=300` (заменить на единый `max_chars_per_chunk=2500`), `XTTS_PYTHON`, coqui-tts/deepspeed из `requirements-gpu-py311.txt`, `normalize_text_for_xtts` + BPE-санитайзер (`text_processing.py:126-175`), pause hack (`job_runner.py:309-321`), `tests/test_xtts.py`, каталог `xtts_models/`, разделы README.
3. **HF VITS:** `_hf_vits_to_file` + блок init, каталог модели, `/engines`-запись, ветка нормализации `else` в `job_runner.py:319-321` (сам `normalize_text` — оставить).
4. **SAPI:** `_sapi_to_file`, финальный fallback в `_init_engine`, `/engines`-запись.
5. **После чистки:** в `/engines` добавить capability-флаги (`max_chars`, `needs_gpu`, `license`) — теперь они тривиальны для двух-трёх движков.

---

## Источники (первичные)

- Qwen3-TTS: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (карточка, бенчмарки, arXiv:2601.15621); https://github.com/QwenLM/Qwen3-TTS
- Qwen3-TTS RU stress LoRA: https://huggingface.co/sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf
- Silero: https://github.com/snakers4/silero-models (README, LICENSE, wiki UTMOS/RTF)
- VoxCPM2: https://huggingface.co/openbmb/VoxCPM2 (arXiv:2509.24650); https://github.com/OpenBMB/VoxCPM
- CosyVoice3: https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (arXiv:2505.17589); https://github.com/QwenAudio/CosyVoice
- Chatterbox: https://huggingface.co/ResembleAI/chatterbox; https://github.com/resemble-ai/chatterbox
- F5-TTS: https://github.com/SWivid/F5-TTS; RU-файн-тун: https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN
- OmniVoice: https://huggingface.co/k2-fsa/OmniVoice (arXiv:2604.00688)
- XTTS-v2: https://huggingface.co/coqui/XTTS-v2; форк: https://github.com/idiap/coqui-ai-TTS
- Piper: https://github.com/rhasspy/piper; голоса: https://huggingface.co/rhasspy/piper-voices
- Kokoro: https://github.com/hexgrad/kokoro; Bark: https://github.com/suno-ai/bark; Orpheus: https://github.com/canopyai/Orpheus-TTS; Dia: https://github.com/nari-labs/dia; MegaTTS3: https://github.com/bytedance/MegaTTS3; Voxtral TTS: https://huggingface.co/mistralai/Voxtral-4B-TTS-2603
- Azure: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts ; https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech
- Google: https://cloud.google.com/text-to-speech/quotas ; https://cloud.google.com/text-to-speech/docs/list-voices-and-types
- ElevenLabs: https://github.com/elevenlabs/elevenlabs-python (README: v4/v3, 90+ языков); docs и цены с этой сети недоступны (geo-restriction) — проверить вручную: https://elevenlabs.io/docs/overview/models
- Yandex SpeechKit: https://yandex.cloud/en/docs/speechkit/concepts/voices (страница закрыта капчей для автоматической проверки — уточнить вручную)

Не проверено из первичных источников в этой среде и помечено в тексте как «оценка»: VRAM Qwen3-TTS/CosyVoice3 (типичные значения для 0.5–1.7B bf16), точный лимит символов ElevenLabs, лимиты Yandex SpeechKit.
