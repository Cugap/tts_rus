# Qwen3-TTS 1.7B на CPU-only машине: жизнеспособность и поверхность интеграции

Исследование к issue #2 (wayfinder). Дата: 2027-01-01. Проверялось по первичным
источникам: карточки моделей на Hugging Face (через API и raw README), репозитории
GitHub, PyPI, arXiv, официальные issues. Перепроверялся раздел 4.1 документа
`docs/research/tts-engine-research.md`. Все ссылки — в конце.

## 1. Вердикт

**Работает медленно, но для пакетной озвучки книг жизнеспособен.**

- На CPU (путь GGUF: llama.cpp + ONNX Runtime, без PyTorch) независимые замеры
  дают **RTF ≈ 1.3–2.3** (1 секунда звука генерируется 1.3–2.3 с): voicy на
  i5-12600KF — «вдвое медленнее реального времени» (5.6 с звука за 10–13 с),
  конвертер HaujetZhao — RTF 1.3, qwen3-tts-rust — RTF 1.68 (Q5_K_M) / 1.87 (Q8_0).
- Это годится для ночного/фонового батча, но **не годится для интерактива**.
- Арифметика под допуск «2–3 часа на книгу»: при RTF ≈ 2 книга упрётся в
  ~1.5 часа готового звука. Полноценный роман (8–12 ч звука) на CPU — это
  10–25 часов генерации, т.е. сутки, а не 2–3 часа. Нужен замер на конкретном
  железе: RTF сильно зависит от CPU (один пользователь на Ryzen 7 8745HS получил
  RTF 1.2–1.4 даже на медленном PyTorch-пути).
- Официальный пакет `qwen-tts` (PyTorch/transformers) на CPU формально запускается
  (код device-агностичен, есть фолбэк на CPU), но не оптимизирован и сообществом
  на CPU не обжит: на fp16 CPU-генерация фактически виснет (issue #69),
  fp16 на CPU — ловушка, только `bfloat16`. **Основной CPU-путь — GGUF-рантаймы.**
- Русский вариант модели — связка **Base + ru-stress LoRA (sknyazev)**, и она
  существует именно в GGUF/ONNX-формате под CPU-рантаймы (llama.cpp + ONNX
  Runtime, «без PyTorch и без Python») — т.е. ударения по `U+0301` на CPU
  доступны, это не GPU-only.

## 2. Фактчек раздела 4.1 (`docs/research/tts-engine-research.md`)

| Утверждение §4.1 | Статус | Уточнение / источник |
|---|---|---|
| Apache-2.0 | ✅ подтверждено | `license:apache-2.0` в карточках; техрепорт: «release both tokenizers and models under the Apache 2.0 license» |
| 10 языков, вкл. ru | ✅ | zh, en, ja, ko, de, fr, ru, pt, es, it (README, карточки) |
| Стриминг, 97 мс до первого пакета | ✅ (заявка производителя) | «first audio packet immediately after a single character is input … 97 ms»; замеры, разумеется, не на CPU |
| Клонирование по 3-сек референсу (Base) | ✅ | «3-second rapid voice clone»; в API: `ref_audio` + `ref_text`, есть `x_vector_only_mode` (только сэмбл диктора, качество ниже) и переиспользуемый `voice_clone_prompt`. На практике voicy для клонирования берёт образцы 8–14 с |
| WER ru 3.212 vs ElevenLabs 3.878 | ✅ с важной оговоркой | 3.212 — результат **Base-модели в zero-shot** режиме (клонирование) на мультъязыковом тестсете MiniMax-Speech. Для CustomVoice (готовые тембры) русский хуже: **4.734** у 12Hz-1.7B-CustomVoice (и 4.444 у 25Hz-варианта). ElevenLabs в сравнении — **Multilingual v2**. SIM ru: 0.792 (Base 12Hz) vs MiniMax 0.761 vs ElevenLabs 0.676 |
| LoRA sknyazev …-stress-gguf: GGUF/ONNX, llama.cpp + ONNX Runtime, без PyTorch, замер на RTX 3080 | ✅ | Всё верно; см. §4 ниже. Ключевое: **CPU тоже проверен** — через voicy (см. §3) |
| vLLM-Omni day-0 | ✅ с оговоркой | Day-0 подтверждён, но на момент README — **только offline inference**; online serving обещан позже. Сообщество: RTF ≈ 1.6 на RTX 4090 (issue #89) |
| 1.4M загрузок | ✅ (уточнение) | CustomVoice — 1 436 766; Base — 4 900 374 (API HF) |
| VRAM ~4–6 ГБ (было помечено «оценка») | ⚠️ уточнено | Веса bf16 — 4.6 ГБ (CustomVoice 4 617 449 338 Б, Base 4 539 846 851 Б). Замеры полных стеков: GGUF q5_k-стек voicy — 5.5 ГБ VRAM (и 2.6 ГБ RAM); прежний Python-стек voicy — 9.3 ГБ; GGUF-конвейер HaujetZhao — ~1.8 ГБ VRAM на 1.7B q5_k. Итого: **6–8 ГБ VRAM для bf16-пути, ~2 ГБ для GGUF q5_k** |
| Контекст «длинный текст, строгого лимита нет» | ✅ подтверждено числом | У talker `max_position_embeddings = 32768` (config.json Base) — чанки 2500 символов (~600–800 токенов) проходят с огромным запасом |

Ещё важное уточнение к §4.1: у CustomVoice **нет русскоязычного нативного тембра** —
9 голосов это 5 китайских, 2 английских, 1 японский, 1 корейский. Каждый голос
«может говорить на любом языке модели», но рекомендация производителя — родной
язык. Для русской книги основной путь — **Base + клонирование** (в т.ч. ru-stress).

## 3. CPU-рантаймы: что реально существует и запускается

### 3.1 Официальный путь: пакет `qwen-tts` (PyTorch/transformers)

- PyPI `qwen-tts` 0.1.1 (2026-02-06), Python ≥3.9, зависимости: `transformers==4.57.3`,
  `accelerate`, `onnxruntime`, `torchaudio`, `librosa`, `soundfile`, `sox`, `gradio`.
- Код device-агностичен: `Qwen3TTSModel.from_pretrained(..., device_map=...)`,
  есть явный фолбэк `torch.device("cpu")` в `qwen_tts/inference/qwen3_tts_model.py`.
  Но все официальные примеры — `device_map="cuda:0"` + flash-attn (GPU-only).
- **CPU-статус: официально не поддерживается и не тестировался** (поддержка
  Apple/MPS тоже в открытых issues: #124, #345). Практика сообщества:
  - fp16 на CPU — фактически нерабоче: на M4 Pro `device_map="cpu", dtype=float16`
    «крутится 20+ минут и не останавливается» (issue #69); решение — `mps`+`bfloat16`.
  - Единичный замер bf16 на CPU: Ryzen 7 8745HS, RTF 1.2–1.4 (issue #171).
- **Стоковый PyTorch-путь медленный даже на GPU** — это главный сюрприз:
  RTX 5090 — RTF ~10 (при загрузке GPU 4–5%), 4070 Ti Super — ~5, RTX 3060 — ~5,
  2080 Ti — ~5, Tesla P40 — ~2 (issue #89, 30+ комментариев). Причина —
  16-кодбуковый кодек: на 1 секунду звука приходится 12.5 кадров × 16 кодбуков
  авторегрессии (из 12.5×16=200 шагов основная часть — лёгкий предсказатель).
  Оптимизированный форк `dffdeeq/Qwen3-TTS-streaming` (torch.compile + CUDA graphs)
  даёт RTF 0.25–0.35 на 4090/5090/5070 Ti, но это форк, не апстрим.

**Вывод:** на CPU этот путь брать нельзя (не тестировался, fp16-ловушка,
отсутствие оптимизаций). Он интересен только как эталон качества для A/B на GPU.

### 3.2 GGUF-путь: llama.cpp + ONNX Runtime (рекомендуемый CPU-путь)

Цепочка существует целиком и работает без PyTorch:

1. **Конвертер**: [HaujetZhao/Qwen3-TTS-GGUF](https://github.com/HaujetZhao/Qwen3-TTS-GGUF)
   (MIT, 200★, активен) — экспорт talker в GGUF (квантование q5_k/q8_0),
   предсказателя в GGUF (q8_0), энкодеров/декодера в ONNX; пинит llama.cpp b10621;
   бэкенды CUDA/Vulkan, CPU по умолчанию. Замеры автора: **CPU RTF 1.3**,
   RTX 5050 RTF 0.35, iGPU RTF 1.3; «без дискретной GPU RTF<1 получить сложно».
   VRAM 1.7B-сетапа q5_k ≈ 1.8 ГБ. Важная деталь: **узкое место — предсказатель
   (0.1B), а не talker**, поэтому 0.6B-модель почти не быстрее 1.7B.
2. **voicy** ([olluorg/voicy](https://github.com/olluorg/voicy), MIT) — Rust-бинарник
   «сервер голоса»: llama.cpp + ONNX Runtime + CTranslate2, без Python/torch,
   OpenAI-совместимый API (`/v1/audio/speech`), очередь задач с id/прогрессом/
   отменой/webhook, клонирование по образцу 8–14 с, авто-простановка ударений
   (RUAccent в Rust + словарь произношений), форматы wav/opus/mp3/flac/aac/pcm.
   **CPU явно проверен**: «Linux x86-64, без видеокарты — проверено: вдвое
   медленнее реального времени»; i5-12600KF (WSL2): 5.6 с звука за 10–13 с
   (RTF ≈ 1.8–2.3). На RTX 3080: RTF ×3.7–4.2, VRAM всей сборки 5.5 ГБ, RAM 2.6 ГБ.
   Флаг `--cpu` / `FORCE_CPU=1`. `voicy setup` скачивает ~8 ГБ весов и библиотек.
3. **qwen3-tts-rust** ([cgisky1980/qwen3-tts-rust](https://github.com/cgisky1980/qwen3-tts-rust))
   — ещё один Rust-рантайм (llama.cpp b7885 + ONNX, Vulkan/Metal/CUDA).
   Замеры: **CPU Q5_K_M RTF 1.677, Q8_0 RTF 1.866** (Windows, среднее по 10 прогонам);
   CUDA Q5_K_M RTF 0.553. ⚠️ **лицензия в репозитории не указана** — для проекта
   не брать, только как подтверждение работоспособности стека на CPU.

### 3.3 ru-stress LoRA и CPU

[sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf](https://huggingface.co/sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf)
(Apache-2.0, 470k загрузок, обновлён 2026-09):

- LoRA ранга 16 (17.4 млн параметров, ~1% модели) к **Base**, влита в веса говорящей
  части; обучена на Russian LibriSpeech (11.9 ч, ударения размечены RUAccent) +
  3000 фраз со сдвинутыми ударениями. Учить пришлось специально: базовая модель
  знак `U+0301` не понимает и коверкает слово со знаком.
- Формат — **именно GGUF (talker q5_k 1.0 ГБ / q8_0 1.5 / f16 2.8) + ONNX
  (декодер fp16 230 МБ, энкодеры) + .npy эмбеддинги**, «для llama.cpp и ONNX
  Runtime, без PyTorch и без Python». Сделана под voicy, и voicy берёт её по
  умолчанию на русском — **CPU-замеры voicy (RTF ~2) сделаны на этой же модели**.
  Ответ на вопрос тикета: **LoRA работает с CPU-рантаймами, не только GPU**.
- Квантование ударения не ломает: следование знаку f16 — 44%, q5_k — 43%.
- Качество (замер автора на RTX 3080, автоматический измеритель по контуру
  громкости, предел 66%): следование знаку 26%→43%; CER обратного распознавания
  3.6%→4.3% (ДИ разницы −0.15…+1.65 п.п. — регресс на грани шума); сходство
  голоса 0.985→0.983. Ограничения автора: ошибки RUAccent (омографы в начале
  предложения, англицизмы кириллицей), «сильные привычки» слов, слепой тест не
  делался (слушал один человек). Только русский.
- Полный набор файлов ~7 ГБ на диске; в рантайме (q5_k) — заметно меньше (см. RAM ниже).

### 3.4 Требования к RAM на CPU

- GGUF-стек (voicy, q5_k): измерено **2.6 ГБ RAM** (на машине с GPU; на CPU
  порядок тот же + контекст llama.cpp) — talker q5_k 1.0 ГБ + предсказатель
  151 МБ + ONNX-декодер 230 МБ + эмбеддинги 866 МБ + энкодеры ~270 МБ.
  Комфортно в машине с 8 ГБ, хорошо с 16 ГБ.
- PyTorch bf16 (если кто-то всё же захочет CPU): веса 4.6 ГБ + оверхед torch —
  ориентировочно 8–10 ГБ, но путь не тестировался (см. §3.1).

## 4. GPU-вариант

- **bf16 (transformers/qwen-tts)**: веса 4.6 ГБ; полные стеки: 5.5 ГБ VRAM
  (GGUF-стек voicy на 3080), 9.3 ГБ (прежний Python-стек voicy). Итого реалистично
  **6–8 ГБ VRAM** — подходит под потребительские 8–10 ГБ карт (3080/4070 и т.п.).
  Скорость стокового пакета плохая (RTF 2–10), для GPU-продакшена — vLLM-Omni
  или оптимизированные форки.
- **vLLM-Omni**: day-0 поддержка (README), offline inference, примеры в
  `examples/offline_inference/text_to_speech/qwen3_tts/`; community RTF ≈ 1.6
  на 4090. Online serving на момент README не был.
- **GGUF на GPU**: тот же voicy на RTX 3080 — RTF ×3.7–4.2 (минута речи за 15 с),
  5.5 ГБ VRAM; HaujetZhao-стек на RTX 5050 — RTF 0.35 при ~1.8 ГБ VRAM.
  Это лучший «дешёвый GPU» путь: тот же GGUF, что на CPU, просто на Vulkan/CUDA.

## 5. Поверхность интеграции для tts_rus

### 5.1 CPU (рекомендуемый основной путь)

**voicy как отдельный локальный сервис** + тонкий адаптер движка:

- API OpenAI-совместим: `POST /v1/audio/speech` (`model=tts-1`, `voice`, `input`,
  `response_format=wav`), для длинного — задания с прогрессом/отменой/webhook
  (очередь есть и в voicy, и в нашем `job_runner` — достаточно не дублировать).
- Клонирование: `voicy add-voice образец.wav мой-голос` — наш
  `speakers/my_voice.wav` переиспользуется (voicy хочет 8–14 с образца и сам
  делает его расшифровку; в отличие от XTTS, ref_text не нужно готовить руками).
- Ударения: voicy сам ставит `U+0301` (RUAccent в Rust + словарь) и модель
  дообучена на знаке — наша `normalize_text()` с ruaccent ложится один в один;
  при интеграции через voicy двойную работу можно не делать (отключается
  `--no-stress`).
- Изоляция: один бинарник или docker-образ, без Python-зависимостей — решает
  ту же проблему, ради чего в репо когда-то заводили `XTTS_PYTHON`-venv.
- Формат выхода — wav/opus/mp3/flac, наш WAV-постпроцессинг не меняется.

Альтернатива (если не хочется внешнего сервиса): конвейер HaujetZhao
(Python + llama.cpp + ONNX) как subprocess-мост — но это по сути самописный
мини-voicy, больше своего кода.

### 5.2 GPU

- Адаптер `app/engines/qwen3tts.py` поверх `qwen-tts` (bf16, `device_map="cuda:0"`)
  — для A/B качества и стриминга; закладывать в план только с пониманием, что
  стоковая скорость плохая (issue #89) и придётся брать vLLM-Omni или форк.
- Тот же GGUF-стек на GPU (Vulkan/CUDA) — дешевле по VRAM и быстрее стокового
  PyTorch; для нашего батч-сценария это, вероятно, и есть «GPU-вариант».

### 5.3 Что из фактов влияет на пайплайн

- Контекст talker 32768 токенов — чанки 2500 символов (`app/config.py:45`)
  остаются верным размером; разрыва предложений нет.
- Стриминг (97 мс) для озвучки книги не нужен — это фича интерактива; на CPU
  он и не ожидается быстрым.
- `voice_clone_prompt` (переиспользуемый промпт клона) — прямая ручка для
  §5.3 основного документа: якорь тембра на главу / хвост предыдущего чанка.
- Известный открытый баг 12Hz-линейки: периодическое ~40 мс эхо в звуке
  (issue #386) — следить при приёмке.

## 6. Итоговая таблица замеров скорости (RTF = сек_генерации / сек_звука)

| Путь | Железо | RTF | Источник |
|---|---|---|---|
| voicy GGUF q5_k (CPU) | i5-12600KF, WSL2 | ≈1.8–2.3 | README voicy («вдвое медленнее реального», 5.6 с за 10–13 с) |
| HaujetZhao GGUF (CPU) | CPU автора | 1.3 | readme.en.md |
| qwen3-tts-rust (CPU) | Windows, CPU | 1.68 (Q5_K_M) / 1.87 (Q8_0) | README, 10 прогонов |
| qwen-tts PyTorch bf16 (CPU) | Ryzen 7 8745HS | 1.2–1.4 | issue #171, единичный отзыв |
| qwen-tts PyTorch fp16 (CPU) | M4 Pro | зависание 20+ мин | issue #69 |
| qwen-tts сток (GPU) | 5090 / 4070TiS / 3060 / P40 | ~10 / ~5 / ~5 / ~2 | issue #89 |
| vLLM-Omni (GPU) | RTX 4090 | ~1.6 | issue #89, комментарий |
| dffdeeq-форк (GPU) | 5090 / 4090 / 5070Ti | 0.25–0.35 | issue #89 |
| voicy GGUF (GPU) | RTX 3080 | 0.24–0.27 (×3.7–4.2) | README voicy |
| HaujetZhao GGUF (GPU) | RTX 5050 | 0.35 | readme.en.md |

## 7. Не проверено / риски

- Точная ASR-методика WER в техрепорте (какая ASR-модель транскрибировала) —
  в извлечённом тексте не найдена; тестсет — мультъязыковый набор из статьи
  MiniMax-Speech (Zhang et al., 2025a), zero-shot клонирование.
- Частота дискретизации выхода модели напрямую не верифицирована
  (в конфиге зафиксирован входной sample_rate энкодера диктора 24 кГц).
- Все CPU-замеры — consumer-железо одного-двух энтузиастов; на конкретном CPU
  пользователя нужен собственный замер (у voicy есть `scripts/acceptance.py`).
- voicy — молодой проект с одним мейнтейнером (MIT); qwen3-tts-rust — без лицензии.
- ru-stress LoRA: возможный микро-регресс CER (ДИ разницы до +1.65 п.п.),
  слепой слуховой тест не проводился.
- 12Hz-эхо (issue #386) открыт.

## Источники (первичные)

- Qwen3-TTS GitHub (README, quickstart, vLLM-секция, evaluation):
  https://github.com/QwenLM/Qwen3-TTS
- Карточки: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice ·
  https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base (config.json:
  talker 28×2048, max_position_embeddings=32768)
- Техрепорт: https://arxiv.org/abs/2601.15621 (тестсет — multilingual test set
  из Zhang et al., 2025a = MiniMax-Speech; ElevenLabs baseline = Multilingual v2)
- PyPI: https://pypi.org/p/qwen-tts (0.1.1, transformers==4.57.3)
- Issues QwenLM/Qwen3-TTS: #89 (скорость на GPU, vLLM-Omni RTF, форк dffdeeq),
  #171 (CPU RTF 8745HS), #69 (fp16 CPU зависание), #386 (эхо), #124/#345 (MPS)
  https://github.com/QwenLM/Qwen3-TTS/issues/89 ·
  https://github.com/QwenLM/Qwen3-TTS/issues/171 ·
  https://github.com/QwenLM/Qwen3-TTS/issues/69
- ru-stress LoRA: https://huggingface.co/sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf
  (README: методика, файлы, лицензии, ограничения)
- voicy: https://github.com/olluorg/voicy (README: CPU-проверка, замеры, API,
  лицензии)
- GGUF-конвертер: https://github.com/HaujetZhao/Qwen3-TTS-GGUF (MIT; CPU RTF 1.3,
  VRAM ~1.8 ГБ, пин llama.cpp b10621)
- qwen3-tts-rust: https://github.com/cgisky1980/qwen3-tts-rust (CPU RTF 1.68/1.87;
  лицензии нет)
- vLLM-Omni: https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/quickstart/ ·
  примеры: examples/offline_inference/text_to_speech/qwen3_tts в
  https://github.com/vllm-project/vllm-omni
