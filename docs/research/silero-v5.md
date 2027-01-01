# Silero TTS v5_6_ru: проверка фактов и поверхность интеграции

Тикет: #3. Проверялись утверждения из `docs/research/tts-engine-research.md` §4.2.
Дата проверки: 2027-01-01. Первичные источники: репозиторий https://github.com/snakers4/silero-models (README, LICENSE, LICENSE_CIS, models.yml, wiki, issues), https://github.com/snakers4/silero-stress, PyPI, models.silero.ai, Hugging Face API. Репозиторий активен: последний push 2026-10-15, 6300 звёзд.

## 1. Вердикт

**v5_6_ru пригоден как основной локальный CPU-движок для некоммерческого проекта.** Качество русского — лучшее среди «лёгких» движков (48 кГц, авто-ударения+омографы+вопросы+восклицания из коробки), скорость на CPU — десятки× реального времени (§5). Лицензия CC BY-NC-SA 4.0 — для личного некоммерческого использования подходит (важно: не просто BY-NC, а с ShareAlike — §2). Голосов 5, клонирования нет — если нужен «свой» голос, это Qwen3-TTS, не Silero. Есть полностью MIT-путь для русского (cis_base + silero-stress), но он хуже звучит и требует ручной расстановки ударений (§2.2).

## 2. Лицензия

### 2.1 v5_6_ru — CC BY-NC-**SA** 4.0 (не просто BY-NC)

- Бейдж в README говорит «CC BY-NC 4.0», но **файл LICENSE — это «Attribution-NonCommercial-ShareAlike 4.0 International»**, т.е. CC BY-NC-SA 4.0: https://github.com/snakers4/silero-models/blob/master/LICENSE. Исходный текст §4.2 («CC BY-NC 4.0») — неточность: есть ещё ShareAlike. Практически: SA касается распространения изменённой самой модели (дообучение + раздача), а не сгенерированного аудио (в нём нет выразительного контента модели, только наш текст); для нашего сценария (некоммерческая озвучка книг для себя) NC — единственное существенное ограничение.
- README, раздел Licence (дословно): «All of the models are published under the main repo license (i.e. CC-NC-BY) except for the `base` cis-tts models, which are under MIT» — https://github.com/snakers4/silero-models#licence.
- `v5_cis_ext` — тоже CC-NC-BY (README, раздел V5 CIS Ext Models).
- Некоммерческое использование прямо одобрено: wiki-страница «Направления прикладного использования моделей синтеза» прямо перечисляет «хобби-проекты (например, озвучка детских сказок)» — https://github.com/snakers4/silero-models/wiki/Направления-прикладного-использования-моделей-синтеза
- Мелкая несостыковка: у PyPI-пакета `silero` в setup.cfg классификатор «License :: OSI Approved :: MIT License» (https://github.com/snakers4/silero-models/blob/master/setup.cfg) — противоречит LICENSE репо; ориентироваться нужно на LICENSE/LICENSE_CIS, не на метаданные пакета.

### 2.2 MIT-вариант для русского — есть, с оговорками

- **`v5_cis_base` / `v5_cis_base_nostress` поддерживают русский** дикторами с префиксом `ru_` (README, таблица V5 CIS Base: «all of these speakers, but with `ru_` prefix | ru (Russian)»). Лицензия — MIT: https://github.com/snakers4/silero-models/blob/master/LICENSE_CIS
- Оговорки:
  1. **Нет авто-ударений и омографов** — модель ожидает проставленное ударение знаком `+` перед гласной (`к+ошка`); для славянских языков это обязательно (README V5 CIS Base; issue #316, maintainer: «v5_cis_base ожидает на вход русский текст с расставленными ударениями»).
  2. Сообщество жалуется на качество `ru_*` дикторов cis_base («половина похожа на роботов») — issue #316: https://github.com/snakers4/silero-models/issues/316. Поддерживаемый maintainer'ом ответ: расставьте ударения акцентором.
  3. UTMOS русского у cis_base 3.04±0.02 (nostress 2.97) против контроля-записи 3.08 — близко, но это cis_base, не v5_6_ru: https://github.com/snakers4/silero-models/wiki/Публичная-документация-по-скорости-и-качеству-работы
- **Официальный MIT-акцентор прилагается**: https://github.com/snakers4/silero-stress — «automated stress and homograph disambiguation for the Russian language», лицензия MIT (подтверждена через GitHub API), `pip install silero-stress`, зависимость только torch, ~50 МБ, ~4 млн слов со 100% точностью, омографы F1 0.92, ~30 мс на 400-символьное предложение на 1 потоке CPU. Т.е. полный MIT-путь для русского существует: `v5_cis_base_nostress` + `silero-stress` (ударения в формате `+`, не U+0301 — конвертация из ruaccent тривиальна).
- Для нашего проекта (некоммерческий) практический вывод: брать v5_6_ru под CC BY-NC-SA, MIT-ветка не нужна.

## 3. Что умеет v5_6_ru (дикторы, 48 кГц, SSML, ударения)

Источник: README, таблица раздела V5 — https://github.com/snakers4/silero-models#v5

| Утверждение §4.2 | Статус | Факт |
|---|---|---|
| 5 дикторов (aidar, baya, kseniya, xenia, eugene) | ✅ подтверждено | ровно так; у v5_4_ru нет eugene, у v5_5_ru нет emphasis |
| 8/24/48 кГц | ✅ подтверждено | `sample_rate: [8000, 24000, 48000]` в models.yml (https://github.com/snakers4/silero-models/blob/master/models.yml, v5_6_ru) |
| SSML | ✅ подтверждено | V5-модели поддерживают SSML; параметр `ssml_text` в `apply_tts`; теги: `speak`, `break` (time/strength), `prosody` (rate/pitch), `p`, `s` — https://github.com/snakers4/silero-models/wiki/SSML |
| авто-ударения и омографы | ✅ подтверждено | таблица V5: у v5_6_ru ✅ авто-ударения / ✅ омографы / ✅ вопросы / ✅ emphasis&exclamations (у v5_5 emphasis ❌) |
| v4_ru — «то же без v5-исправлений» | ⚠️ уточнение | у v4_ru есть авто-ударения и диктор `random`, но **нет** решателя омографов (это фича v5); SR те же 8/24/48 |

Ручные ударения тоже работают: `+` перед гласной поверх авто-расстановки (пример в README: `В недрах тундры выдры в г+етрах т+ырят...`); флаги `put_accent`, `put_yo`, `put_stress_homo`, `put_yo_homo` в `apply_tts` (Colab examples_tts.ipynb).

## 4. Клонирование голоса — нет

- Публичные модели — **только фиксированные дикторы**. Есть генератор случайного голоса: `speaker='random'` + `model.save_random_voice(path)` + `voice_path=` при последующих вызовах — тембр запоминается и переиспользуется, но это **не** клон по референсному аудио (Colab examples_tts.ipynb, разделы «Random speaker»).
- Кастомные дикторы — платная EE-услуга: «Model customization / Model adaptation» отмечены только у EE (https://github.com/snakers4/silero-models/wiki/Licensing-and-Tiers), адаптация обсуждается по запросу (https://github.com/snakers4/silero-models/wiki/Model-Adaptation). Публичного API обучения нового диктора нет.
- Для «голоса хозяина» остаётся Qwen3-TTS Base (3-сек референс) — как и решено в §5.2 основного исследования.

## 5. Скорость на CPU

### 5.1 Что меряно в вики

Страница «Публичная документация по скорости и качеству работы» (https://github.com/snakers4/silero-models/wiki/Публичная-документация-по-скорости-и-качеству-работы):

- 1/RTF = **36.48 ± 0.54** на 1 потоке CPU, **85.72 ± 1.90** на 4 потоках;
- железо: **Intel Core i9-10940X @ 3.30GHz** (14-ядерный HEDT);
- важная деталь: страница про **v5_cis_base** модели (UTMOS-таблица там же — для cis_base). Для v5_6_ru (модель крупнее: 148 МБ против 92 МБ у cis_base, проверено HEAD-запросами) скорость будет ниже — см. оценку ниже.

### 5.2 Оценка для целевой машины (AMD Ryzen AI MAX+ 395, 32 потока, до 5.19 ГГц)

- v5_6_ru крупнее cis_base (148 МБ против 92 МБ, проверено HEAD-запросом к models.silero.ai), т.е. медленнее вики-цифр cis_base; правдомерная оценка на современном десктопном CPU — порядка 20–50× реального времени на 4 потоках (оценка, не замер).
- Даже на нижней границе книга ~10 часов аудио озвучивается за ~30–50 минут — в пределах допустимого «2–3 часа» из обсуждения тикета.
- Прямой замер на этой машине не снят: models.silero.ai при скачивании v5_6_ru режет скорость до ~20–100 КБ/с (файл 148 МБ качался >1 ч обрывами), Range-запросы сервер отдаёт битыми (часть больше запрошенного диапазона, zip не читается). Скрипт замера приложен: `docs/research/silero_bench.py` (1/4/8/32 потоков, текст ~900 символов, 48 кГц) — прогнать после нормального скачивания модели.

## 6. Поверхность интеграции

- **Только PyTorch (официально).** ONNX для TTS официально не отдаётся: maintainer в issue #283 — «opening up for ONNX would expose too much internal workings, especially for models with accentor / homograph solver» (https://github.com/snakers4/silero-models/issues/283); в issue #334 — «Typically we reserve onnx and mobile-friendly builds for commercial customers» (https://github.com/snakers4/silero-models/issues/334).
- Три официальных пути загрузки (README, Installation and Basics):
  1. `torch.hub.load('snakers4/silero-models', model='silero_tts', language='ru', speaker='v5_6_ru')`;
  2. `pip install silero` → `from silero import silero_tts` (те же 1.12+);
  3. standalone: скачать `https://models.silero.ai/models/tts/ru/v5_6_ru.pt` (**147.7 МБ**) и `torch.package.PackageImporter(...).load_pickle("tts_models", "model")` — «Standalone usage only requires PyTorch 1.12+ and the Python Standard Library».
- Зависимости PyPI-пакета `silero` 0.5.5: `python >=3.7`, `torch>=1.12.0`, `omegaconf>=2.1.0`, `numpy>=1.23.0` (setup.cfg; PyPI API). README уточняет: torch 2.0+ для v4/v5; torchaudio не нужен для работы; omegaconf убираем, если не грузим все конфиги.
- **ONNX-обходняки (неофициальные):** `some1-in-here/silero-tts-onnx` — torch-free ONNX-конвейер v5 под CC BY-NC-SA 4.0 (issue #334); `ttsfree/silero-v5-cis-base-nostress-onnx` на HF — community-экспорт MIT cis_base; `aiparkmsg/silero-tts-v5_6-ru` — нарезка v5_6_ru на TorchScript Lite/ExecuTorch/ONNX (CC-BY-NC-SA). Для CPU-режима нам это не нужно — torch CPU-wheel ставится рядом.
- Официальный **TorchScript JIT** есть только для MIT cis_base: `v5_cis_base_nostress.jit` (https://models.silero.ai/models/tts/ru/v5_cis_base_nostress.jit, ноутбук v5_cis_base_jit.ipynb) — чистый `torch.jit.load`, вход: тензор токенов + id диктора.
- На Hugging Face **официальных моделей Silero TTS нет** — хостинг models.silero.ai (проверено через HF API: только community-зеркала).
- Интеграция в наш пайплайн: `model.apply_tts(text=..., speaker=..., sample_rate=48000)` возвращает float-тензор → WAV-постобработка (`app/tts_engine.py:638-691`) и lameenc переиспользуются как есть; частота 48 кГц выше текущих 22050 — ресемпл не нужен, MP3-кодировщик 48 кГц поддерживает.

## 7. Максимальный размер текста на запрос / чанкинг

- Жёсткого лимита в README/wiki нет; официальные примеры (Colab) подают по одному-два предложения за вызов.
- Практический лимит из issue #303: модель предупреждает `Text string is longer than 1000 symbols.`; maintainer: «Try text shorter than 1000 symbols» (https://github.com/snakers4/silero-models/issues/303). Предупреждение шло из v3-пакета; для v5_6_ru жёсткого отказа нет, но совет maintainer'а (<1000 символов на вызов) — актуальный ориентир.
- Просодия на стыках длинных вызовов нестабильна, поэтому наш `split_text_safely` (razdel, не рвёт предложения) остаётся правильным подходом — режем по предложениям.
- Рекомендация для `app/config.py`: для silero-движка `max_chars_per_chunk ≈ 900–1000` (против 2500 у edge). При 1/RTF из §5 книга всё равно озвучивается за минуты.

## 8. Итоговая сводка правок к §4.2

1. Лицензия: не «CC BY-NC 4.0», а **CC BY-NC-SA 4.0** (файл LICENSE); MIT-вариант для ru **есть** — `v5_cis_base(_nostress)` + `ru_*` дикторы + MIT-акцентор `silero-stress`, но звучит хуже v5_6_ru и требует ударений `+`.
2. Скорость 36–85× — подтверждено, но это **cis_base на i9-10940X (1–4 потока)**; для v5_6_ru ожидаемо ниже (модель в 1.6× крупнее) — порядок 20–50× на десктопном CPU (оценка; прямой замер не снят из-за throttling у models.silero.ai, скрипт приложен).
3. v4_ru — без решателя омографов (не «то же без исправлений»).
4. Клонирования голоса нет — только 5 дикторов + сохраняемый случайный голос.
5. ONNX официально нет (только PyTorch; JIT — лишь для cis_base).
6. Лимит текста: практически ~1000 символов на вызов (warn + совет maintainer'а), чанки режем ≤1000.
