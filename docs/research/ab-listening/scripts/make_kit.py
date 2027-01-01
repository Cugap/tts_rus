#!/usr/bin/env python3
"""Build the blind A/B listening kit from raw samples (prototype, #4)."""
import json
import random
import shutil
from pathlib import Path

ROOT = Path("/home/ruslan/misc/tmp/ab-kit")
RAW = ROOT / "raw"
KIT = ROOT / "kit"
SEED = 20270101

CHAPTER = [
    ("edge_dmitry_chapter.mp3", "edge", "ru-RU-DmitryNeural", "plain"),
    ("edge_svetlana_chapter.mp3", "edge", "ru-RU-SvetlanaNeural", "plain"),
    ("qwen_turgenev_chapter.mp3", "qwen3tts", "turgenev", "plain (voicy auto RUAccent)"),
    ("qwen_dostoevsky_chapter.mp3", "qwen3tts", "dostoevsky", "plain (voicy auto RUAccent)"),
    ("silero_aidar_chapter.mp3", "silero", "aidar", "plain"),
    ("silero_baya_chapter.mp3", "silero", "baya", "plain"),
    ("silero_kseniya_chapter.mp3", "silero", "kseniya", "plain"),
    ("silero_xenia_chapter.mp3", "silero", "xenia", "plain"),
    ("silero_eugene_chapter.mp3", "silero", "eugene", "plain"),
]

STRESS = [
    ("edge_dmitry_stress_plain.mp3", "edge", "ru-RU-DmitryNeural", "plain"),
    ("edge_svetlana_stress_plain.mp3", "edge", "ru-RU-SvetlanaNeural", "plain"),
    ("qwen_turgenev_stress_plain.mp3", "qwen3tts", "turgenev", "plain (voicy auto RUAccent)"),
    ("qwen_turgenev_stress_u0301.mp3", "qwen3tts", "turgenev", "explicit U+0301"),
    ("silero_aidar_stress_plain.mp3", "silero", "aidar", "plain"),
    ("silero_baya_stress_plain.mp3", "silero", "baya", "plain"),
    ("silero_kseniya_stress_plain.mp3", "silero", "kseniya", "plain"),
    ("silero_xenia_stress_plain.mp3", "silero", "xenia", "plain"),
    ("silero_eugene_stress_plain.mp3", "silero", "eugene", "plain"),
    ("silero_aidar_stress_plus.mp3", "silero", "aidar", "explicit +"),
    ("silero_baya_stress_plus.mp3", "silero", "baya", "explicit +"),
    ("silero_kseniya_stress_plus.mp3", "silero", "kseniya", "explicit +"),
    ("silero_xenia_stress_plus.mp3", "silero", "xenia", "explicit +"),
    ("silero_eugene_stress_plus.mp3", "silero", "eugene", "explicit +"),
]


def build() -> None:
    rng = random.Random(SEED)
    for sub in ("chapter", "stress"):
        d = KIT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    mapping = {"chapter": [], "stress": []}
    for group, specs, prefix in (("chapter", CHAPTER, "chapter"), ("stress", STRESS, "stress")):
        items = [s for s in specs if (RAW / s[0]).exists() and (RAW / s[0]).stat().st_size > 0]
        missing = [s[0] for s in specs if s not in items]
        if missing:
            print(f"WARNING missing in {group}: {missing}")
        rng.shuffle(items)
        for i, (fname, engine, voice, kind) in enumerate(items, 1):
            blind = f"{prefix}_{i:02d}.mp3"
            shutil.copy2(RAW / fname, KIT / group / blind)
            mapping[group].append({
                "blind": f"{group}/{blind}",
                "source": fname,
                "engine": engine,
                "voice": voice,
                "variant": kind,
            })
    (ROOT / "mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_readme()
    write_html(mapping)
    print("kit built:", len(mapping["chapter"]), "chapter,", len(mapping["stress"]), "stress")


def write_readme() -> None:
    (KIT / "README.md").write_text(
        """# Слепая A/B-прослушка: Qwen3-TTS vs Silero v5_6_ru vs edge-tts

Прототип к issue #4 (wayfinder). Слушателям: **не открывайте `mapping.json`** (лежит вне kit) до окончания прослушивания.

## Что внутри

- `chapter/chapter_01.mp3 … chapter_09.mp3` — одна и та же глава (1568 знаков:
  «Легендарное время» из `book_example/smoke_short.txt`), озвученная разными
  кандидатами/голосами. Длительность ~1,5–2 мин.
- `stress/stress_01.mp3 … stress_14.mp3` — пара на ударения (текст ниже),
  разные движки/варианты разметки.

Текст пары на ударения:
> На холме стоял старинный **за́мок**. На двери висел тяжёлый **замо́к**. В **за́мке** было темно и тихо. Ключ от **замо́ка** так и не нашли.

## Как слушать

1. Прослушайте все chapter-сэмплы (можно целиком; если тяжело — первые 40–60 с + последнюю минуту).
2. Для каждого поставьте оценку натуральности 1–5 и коротко отметьте замечания (монотонность, странные паузы, ошибки ударений/произношения, «роботичность», шум/артефакты).
3. Сложите итоговый рейтинг: 1-е, 2-е, 3-е место (или топ-3 из 9).
4. Прослушайте stress-сэмплы и отметьте, как произнесены 4 слова: за́мок (крепость), замо́к (на двери), за́мке, замо́ка — верно/неверно/неразборчиво.

Форма для ответа — `index.html` (откройте в браузере, заполните, нажмите
«Сформировать ответ» и пришлите текст) или просто напишите ответ сообщением.

Нужно 2–3 независимых слушателя; каждый заполняет свою форму.
""", encoding="utf-8")


def write_html(mapping: dict) -> None:
    ch = mapping["chapter"]
    st = mapping["stress"]
    ch_cards = "\n".join(
        f"""<div class="card">
  <h3>Chapter {m['blind'].split('/')[-1]} <audio controls preload="none" src="{m['blind']}"></audio></h3>
  <label>Натуральность (1–5): <select data-k="chapter" data-id="{m['blind']}" data-q="score"><option value="">—</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></label>
  <input placeholder="замечания" data-k="chapter" data-id="{m['blind']}" data-q="note" style="width:100%">
</div>""" for m in ch)

    def stress_card(m, n):
        rows = []
        for word in ("за́мок (крепость)", "замо́к (на двери)", "за́мке", "замо́ка"):
            rows.append(
                f'<label>{word}: <select data-k="stress" data-id="{m["blind"]}" data-w="{word}">'
                '<option value="">—</option><option>верно</option><option>неверно</option><option>неразборчиво</option></select></label>')
        return f"""<div class="card">
  <h3>Stress {m['blind'].split('/')[-1]} <audio controls preload="none" src="{m['blind']}"></audio></h3>
  {' '.join(rows)}
  <input placeholder="замечания" data-k="stress" data-id="{m['blind']}" data-q="note" style="width:100%">
</div>"""

    st_cards = "\n".join(stress_card(m, i) for i, m in enumerate(st, 1))

    html = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Слепое прослушивание (#4)</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}}
.card{{border:1px solid #ccc;border-radius:8px;padding:.7rem 1rem;margin:.6rem 0}}
h3{{margin:.2rem 0;font-size:1rem}} audio{{width:100%}}
label{{font-size:.9rem;margin-right:.8rem}} select{{margin-left:.2rem}}
textarea{{width:100%;height:12rem;font-family:monospace}}
input{{margin-top:.4rem;padding:.2rem}}
</style></head><body>
<h1>Слепое прослушивание: кандидаты против edge (#4)</h1>
<p>Не открывайте mapping.json до конца. Слушатель: <input id="listener" placeholder="имя"></p>
<h2>Глава (ранжирование)</h2>
{ch_cards}
<p>Итоговый рейтинг (лучший → худший, через запятую): <input id="rank" style="width:80%" placeholder="chapter_03, chapter_01, ..."></p>
<p>Итоговый комментарий: <input id="comment" style="width:80%"></p>
<h2>Пара на ударения</h2>
{st_cards}
<p><button onclick="collect()">Сформировать ответ</button></p>
<textarea id="out" placeholder="здесь появится текст ответа — скопируйте и пришлите"></textarea>
<script>
function collect() {{
  const data = {{listener: document.getElementById('listener').value,
                 ranking: document.getElementById('rank').value,
                 comment: document.getElementById('comment').value,
                 chapter: {{}}, stress: {{}}, stress_notes: {{}}}};
  document.querySelectorAll('select[data-k="chapter"]').forEach(s => {{
    if (s.value) {{ data.chapter[s.dataset.id] = data.chapter[s.dataset.id] || {{}}; data.chapter[s.dataset.id][s.dataset.q] = s.value; }}
  }});
  document.querySelectorAll('input[data-k="chapter"]').forEach(s => {{
    if (s.value) {{ data.chapter[s.dataset.id] = data.chapter[s.dataset.id] || {{}}; data.chapter[s.dataset.id][s.dataset.q] = s.value; }}
  }});
  document.querySelectorAll('select[data-k="stress"]').forEach(s => {{
    data.stress[s.dataset.id] = data.stress[s.dataset.id] || {{}};
    data.stress[s.dataset.id][s.dataset.w] = s.value;
  }});
  document.querySelectorAll('input[data-k="stress"]').forEach(s => {{
    data.stress_notes[s.dataset.id] = s.value;
  }});
  document.getElementById('out').value = JSON.stringify(data, null, 2);
}}
</script></body></html>"""
    (KIT / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
