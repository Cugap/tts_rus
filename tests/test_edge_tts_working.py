"""
Focused test for working Edge TTS voices — verify reliability with longer text.

Usage:
    python tests/test_edge_tts_working.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "output" / "_edge_debug"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Only voices confirmed working
WORKING_VOICES = [
    "ru-RU-DmitryNeural",
    "ru-RU-SvetlanaNeural",
]

TEST_TEXTS = [
    # Short
    "Привет.",
    "Тест.",
    # Real book text with special chars
    'Он сказал: "Здравствуй, мир!" — и вышел из комнаты.',
    "Кофе & чай — это традиционные напитки в России.",
    "Если x < 5 и y > 3, то неравенство выполняется.",
    "Я не знаю... Может быть, позже? А может — никогда.",
    # Longer text (~300 chars — current default chunk)
    (
        "Солнце медленно опускалось за горизонт, окрашивая небо в багровые тона. "
        "Лёгкий ветерок шевелил листву деревьев, создавая едва уловимый шёпот. "
        "Где-то вдалеке слышался шум прибоя — море было спокойным сегодня. "
        "Она стояла на берегу и смотрела вдаль, думая о чём-то своём, "
        "о чём-то важном и сокровенном, что не выразить словами."
    ),
    # Very long text (~2000 chars — new edge max chunk)
    (
        "Солнце медленно опускалось за горизонт, окрашивая небо в багровые тона. "
        "Лёгкий ветерок шевелил листву деревьев, создавая едва уловимый шёпот. "
        "Где-то вдалеке слышался шум прибоя — море было спокойным сегодня. "
        "Она стояла на берегу и смотрела вдаль, думая о чём-то своём, "
        "о чём-то важном и сокровенном, что не выразить словами. "
        "В такие моменты время словно замирало, и весь мир сжимался "
        "до размеров этой маленькой бухты с её скалами и криками чаек. "
        "Она вспомнила своё детство, проведённое в этих местах — "
        "тогда всё казалось простым и понятным. Каждый камень на берегу "
        "хранил свою историю, каждое дерево помнило её прикосновения. "
        "Теперь же, спустя двадцать лет, всё изменилось, но море "
        "осталось прежним — таким же бескрайним и загадочным. "
        "Она глубоко вздохнула и улыбнулась — жизнь продолжается."
    ),
]


async def _synthesize(text: str, voice: str, out_path: Path) -> tuple[bool, str]:
    """Returns (success, error_msg)."""
    import edge_tts
    from edge_tts.exceptions import NoAudioReceived

    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(out_path))
        return True, ""
    except NoAudioReceived:
        return False, "NoAudioReceived"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_short_synthesis():
    """Test 1: simple short text — basic connectivity check."""
    print("=" * 60)
    print("TEST 1: Short synthesis (basic connectivity)")
    print("=" * 60)

    for voice in WORKING_VOICES:
        out = OUT_DIR / f"working_short_{voice}.mp3"
        print(f"  {voice} ... ", end="", flush=True)
        ok, err = asyncio.run(_synthesize("Тест.", voice, out))
        if ok and out.exists():
            print(f"OK ({out.stat().st_size} bytes)")
        else:
            print(f"FAIL: {err}")
            return False
    return True


def test_text_variants():
    """Test 2: various text types with special characters."""
    print("\n" + "=" * 60)
    print("TEST 2: Text variants (special chars)")
    print("=" * 60)

    voice = WORKING_VOICES[0]  # Dmitry

    for i, text in enumerate(TEST_TEXTS):
        label = f"variant_{i}"
        out = OUT_DIR / f"working_{label}.mp3"
        preview = text[:50].replace("\n", " ")
        print(f"  [{label}] len={len(text)}: {preview}...", end=" ", flush=True)
        ok, err = asyncio.run(_synthesize(text, voice, out))
        if ok and out.exists():
            print(f"OK ({out.stat().st_size} bytes)")
        else:
            print(f"FAIL: {err}")
            return False
    return True


def test_with_delay():
    """Test 3: rapid-fire requests with delay — simulate real job runner."""
    print("\n" + "=" * 60)
    print("TEST 3: Rapid-fire with 300ms delay (10 requests)")
    print("=" * 60)

    voice = WORKING_VOICES[0]
    text = "Это тестовое предложение номер {i}. Всё работает хорошо."

    DELAY_MS = 300
    N = 10
    failures = 0

    for i in range(N):
        out = OUT_DIR / f"working_rapid_{i:02d}.mp3"
        t = text.format(i=i + 1)
        print(f"  [{i+1}/{N}] ... ", end="", flush=True)
        ok, err = asyncio.run(_synthesize(t, voice, out))
        if ok and out.exists():
            print(f"OK ({out.stat().st_size} bytes)")
        else:
            print(f"FAIL: {err}")
            failures += 1

        if i < N - 1:
            time.sleep(DELAY_MS / 1000.0)

    print(f"  Result: {N - failures}/{N} passed, {failures} failed")
    return failures == 0


def test_both_voices():
    """Test 4: both working voices with the same text."""
    print("\n" + "=" * 60)
    print("TEST 4: Both voices comparison")
    print("=" * 60)

    text = (
        "Солнце медленно опускалось за горизонт, окрашивая небо в багровые тона. "
        "Лёгкий ветерок шевелил листву деревьев. Где-то вдалеке слышался шум прибоя."
    )

    for voice in WORKING_VOICES:
        out = OUT_DIR / f"working_compare_{voice}.mp3"
        print(f"  {voice} ... ", end="", flush=True)
        ok, err = asyncio.run(_synthesize(text, voice, out))
        if ok and out.exists():
            print(f"OK ({out.stat().st_size} bytes)")
        else:
            print(f"FAIL: {err}")
            return False
    return True


def test_2k_chunk():
    """Test 5: 2000-char text — verify edge_max_chars_per_chunk works."""
    print("\n" + "=" * 60)
    print("TEST 5: Large chunk (~2000 chars)")
    print("=" * 60)

    voice = WORKING_VOICES[0]
    # Build ~2000 char text
    base = (
        "Солнце медленно опускалось за горизонт, окрашивая небо в багровые тона. "
        "Лёгкий ветерок шевелил листву деревьев, создавая едва уловимый шёпот. "
        "Где-то вдалеке слышался шум прибоя — море было спокойным сегодня. "
    )
    text = (base * 10)[:2000]

    out = OUT_DIR / "working_2k_chunk.mp3"
    print(f"  len={len(text)} chars with {voice} ... ", end="", flush=True)
    ok, err = asyncio.run(_synthesize(text, voice, out))
    if ok and out.exists():
        print(f"OK ({out.stat().st_size} bytes)")
        return True
    else:
        print(f"FAIL: {err}")
        return False


def main():
    print("Edge TTS — Working Voices Verification")
    print(f"Python: {sys.version}")
    print(f"Output: {OUT_DIR}")
    print()

    tests = [
        test_short_synthesis,
        test_text_variants,
        test_with_delay,
        test_both_voices,
        test_2k_chunk,
    ]

    passed = 0
    failed = 0
    for fn in tests:
        try:
            if fn():
                passed += 1
                print(f"  >>> {fn.__name__}: PASS")
            else:
                failed += 1
                print(f"  >>> {fn.__name__}: FAIL")
        except Exception:
            print(f"  >>> {fn.__name__}: ERROR")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)}")
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
