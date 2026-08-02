"""
Debug script for Edge TTS — systematically test what works and what doesn't.

Usage:
    python tests/test_edge_tts_debug.py
"""
from __future__ import annotations

import asyncio
import sys
import traceback
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "output" / "_edge_debug"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOICES = [
    "ru-RU-DariyaNeural",
    "ru-RU-SvetlanaNeural",
    "ru-RU-DmitryNeural",
    # Fallback: try short names
    "ru-RU-Dariya",
    "ru-RU-Svetlana",
]

TEST_TEXTS = [
    # Plain text, no special chars
    ("plain short", "Привет."),
    ("plain long", "Это тестовое предложение для проверки синтеза речи. Всё работает хорошо."),
    # Text with special chars (from real books)
    ("with quotes", 'Он сказал: "Привет, мир!" — и ушёл.'),
    ("with ampersand", "Кофе & чай — это напитки."),
    ("with angle brackets", "Если x < 5 и y > 3, то всё верно."),
    ("with ellipsis", "Я не знаю… Может быть, позже."),
]


async def _synthesize(text: str, voice: str, out_path: Path, use_ssml: bool = False) -> bool:
    """Returns True on success, False on failure."""
    import edge_tts

    if use_ssml:
        import html
        ssml = (
            f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis"'
            f' xml:lang="ru-RU">'
            f'<prosody rate="1.0">{html.escape(text)}</prosody>'
            f'</speak>'
        )
        communicate = edge_tts.Communicate(ssml, voice)
    else:
        communicate = edge_tts.Communicate(text, voice)

    await communicate.save(str(out_path))
    return True


def test_basic():
    """Test 1: basic connectivity — can we import and list voices?"""
    print("=" * 60)
    print("TEST 1: Basic import + voice listing")
    print("=" * 60)
    try:
        import edge_tts
        print(f"  edge-tts version: {edge_tts.__version__}")
    except ImportError as e:
        print(f"  FAIL: cannot import edge-tts: {e}")
        return False
    except AttributeError:
        print("  edge-tts version: (unknown, no __version__)")

    # Try to list voices
    try:
        async def _list():
            voices = await edge_tts.VoicesManager.create()
            ru = [v for v in voices.voices if v["Locale"].startswith("ru")]
            if ru:
                print(f"  Russian voices found: {len(ru)}")
                for v in ru:
                    print(f"    {v['ShortName']} — {v.get('DisplayName', '?')}")
            else:
                print("  WARNING: No Russian voices found!")
                print(f"  Sample voices: {[v['ShortName'] for v in voices.voices[:5]]}")
            return ru
        ru_voices = asyncio.run(_list())
        return len(ru_voices) > 0
    except Exception as e:
        print(f"  FAIL listing voices: {e}")
        traceback.print_exc()
        return False


def test_plain_text():
    """Test 2: plain text with each voice."""
    print("\n" + "=" * 60)
    print("TEST 2: Plain text synthesis per voice")
    print("=" * 60)
    results = {}
    text = TEST_TEXTS[1][1]  # "Это тестовое предложение..."

    for voice in VOICES:
        out = OUT_DIR / f"test2_{voice}.mp3"
        print(f"  Voice: {voice} ... ", end="", flush=True)
        try:
            ok = asyncio.run(_synthesize(text, voice, out, use_ssml=False))
            size = out.stat().st_size if out.exists() else 0
            if ok and size > 0:
                print(f"OK ({size} bytes)")
                results[voice] = True
            else:
                print(f"FAIL (file size={size})")
                results[voice] = False
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            # Show first line of traceback
            tb = traceback.format_exc()
            for line in tb.splitlines()[-3:]:
                print(f"    {line}")
            results[voice] = False

    return any(results.values())


def test_text_variants():
    """Test 3: different text types with first working voice."""
    print("\n" + "=" * 60)
    print("TEST 3: Text variants (special chars, lengths)")
    print("=" * 60)

    # Find first voice that worked in test 2
    voice = VOICES[0]  # default to Dariya
    results = {}

    for label, text in TEST_TEXTS:
        out = OUT_DIR / f"test3_{label.replace(' ', '_')}.mp3"
        print(f"  [{label}] len={len(text)} ... ", end="", flush=True)
        try:
            ok = asyncio.run(_synthesize(text, voice, out, use_ssml=False))
            size = out.stat().st_size if out.exists() else 0
            if ok and size > 0:
                print(f"OK ({size} bytes)")
                results[label] = True
            else:
                print(f"FAIL (size={size})")
                results[label] = False
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            results[label] = False

    return any(results.values())


def test_ssml():
    """Test 4: SSML synthesis."""
    print("\n" + "=" * 60)
    print("TEST 4: SSML synthesis")
    print("=" * 60)

    voice = VOICES[0]
    out = OUT_DIR / "test4_ssml.mp3"

    print(f"  SSML with {voice} ... ", end="", flush=True)
    try:
        ok = asyncio.run(_synthesize(
            "Привет, мир! Это тест SSML.", voice, out, use_ssml=True
        ))
        size = out.stat().st_size if out.exists() else 0
        if ok and size > 0:
            print(f"OK ({size} bytes)")
            return True
        else:
            print(f"FAIL (size={size})")
            return False
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        tb = traceback.format_exc()
        for line in tb.splitlines()[-5:]:
            print(f"    {line}")
        return False


def test_connection():
    """Test 5: raw connectivity check."""
    print("\n" + "=" * 60)
    print("TEST 5: Network connectivity")
    print("=" * 60)

    import subprocess
    import urllib.request

    # Check DNS
    targets = [
        ("speech.platform.bing.com", 443),
        ("api.github.com", 443),
    ]
    for host, port in targets:
        print(f"  Connecting to {host}:{port} ... ", end="", flush=True)
        try:
            urllib.request.urlopen(f"https://{host}", timeout=10)
            print("OK")
        except Exception as e:
            print(f"FAIL: {type(e).__name__}: {e}")

    # Check proxy settings
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY"):
        val = __import__("os").environ.get(var)
        if val:
            print(f"  {var}={val}")

    return True


def test_edge_tts_direct():
    """Test 6: use edge-tts CLI to rule out library issues."""
    print("\n" + "=" * 60)
    print("TEST 6: edge-tts CLI")
    print("=" * 60)

    import subprocess

    out = OUT_DIR / "test6_cli.mp3"
    cmd = [
        sys.executable, "-m", "edge_tts",
        "--voice", "ru-RU-DariyaNeural",
        "--text", "Привет. Это тест через командную строку.",
        "--write-media", str(out),
    ]
    print(f"  Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and out.exists():
            print(f"  OK ({out.stat().st_size} bytes)")
            return True
        else:
            print(f"  FAIL (rc={result.returncode})")
            if result.stdout:
                print(f"  stdout: {result.stdout[:500]}")
            if result.stderr:
                print(f"  stderr: {result.stderr[:500]}")
            return False
    except FileNotFoundError:
        print("  SKIP: edge-tts CLI not found (pip install edge-tts)")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def test_voice_format_variants():
    """Test 7: try different voice name formats."""
    print("\n" + "=" * 60)
    print("TEST 7: Voice name format variants")
    print("=" * 60)

    text = "Тест."
    variants = [
        ("ShortName", "ru-RU-DariyaNeural"),
        ("Male voice", "ru-RU-DmitryNeural"),
        ("Female voice 2", "ru-RU-SvetlanaNeural"),
        ("English voice (control)", "en-US-JennyNeural"),
    ]

    results = {}
    for label, voice in variants:
        out = OUT_DIR / f"test7_{label.replace(' ', '_')}.mp3"
        print(f"  [{label}] {voice} ... ", end="", flush=True)
        try:
            ok = asyncio.run(_synthesize(text, voice, out, use_ssml=False))
            size = out.stat().st_size if out.exists() else 0
            if ok and size > 0:
                print(f"OK ({size} bytes)")
                results[label] = True
            else:
                print(f"FAIL")
                results[label] = False
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            results[label] = False

    return any(results.values())


def test_streaming():
    """Test 8: try streaming API instead of save()."""
    print("\n" + "=" * 60)
    print("TEST 8: Streaming API")
    print("=" * 60)

    import edge_tts

    text = "Привет. Тест потокового API."
    voice = "ru-RU-DariyaNeural"
    out = OUT_DIR / "test8_stream.mp3"

    async def _stream():
        communicate = edge_tts.Communicate(text, voice)
        with open(str(out), "wb") as f:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    pass  # expected

    print(f"  Streaming with {voice} ... ", end="", flush=True)
    try:
        asyncio.run(_stream())
        size = out.stat().st_size if out.exists() else 0
        if size > 0:
            print(f"OK ({size} bytes)")
            return True
        else:
            print("FAIL (empty file)")
            return False
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def main():
    print("Edge TTS Debug Suite")
    print(f"Output dir: {OUT_DIR}")
    print(f"Python: {sys.version}")
    print()

    all_passed = True

    tests = [
        ("Basic import + voices", test_basic),
        ("Plain text per voice", test_plain_text),
        ("Text variants", test_text_variants),
        ("SSML", test_ssml),
        ("Network check", test_connection),
        ("CLI test", test_edge_tts_direct),
        ("Voice name variants", test_voice_format_variants),
        ("Streaming API", test_streaming),
    ]

    results = {}
    for name, fn in tests:
        try:
            ok = fn()
            results[name] = "PASS" if ok else "FAIL"
            if not ok:
                all_passed = False
        except Exception:
            print(f"  UNEXPECTED ERROR in {name}")
            traceback.print_exc()
            results[name] = "ERROR"
            all_passed = False

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, result in results.items():
        marker = "✅" if result == "PASS" else "❌" if result == "FAIL" else "⚠️"
        print(f"  {marker} {name}: {result}")

    print(f"\nOutput files: {OUT_DIR}")
    if all_passed:
        print("All tests passed!")
        return 0
    else:
        print("Some tests FAILED — check output above for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
