import asyncio, sys
from pathlib import Path
import edge_tts

async def synth(text_path, out_path, voice):
    text = Path(text_path).read_text(encoding="utf-8")
    await edge_tts.Communicate(text, voice).save(out_path)
    print(f"ok {out_path} voice={voice} chars={len(text)}")

async def main():
    jobs = [
        ("texts/chapter.txt", "raw/edge_dmitry_chapter.mp3", "ru-RU-DmitryNeural"),
        ("texts/stress_plain.txt", "raw/edge_dmitry_stress_plain.mp3", "ru-RU-DmitryNeural"),
    ]
    for t, o, v in jobs:
        for attempt in range(3):
            try:
                await synth(t, o, v)
                break
            except Exception as e:
                print(f"attempt {attempt+1} failed {o}: {e}", file=sys.stderr)
                await asyncio.sleep(3)
        else:
            raise SystemExit(f"failed {o}")

asyncio.run(main())
