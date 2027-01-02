"""Prototype: synthesize A/B samples with Silero v5_6_ru (official model .pt)."""
import sys
import time
from pathlib import Path

import lameenc
import numpy as np
import torch

ROOT = Path("/home/ruslan/misc/tmp/ab-kit")
MODEL = ROOT / "v5_6_ru.pt"
TEXTS = ROOT / "texts"
RAW = ROOT / "raw"
SR = 48000
VOICES = ["aidar", "baya", "kseniya", "xenia", "eugene"]
MAX_CHARS = 700  # Silero v5_6_ru: ~1000 practical limit, but aidar fails at ~980 chars -> 700 safe


def split_chunks(text: str, limit: int = MAX_CHARS) -> list[str]:
    import re
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if not part:
            continue
        if len(cur) + len(part) + 1 <= limit:
            cur = (cur + " " + part).strip()
        else:
            if cur:
                chunks.append(cur)
            while len(part) > limit:
                cut = part.rfind(" ", 0, limit)
                cut = cut if cut > limit // 2 else limit
                chunks.append(part[:cut])
                part = part[cut:].lstrip()
            cur = part
    if cur:
        chunks.append(cur)
    return chunks


def encode_mp3(pcm: np.ndarray, sr: int, out: Path) -> None:
    enc = lameenc.Encoder()
    enc.set_in_sample_rate(sr)
    enc.set_channels(1)
    enc.set_quality(2)
    enc.set_vbr(2)
    enc.set_vbr_quality(2)
    data = enc.encode(pcm.tobytes()) + enc.flush()
    out.write_bytes(data)


def main() -> None:
    model = torch.package.PackageImporter(str(MODEL)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    names = getattr(model, "speakers", None) or getattr(model, "speaker", None)
    print("model speakers attr:", names, flush=True)
    torch.set_num_threads(8)

    jobs = []
    chapter = (TEXTS / "chapter.txt").read_text(encoding="utf-8")
    stress_plain = (TEXTS / "stress_plain.txt").read_text(encoding="utf-8")
    stress_plus = (TEXTS / "stress_plus.txt").read_text(encoding="utf-8")
    for v in VOICES:
        jobs.append((chapter, v, f"silero_{v}_chapter.mp3"))
    for v in VOICES:
        jobs.append((stress_plain, v, f"silero_{v}_stress_plain.mp3"))
        jobs.append((stress_plus, v, f"silero_{v}_stress_plus.mp3"))

    for text, speaker, out_name in jobs:
        chunks = split_chunks(text)
        t0 = time.perf_counter()
        parts = []
        for chunk in chunks:
            audio = model.apply_tts(text=chunk, speaker=speaker, sample_rate=SR)
            if isinstance(audio, torch.Tensor):
                parts.append(audio.detach().cpu().numpy().astype(np.float32))
            else:
                parts.append(np.asarray(audio, dtype=np.float32))
        dt = time.perf_counter() - t0
        a = np.concatenate(parts) if len(parts) > 1 else parts[0]
        pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
        encode_mp3(pcm, SR, RAW / out_name)
        dur = len(a) / SR
        print(f"{out_name}: chunks={len(chunks)} audio {dur:.1f}s gen {dt:.1f}s 1/RTF {dur/max(dt,1e-6):.1f}x", flush=True)


if __name__ == "__main__":
    main()
