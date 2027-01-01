#!/usr/bin/env python3
"""Benchmark voicy (Qwen3-TTS GGUF) on CPU: RTF, audio duration, peak RAM.

Usage:
  bench.py --voicy ./voicy-linux-x64 --text bench_text.txt --outdir out \
           [--voice turgenev] [--chunk-size 2500] [--server-pid PID]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path


def split_chunks(text: str, limit: int) -> list[str]:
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
            while len(part) > limit:  # hard split a giant sentence
                chunks.append(part[:limit])
                part = part[limit:]
            cur = part
    if cur:
        chunks.append(cur)
    return chunks


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def proc_rss_bytes(pid: str) -> int:
    try:
        with open(f"/proc/{pid}/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


def proc_children(pid: str) -> list[str]:
    kids: list[str] = []
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return kids
    for tid in tids:
        try:
            data = Path(f"{task_dir}/{tid}/children").read_text().split()
        except OSError:
            continue
        kids.extend(data)
    return kids


def is_voicy_proc(pid: str) -> bool:
    try:
        cmd0 = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[0]
    except OSError:
        return False
    return b"voicy" in os.path.basename(cmd0.decode(errors="ignore")).encode()


def tree_rss(root_pids: list[str]) -> int:
    seen: set[str] = set()
    stack = list(root_pids)
    total = 0
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += proc_rss_bytes(pid)
        stack.extend(proc_children(pid))
    return total


class MemSampler(threading.Thread):
    def __init__(self, explicit_pids: list[str], exclude_pids: set[str]):
        super().__init__(daemon=True)
        self.explicit_pids = explicit_pids
        self.exclude_pids = exclude_pids
        self.peak = 0
        self.stop_evt = threading.Event()

    def sample(self):
        pids = [p for p in self.explicit_pids if Path(f"/proc/{p}").exists()]
        if not pids:
            for d in os.listdir("/proc"):
                if d.isdigit() and d not in self.exclude_pids and is_voicy_proc(d):
                    pids.append(d)
        rss = tree_rss(pids)
        if rss > self.peak:
            self.peak = rss

    def run(self):
        while not self.stop_evt.is_set():
            self.sample()
            time.sleep(0.25)
        self.sample()


def vmhwm_bytes(pid: str) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voicy", default="./voicy-linux-x64")
    ap.add_argument("--text", default="bench_text.txt")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--voice", default="turgenev")
    ap.add_argument("--chunk-size", type=int, default=2500)
    ap.add_argument("--server-pid", default="")
    args = ap.parse_args()

    voicy = str(Path(args.voicy).resolve())
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    text = Path(args.text).read_text(encoding="utf-8")
    chunks = split_chunks(text, args.chunk_size)
    explicit = [p for p in args.server_pid.split(",") if p]

    results = []
    total_audio = 0.0
    total_gen = 0.0
    sampler = MemSampler(explicit, exclude_pids=set())
    sampler.start()
    try:
        for i, chunk in enumerate(chunks, 1):
            cfile = outdir / f"chunk_{i:02d}.txt"
            wfile = outdir / f"chunk_{i:02d}.wav"
            cfile.write_text(chunk, encoding="utf-8")
            t0 = time.monotonic()
            proc = subprocess.run(
                [voicy, "say", f"@{cfile}", str(wfile), "--voice", args.voice],
                capture_output=True, text=True,
            )
            elapsed = time.monotonic() - t0
            if proc.returncode != 0:
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"chunk {i}: voicy failed (rc={proc.returncode})")
            audio = wav_seconds(wfile)
            gen = elapsed
            total_audio += audio
            total_gen += gen
            results.append({
                "chunk": i, "chars": len(chunk),
                "gen_seconds": round(gen, 2),
                "audio_seconds": round(audio, 2),
                "rtf": round(gen / audio, 3),
            })
            print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, "
                  f"audio {audio:.1f}s, gen {gen:.1f}s, RTF {gen/audio:.2f}",
                  flush=True)
    finally:
        sampler.stop_evt.set()
        sampler.join()

    rtf = total_gen / total_audio if total_audio else float("inf")
    summary = {
        "voice": args.voice,
        "chunks": len(chunks),
        "total_chars": len(text),
        "total_audio_seconds": round(total_audio, 1),
        "total_audio_minutes": round(total_audio / 60, 2),
        "total_gen_seconds": round(total_gen, 1),
        "rtf": round(rtf, 3),
        "peak_rss_mib_sampled": round(sampler.peak / 2**20, 1),
        "per_chunk": results,
        "book_projections_hours": {
            f"{h}h_audio": round(rtf * h, 1) for h in (8, 10, 12)
        },
    }
    if explicit:
        summary["vmhwm_mib"] = round(
            sum(vmhwm_bytes(p) for p in explicit) / 2**20, 1)
    (outdir / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
