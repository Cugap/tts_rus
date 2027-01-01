"""Tests for the shared audio helpers in app/engines/audio.py."""
from __future__ import annotations

import math
import shutil
import struct
import wave
from pathlib import Path

import pytest

from app.engines.audio import encode_mp3, postprocess_wav, wav_to_mp3


def _write_wav(path: Path, samples: list[int], sample_rate: int = 22050) -> None:
    data = b"".join(struct.pack("<h", value) for value in samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)


def _sine(samples: int, amplitude: int, sample_rate: int = 22050, freq: float = 440.0) -> list[int]:
    return [
        int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
        for i in range(samples)
    ]


def _is_mp3_bytes(data: bytes) -> bool:
    # MPEG audio frame sync: 11 set bits at the start of the stream.
    return len(data) > 4 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0 and not data.startswith(b"RIFF")


def _wav_peak(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    assert wav.getsampwidth() == 2
    values = struct.unpack(f"<{len(raw) // 2}h", raw)
    return frames, max(abs(v) for v in values)


def test_postprocess_wav_trims_silence_and_normalizes_peak(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    silence = [0] * int(22050 * 0.2)
    speech = _sine(int(22050 * 0.2), amplitude=1000)
    _write_wav(wav_path, silence + speech + silence)

    original_frames, original_peak = _wav_peak(wav_path)
    assert original_peak == pytest.approx(1000, abs=5)

    postprocess_wav(wav_path)

    frames, peak = _wav_peak(wav_path)
    assert frames < original_frames
    assert frames > int(22050 * 0.15)
    # Peak normalized towards -1 dBFS (~0.89 * 32767).
    assert peak == pytest.approx(32767 * 0.89, rel=0.02)


def test_encode_mp3_writes_real_mp3_and_removes_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    mp3_path = tmp_path / "speech.mp3"
    _write_wav(wav_path, _sine(int(22050 * 0.25), amplitude=8000))

    encode_mp3(wav_path, mp3_path)

    assert mp3_path.exists()
    data = mp3_path.read_bytes()
    assert _is_mp3_bytes(data)
    assert not wav_path.exists()


def test_wav_to_mp3_renders_real_mp3_and_cleans_temp_wav(tmp_path: Path) -> None:
    out_path = tmp_path / "chapter.tmp.mp3"

    def render(tmp_wav: Path) -> None:
        _write_wav(tmp_wav, _sine(int(22050 * 0.25), amplitude=8000))

    wav_to_mp3(out_path, render)

    assert out_path.exists()
    assert _is_mp3_bytes(out_path.read_bytes())
    assert not list(tmp_path.glob("*.wav"))


def test_concat_mp3_files_builds_book_from_real_mp3(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    from app import job_runner

    output_dir = tmp_path / "book"
    output_dir.mkdir()
    wav = tmp_path / "part.wav"
    _write_wav(wav, _sine(int(22050 * 0.25), amplitude=8000))
    for name in ("chapter_001_part_001.mp3", "chapter_002_part_001.mp3"):
        encode_mp3(wav, output_dir / name)
        _write_wav(wav, _sine(int(22050 * 0.25), amplitude=8000))

    manifest = {
        "files": [
            {"file": "chapter_001_part_001.mp3"},
            {"file": "chapter_002_part_001.mp3"},
        ]
    }
    concat_name = job_runner.JobRunner._concat_mp3_files(output_dir, "book", manifest)

    assert concat_name == "book_full.mp3"
    assert (output_dir / concat_name).stat().st_size > 0
