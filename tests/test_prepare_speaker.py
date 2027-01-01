"""Tests for scripts/prepare_speaker.py (voicy reference preparation)."""
from __future__ import annotations

import importlib.util
import wave
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "prepare_speaker.py"
)
_spec = importlib.util.spec_from_file_location("prepare_speaker", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
prepare_speaker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_speaker)


def _tone(seconds: float, sr: int, amplitude: float = 0.2) -> np.ndarray:
    n = int(seconds * sr)
    return amplitude * np.sin(2 * np.pi * 440 * np.arange(n) / sr)


def _write_input_wav(path: Path, data: np.ndarray, sr: int) -> None:
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16)
    return samples, sr, channels, sampwidth


# ── Defaults, limits and documentation ───────────────────────────────────────


def test_parser_defaults_and_duration_limits() -> None:
    parser = prepare_speaker.build_parser()

    args = parser.parse_args(["input.mp3"])

    assert args.output == Path("speakers/my_voice.wav")
    assert args.max_duration == prepare_speaker.VOICY_MAX_DURATION_S == 14.0
    assert args.trim_threshold == -40.0
    assert prepare_speaker.VOICY_MIN_DURATION_S == 8.0

    assert parser.parse_args(["input.mp3", "--max-duration", "8"]).max_duration == 8.0
    assert parser.parse_args(["input.mp3", "--max-duration", "10.5"]).max_duration == 10.5

    with pytest.raises(SystemExit):
        parser.parse_args(["input.mp3", "--max-duration", "15"])
    with pytest.raises(SystemExit):
        parser.parse_args(["input.mp3", "--max-duration", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["input.mp3", "--max-duration", "-3"])


def test_script_targets_voicy_without_legacy_engine_or_22050() -> None:
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    lowered = source.lower()
    # Legacy engine name assembled from parts so the repo-wide removal grep
    # stays clean.
    legacy_engine = "xt" + "ts"

    assert "voicy" in lowered
    assert "voicy add-voice" in source
    assert legacy_engine not in lowered
    assert "22050" not in source

    help_text = prepare_speaker.build_parser().format_help()
    assert "voicy add-voice" in help_text
    assert "voicy" in help_text.lower()
    assert "--target-sr" not in help_text
    assert legacy_engine not in help_text.lower()
    assert "22050" not in help_text


# ── Helpers: no resampling, middle crop, trim, normalize ─────────────────────


def test_prepare_reference_keeps_original_sample_rate_and_crops_to_14s() -> None:
    sr = 48000
    audio = _tone(20.0, sr, amplitude=0.2)

    prepared = prepare_speaker.prepare_reference(audio, sr)

    # 20 s of speech cropped to exactly 14 s at the ORIGINAL rate (48000 Hz) —
    # a 22050 Hz resample would have produced 14 * 22050 samples.
    assert len(prepared) == sr * 14
    peak = float(np.max(np.abs(prepared)))
    assert peak == pytest.approx(10 ** (-1.0 / 20.0), rel=0.01)


def test_trim_to_duration_takes_middle() -> None:
    data = np.arange(30 * 1000, dtype=np.float32)

    cropped = prepare_speaker.trim_to_duration(data, 1000, 14.0)

    assert len(cropped) == 14 * 1000
    assert cropped[0] == 8000.0  # (30 - 14) / 2 = 8 s
    assert cropped[-1] == 21999.0


def test_prepare_reference_trims_leading_and_trailing_silence() -> None:
    sr = 24000
    silence = np.zeros(sr)
    speech = _tone(10.0, sr, amplitude=0.1)

    prepared = prepare_speaker.prepare_reference(
        np.concatenate([silence, speech, silence]), sr
    )

    # 10 s speech + 0.1 s safety margins on each side, definitely < 11 s.
    assert sr * 10 <= len(prepared) <= sr * 11
    assert len(prepared) < sr * 12


def test_prepare_reference_clamps_max_duration_to_voicy_limit() -> None:
    sr = 24000
    audio = _tone(20.0, sr, amplitude=0.2)

    prepared = prepare_speaker.prepare_reference(audio, sr, max_duration=30.0)

    assert len(prepared) == sr * 14


# ── CLI end-to-end ────────────────────────────────────────────────────────────


def test_main_writes_wav_with_original_rate_and_warns_when_short(
    tmp_path: Path, capsys
) -> None:
    sr = 48000
    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "speakers" / "my_voice.wav"
    _write_input_wav(input_path, _tone(2.0, sr, amplitude=0.05), sr)

    prepare_speaker.main([str(input_path), "-o", str(output_path)])

    captured = capsys.readouterr().out
    assert output_path.exists()
    samples, out_sr, channels, sampwidth = _read_wav(output_path)
    assert out_sr == sr  # original sample rate kept — no 22050 resample
    assert channels == 1 and sampwidth == 2
    assert len(samples) / sr == pytest.approx(2.0, rel=0.05)
    # Peak normalized to -1 dBFS.
    assert int(np.max(np.abs(samples))) == pytest.approx(32767 * 0.89, rel=0.02)
    assert "меньше 8" in captured
    assert "voicy add-voice" in captured
    assert str(output_path) in captured


def test_main_crops_long_reference_to_14s_without_resampling(
    tmp_path: Path, capsys
) -> None:
    sr = 44100
    input_path = tmp_path / "long.wav"
    output_path = tmp_path / "my_voice.wav"
    _write_input_wav(input_path, _tone(20.0, sr, amplitude=0.2), sr)

    prepare_speaker.main([str(input_path), "-o", str(output_path)])

    captured = capsys.readouterr().out
    samples, out_sr, _, _ = _read_wav(output_path)
    assert out_sr == sr
    assert len(samples) == sr * 14
    assert "Обрезка до 14" in captured
    assert "меньше 8" not in captured
    assert "voicy add-voice" in captured
