"""
Подготовка референсного аудио для клонирования голоса в voicy (Qwen3-TTS).

voicy принимает референс 8–14 секунд. Частота дискретизации сохраняется
исходной (ресемплинг не выполняется). Скрипт:
1. Обрезает тишину в начале и конце
2. Нормализует пиковую громкость (до -1 dB)
3. Обрезает до 14 секунд (берёт середину), если запись длиннее
4. Сохраняет WAV (16-bit PCM, моно, исходная частота)
5. Предупреждает, если запись короче 8 секунд

Использование:
    python scripts/prepare_speaker.py input.mp3 -o speakers/my_voice.wav
    voicy add-voice speakers/my_voice.wav my_voice
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

VOICY_MIN_DURATION_S = 8.0
VOICY_MAX_DURATION_S = 14.0
DEFAULT_OUTPUT = Path("speakers/my_voice.wav")
DEFAULT_TRIM_THRESHOLD_DB = -40.0


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read any audio file via soundfile (WAV, MP3, FLAC, OGG etc.)."""
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    # soundfile returns (samples, channels)
    if data.shape[1] > 1:
        # Convert to mono by averaging channels
        data = data.mean(axis=1)
    else:
        data = data.flatten()
    return data, sr


def trim_silence(
    data: np.ndarray, sr: int, threshold_db: float = -40.0, min_duration: float = 0.1
) -> np.ndarray:
    """Trim leading and trailing silence."""
    threshold = 10.0 ** (threshold_db / 20.0)
    mask = np.abs(data) > threshold
    if not mask.any():
        return data
    safety = int(sr * min_duration)
    start = max(0, int(np.argmax(mask)) - safety)
    end = min(len(data), len(data) - int(np.argmax(mask[::-1])) + safety)
    return data[start:end]


def normalize_peak(data: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Normalize peak amplitude to target dBFS."""
    peak = np.max(np.abs(data))
    if peak <= 0:
        return data
    target_amp = 10.0 ** (target_db / 20.0)
    gain = target_amp / peak
    return np.clip(data * gain, -1.0, 1.0)


def trim_to_duration(data: np.ndarray, sr: int, max_seconds: float) -> np.ndarray:
    """Trim/crop audio to at most max_seconds."""
    max_samples = int(max_seconds * sr)
    if len(data) <= max_samples:
        return data
    # Take from the middle — usually the most stable part
    start = (len(data) - max_samples) // 2
    return data[start : start + max_samples]


def prepare_reference(
    data: np.ndarray,
    sr: int,
    *,
    trim_threshold_db: float = DEFAULT_TRIM_THRESHOLD_DB,
    max_duration: float = VOICY_MAX_DURATION_S,
) -> np.ndarray:
    """Trim silence, normalize peak and crop to the voicy reference window.

    Sample rate *sr* is preserved (no resampling). The result is at most
    ``VOICY_MAX_DURATION_S`` seconds; longer audio is cropped from the middle.
    """
    limit = min(max_duration, VOICY_MAX_DURATION_S)
    if limit <= 0:
        raise ValueError("max_duration must be positive")
    data = trim_silence(data, sr, threshold_db=trim_threshold_db)
    data = normalize_peak(data)
    return trim_to_duration(data, sr, limit)


def write_wav(data: np.ndarray, sr: int, path: Path) -> None:
    """Write float32 mono audio as 16-bit PCM WAV."""
    pcm16 = (data * 32767.0).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16)


def _parse_max_duration(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"ожидается число секунд: {value!r}"
        ) from exc
    if not 0 < seconds <= VOICY_MAX_DURATION_S:
        raise argparse.ArgumentTypeError(
            f"длительность должна быть в диапазоне "
            f"(0, {VOICY_MAX_DURATION_S:g}] с"
        )
    return seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Подготовка референсного аудио для клонирования голоса "
            "(voicy / Qwen3-TTS)"
        ),
        epilog=(
            "Примеры:\n"
            "  python scripts/prepare_speaker.py input.mp3 -o speakers/my_voice.wav\n"
            "  voicy add-voice speakers/my_voice.wav my_voice"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", type=Path, help="Входной аудиофайл (WAV, MP3, FLAC, OGG...)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Выходной WAV (по умолчанию: speakers/my_voice.wav)",
    )
    parser.add_argument(
        "--max-duration", type=_parse_max_duration, default=VOICY_MAX_DURATION_S,
        help=(
            f"Максимальная длительность референса в секундах, "
            f"до {VOICY_MAX_DURATION_S:g} "
            f"(по умолчанию: {VOICY_MAX_DURATION_S:g})"
        ),
    )
    parser.add_argument(
        "--trim-threshold", type=float, default=DEFAULT_TRIM_THRESHOLD_DB,
        help=(
            f"Порог тишины в dB "
            f"(по умолчанию: {DEFAULT_TRIM_THRESHOLD_DB:g})"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.exists():
        parser.error(f"Файл не найден: {args.input}")

    print(f"Читаем: {args.input}")
    data, orig_sr = read_audio(args.input)
    duration = len(data) / orig_sr
    print(f"Формат: {orig_sr} Гц, {duration:.1f} сек")

    if duration > args.max_duration:
        print(f"Обрезка до {args.max_duration:g} сек (берём середину)...")
    print("Обрезка тишины и нормализация громкости...")
    data = prepare_reference(
        data,
        orig_sr,
        trim_threshold_db=args.trim_threshold,
        max_duration=args.max_duration,
    )
    final_dur = len(data) / orig_sr
    print(f"Подготовлено: {final_dur:.1f} сек ({orig_sr} Гц)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Сохраняем: {args.output}")
    write_wav(data, orig_sr, args.output)
    print(f"Готово: {args.output}")

    if final_dur < VOICY_MIN_DURATION_S:
        print(
            f"Внимание: длительность {final_dur:.1f} сек меньше "
            f"{VOICY_MIN_DURATION_S:g} сек — для voicy рекомендуется "
            f"{VOICY_MIN_DURATION_S:g}–{VOICY_MAX_DURATION_S:g} сек чистой речи."
        )
    print(
        f"Добавьте голос: voicy add-voice {args.output} {args.output.stem}"
    )


if __name__ == "__main__":
    main()
