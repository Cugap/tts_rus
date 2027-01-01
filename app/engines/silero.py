"""Silero v5_6_ru — основной локальный TTS-движок.

Torch импортируется лениво (только в ``available()`` / при создании
экземпляра), чтобы модуль и ``GET /engines`` работали без установленного
torch и без файла модели. При отсутствии torch или модели движок
недоступен для ``auto``, но остаётся в реестре с capabilities и голосами.
"""
from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Any

from app.config import settings
from app.engines.audio import wav_to_mp3
from app.engines.base import EngineCapabilities, EngineRequest, Voice
from app.text_processing import normalize_text, split_text_safely

ID = "silero"
NAME = "Silero v5_6_ru"

CAPABILITIES = EngineCapabilities(
    max_chars=700,
    streaming=False,
    stress_marks="input",
    cloning=False,
    needs_gpu=False,
    supports_gpu=True,
    license="CC BY-NC-SA 4.0",
    owns_retry=False,
)

SAMPLE_RATE = 48000
DEFAULT_VOICE = "aidar"

_SILERO_VOICES: tuple[Voice, ...] = (
    Voice(id="aidar", name="Айдар (мужской, по умолчанию)"),
    Voice(id="baya", name="Бая (женский)"),
    Voice(id="kseniya", name="Ксения (kseniya, женский)"),
    Voice(id="eugene", name="Евгений (мужской)"),
    Voice(id="xenia", name="Ксения (xenia, женский)"),
)
SILERO_VOICES: tuple[str, ...] = tuple(voice.id for voice in _SILERO_VOICES)
_DEFAULT_VOICE_ALIASES = frozenset({"", "default", "0"})


def _import_torch() -> Any | None:
    """Import torch lazily; return None when it is not installed."""
    try:
        import torch

        return torch
    except Exception:
        return None


def available() -> bool:
    """True only when both torch and the model file are present.

    Never imports the model itself — ``GET /engines`` and ``resolve_auto``
    must stay fast and must not crash when the model is missing.
    """
    try:
        model_path = Path(settings.silero_model_path)
        if not model_path.is_file():
            return False
    except OSError:
        return False
    return _import_torch() is not None


def voices() -> list[Voice]:
    return list(_SILERO_VOICES)


# U+0301 combining acute after a vowel → Silero '+' before that vowel.
_ACUTE_AFTER_VOWEL_RE = re.compile(r"([аеёиоуыэюяАЕЁИОУЫЭЮЯ])\u0301")
_COMBINING_ACUTE_RE = re.compile(r"\u0301")


def convert_stress_marks(text: str) -> str:
    """Convert U+0301 stress marks to Silero's format (``+`` before the vowel).

    Existing ``+`` marks (ruaccent's native output) are left intact:
    ``"за́мок"`` → ``"з+амок"``, ``"замо́к"`` → ``"зам+ок"``.
    """
    converted = _ACUTE_AFTER_VOWEL_RE.sub(r"+\1", text)
    return _COMBINING_ACUTE_RE.sub("", converted)


def prepare_text(text: str) -> str:
    """Normalize text for Silero: numbers/punctuation/ruaccent + '+' stress marks."""
    return convert_stress_marks(normalize_text(text))


def resolve_voice(voice: str | None) -> str:
    """Map request/UI voice values to a Silero speaker id.

    Empty value, ``default`` and UI's auto value ``0`` fall back to
    ``aidar``. Unknown voices are an error — never a silent fallback.
    """
    normalized = (voice or "").strip().lower()
    if normalized in _DEFAULT_VOICE_ALIASES:
        return DEFAULT_VOICE
    if normalized in SILERO_VOICES:
        return normalized
    raise ValueError(
        f"Неизвестный голос Silero: {voice!r}. "
        f"Доступные: {', '.join(SILERO_VOICES)}"
    )


def _load_model(model_path: Path, use_gpu: bool) -> tuple[Any, str]:
    """Load the Silero torch-package model and select CPU/CUDA device."""
    torch = _import_torch()
    if torch is None:
        raise RuntimeError(
            "Silero: PyTorch не установлен. Установите CPU-колесо: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    model_path = Path(model_path)
    if not model_path.is_file():
        raise RuntimeError(f"Silero: файл модели не найден: {model_path}")
    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    try:
        model = torch.package.PackageImporter(str(model_path)).load_pickle(
            "tts_models", "model"
        )
        model.to(torch.device(device))
    except Exception as exc:
        raise RuntimeError(
            f"Silero: не удалось загрузить модель {model_path}: {exc}"
        ) from exc
    return model, device


class SileroEngine:
    """Silero v5_6_ru adapter behind the Engine Protocol."""

    id = ID
    capabilities = CAPABILITIES

    def __init__(self, request: EngineRequest) -> None:
        self.voice = resolve_voice(request.voice)
        self.speed = request.speed
        self.use_gpu = request.use_gpu
        self.device = "cpu"
        self._torch = _import_torch()
        self._model, self.device = _load_model(
            settings.silero_model_path, self.use_gpu
        )

    def voices(self) -> list[Voice]:
        return voices()

    def synthesize(self, text: str, out_path: Path) -> None:
        torch = self._torch
        if torch is None or self._model is None:
            raise RuntimeError("Silero: модель не загружена.")

        chunks = split_text_safely(text, CAPABILITIES.max_chars)
        if not chunks:
            raise ValueError("Silero: пустой текст для синтеза.")

        parts: list[Any] = []
        with torch.no_grad():
            for chunk in chunks:
                prepared = prepare_text(chunk)
                if not prepared.strip():
                    continue
                audio = self._model.apply_tts(
                    text=prepared,
                    speaker=self.voice,
                    sample_rate=SAMPLE_RATE,
                )
                audio = (
                    torch.as_tensor(audio)
                    .reshape(-1)
                    .to(dtype=torch.float32)
                    .cpu()
                )
                parts.append(audio)
        if not parts:
            raise ValueError("Silero: пустой текст для синтеза.")

        audio = torch.cat(parts) if len(parts) > 1 else parts[0]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav_to_mp3(out_path, lambda wav_path: self._write_wav(wav_path, audio))

    def _write_wav(self, wav_path: Path, audio: Any) -> None:
        torch = self._torch
        assert torch is not None
        pcm = (
            (audio.clamp(-1.0, 1.0) * 32767.0)
            .round()
            .to(torch.int16)
            .numpy()
            .tobytes()
        )
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(pcm)
