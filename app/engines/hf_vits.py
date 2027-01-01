from __future__ import annotations

import re
import wave
from pathlib import Path

from app.config import settings
from app.engines.audio import wav_to_mp3
from app.engines.base import EngineCapabilities, EngineRequest, Voice
from app.text_processing import normalize_text

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

_REPO_ROOT = Path(__file__).resolve().parents[2]
HF_VITS_MODEL_DIR = _REPO_ROOT / "tts_ru_free_hf_vits_high_multispeaker"

ID = "hf_vits_local"
NAME = "VITS (Локальная модель)"
CAPABILITIES = EngineCapabilities(
    max_chars=settings.max_chars_per_chunk,
    streaming=False,
    stress_marks="input",
    cloning=False,
    needs_gpu=False,
    supports_gpu=True,
    license="—",
    owns_retry=False,
)

_PAUSE_MARKER_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-Z])")
_HF_VITS_VOICES = (
    Voice(id="0", name="Женский"),
    Voice(id="1", name="Мужской"),
)


def available() -> bool:
    return HF_VITS_MODEL_DIR.exists()


def voices() -> list[Voice]:
    return list(_HF_VITS_VOICES)


def prepare_text(text: str) -> str:
    """VITS normalization: numbers/accents/punctuation + pause hack."""
    normalized = normalize_text(text)
    return _PAUSE_MARKER_RE.sub("  ", normalized)


def _parse_speaker_id(value: str) -> int:
    normalized = (value or "").strip().lower()
    if normalized in {"1", "m", "male", "man", "м", "муж", "мужской"}:
        return 1
    return 0


class HFVitsEngine:
    """HF VITS multi-speaker adapter (legacy engine)."""

    id = ID
    capabilities = CAPABILITIES

    def __init__(self, request: EngineRequest) -> None:
        self.voice = request.voice
        self.speed = request.speed
        self.use_gpu = request.use_gpu
        self.device = "cpu"
        self._hf_model = None
        self._hf_tokenizer = None
        self._init_engine()

    def voices(self) -> list[Voice]:
        return voices()

    def _init_engine(self) -> None:
        can_cuda = bool(
            self.use_gpu
            and torch is not None
            and hasattr(torch, "cuda")
            and torch.cuda.is_available()
        )
        self.device = "cuda" if can_cuda else "cpu"

        if not available():
            raise RuntimeError("HF VITS requested but model not found")

        try:
            from transformers import AutoTokenizer, VitsModel  # type: ignore

            self._hf_model = VitsModel.from_pretrained(str(HF_VITS_MODEL_DIR)).to(
                self.device
            )
            self._hf_model.eval()
            self._hf_tokenizer = AutoTokenizer.from_pretrained(str(HF_VITS_MODEL_DIR))
        except Exception as err:
            self._hf_model = None
            self._hf_tokenizer = None
            raise RuntimeError("HF VITS requested but failed to load") from err

    def synthesize(self, text: str, out_path: Path) -> None:
        prepared = prepare_text(text)
        wav_to_mp3(out_path, lambda wav_path: self._hf_vits_to_file(prepared, wav_path))

    def _hf_vits_to_file(self, text: str, out_path: Path) -> None:
        PCM_16BIT_MAX = 32767.0
        WAV_CHANNELS = 1
        WAV_SAMPLE_WIDTH_BYTES = 2

        assert self._hf_model is not None
        assert self._hf_tokenizer is not None
        assert torch is not None

        speaker = _parse_speaker_id(self.voice)
        inputs = self._hf_tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = self._hf_model(**inputs, speaker_id=speaker).waveform
            waveform = output.squeeze(0).detach().cpu().clamp(-1.0, 1.0)
            pcm16 = (waveform * PCM_16BIT_MAX).to(torch.int16).numpy().tobytes()

        with wave.open(str(out_path), "wb") as wav_file:
            wav_file.setnchannels(WAV_CHANNELS)
            wav_file.setsampwidth(WAV_SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(int(self._hf_model.config.sampling_rate))
            wav_file.writeframes(pcm16)
