from __future__ import annotations

import base64
import re
import subprocess
import sys
from pathlib import Path

from app.config import settings
from app.engines.audio import wav_to_mp3
from app.engines.base import EngineCapabilities, EngineRequest, Voice
from app.text_processing import normalize_text

ID = "sapi"
NAME = "Windows SAPI"
CAPABILITIES = EngineCapabilities(
    max_chars=settings.max_chars_per_chunk,
    streaming=False,
    stress_marks="input",
    cloning=False,
    needs_gpu=False,
    supports_gpu=False,
    license="Windows SAPI",
    owns_retry=False,
)

_PAUSE_MARKER_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-Z])")
_SAPI_VOICES = (Voice(id="default", name="Системный голос"),)


def available() -> bool:
    return sys.platform == "win32"


def voices() -> list[Voice]:
    return list(_SAPI_VOICES)


def prepare_text(text: str) -> str:
    """SAPI normalization: numbers/accents/punctuation + pause hack."""
    normalized = normalize_text(text)
    return _PAUSE_MARKER_RE.sub("  ", normalized)


class SAPIEngine:
    """Windows SAPI adapter (legacy engine)."""

    id = ID
    capabilities = CAPABILITIES

    def __init__(self, request: EngineRequest) -> None:
        self.voice = request.voice
        self.speed = request.speed
        self.use_gpu = request.use_gpu
        self.device = "cpu"

    def voices(self) -> list[Voice]:
        return voices()

    def synthesize(self, text: str, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prepared = prepare_text(text)
        wav_to_mp3(out_path, lambda wav_path: self._sapi_to_file(prepared, wav_path))

    def _sapi_to_file(self, text: str, out_path: Path) -> None:
        SAPI_MIN_RATE = -10
        SAPI_MAX_RATE = 10
        SAPI_RATE_MULTIPLIER = 10

        rate = max(
            SAPI_MIN_RATE,
            min(SAPI_MAX_RATE, int((self.speed - 1.0) * SAPI_RATE_MULTIPLIER)),
        )
        # Base64-encode the text to avoid PowerShell escaping issues
        text_b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$bytes = [Convert]::FromBase64String('{text_b64}'); "
            "$text = [System.Text.Encoding]::UTF8.GetString($bytes); "
            f"$s.Rate = {rate}; "
            f"$s.SetOutputToWaveFile('{out_path}'); "
            "$s.Speak($text); "
            "$s.Dispose();"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "Unknown SAPI error").strip()
            raise RuntimeError(f"SAPI synthesis failed: {message}")
