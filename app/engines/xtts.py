from __future__ import annotations

import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import psutil
from loguru import logger

from app.config import settings
from app.engines.audio import wav_to_mp3
from app.engines.base import EngineCapabilities, EngineRequest, Voice
from app.text_processing import normalize_text_for_xtts

# ── CUDA_HOME for DeepSpeed (needed before torch import) ─────────────────────
# DeepSpeed requires CUDA_HOME to be set before torch is imported.
# On systems without CUDA Toolkit, use a stub that satisfies the check.
_cuda_stub = os.path.join(os.environ.get("USERPROFILE", ""), ".cuda-stub")
if os.path.isdir(_cuda_stub) and not os.environ.get("CUDA_HOME"):
    os.environ["CUDA_HOME"] = _cuda_stub

# DeepSpeed: disable runtime JIT op compilation (we only need inference engine)
if not os.environ.get("DS_BUILD_OPS"):
    os.environ["DS_BUILD_OPS"] = "0"

# Ninja: ensure the binary is on PATH for DeepSpeed JIT checks
# User-installed packages (pip install --user) put exes in userbase/Python3XX/Scripts
import site as _site
_user_scripts = os.path.join(_site.getuserbase(), f"Python{sys.version_info.major}{sys.version_info.minor}", "Scripts")
if os.path.isdir(_user_scripts) and _user_scripts not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _user_scripts + os.pathsep + os.environ.get("PATH", "")
# Also check the system Scripts dir
_sys_scripts = os.path.join(sys.prefix, "Scripts")
if os.path.isdir(_sys_scripts) and _sys_scripts not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _sys_scripts + os.pathsep + os.environ.get("PATH", "")

# ── FFmpeg DLL search path (needed by torchcodec on Windows) ────────────────
_ffmpeg_dll_dir = os.path.join(os.environ.get("USERPROFILE", ""), ".ffmpeg-dlls")
if os.path.isdir(_ffmpeg_dll_dir):
    os.environ["PATH"] = _ffmpeg_dll_dir + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(_ffmpeg_dll_dir)
    except Exception:
        pass

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


_REPO_ROOT = Path(__file__).resolve().parents[2]
XTTS_MODEL_DIR = _REPO_ROOT / "xtts_models" / "v2.0.2"
XTTS_DEFAULT_SPEAKER = _REPO_ROOT / "speakers" / "my_voice.wav"
XTTS_HELPER_SCRIPT = Path(__file__).resolve().parents[1] / "_xtts_synthesize.py"
XTTS_PYTHON = Path(os.environ.get("XTTS_PYTHON", sys.executable))

ID = "xtts"
NAME = "XTTS v2 (Клонирование голоса)"
CAPABILITIES = EngineCapabilities(
    max_chars=settings.max_chars_per_chunk,
    streaming=False,
    stress_marks="none",
    cloning=True,
    needs_gpu=False,
    supports_gpu=True,
    license="CPML",
    owns_retry=False,
)

_PAUSE_MARKER_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-Z])")

_XTTS_MODEL_CACHE: dict[str, object] = {}
_XTTS_MARKER = object()  # Sentinel: use subprocess instead of in-process


def _xtts_python() -> str:
    return str(XTTS_PYTHON)


def available() -> bool:
    return XTTS_MODEL_DIR.exists() and (XTTS_MODEL_DIR / "config.json").exists()


def voices() -> list[Voice]:
    """Speaker reference WAVs from the ``speakers/`` directory."""
    speakers_dir = _REPO_ROOT / "speakers"
    result: list[Voice] = []
    if speakers_dir.exists():
        for wav in sorted(speakers_dir.glob("*.wav")):
            name = wav.stem.replace("_", " ").title()
            rel = str(wav.relative_to(_REPO_ROOT))
            result.append(Voice(id=rel, name=name))
    if result:
        return result
    return [Voice(id="speakers/my_voice.wav", name="My Voice")]


def prepare_text(text: str) -> str:
    """XTTS normalization: numbers/punctuation, no stress marks + pause hack."""
    normalized = normalize_text_for_xtts(text)
    return _PAUSE_MARKER_RE.sub("  ", normalized)


def resolve_speaker_wav(voice: str) -> str:
    """Resolve a speaker reference WAV from voice setting.

    ``voice`` can be an absolute path, a path relative to the repo root,
    or ``"default"`` (uses ``speakers/my_voice.wav``).
    """
    for candidate in (Path(voice), _REPO_ROOT / voice):
        if candidate.exists():
            logger.info(f"XTTS голос: {candidate}")
            return str(candidate)

    if XTTS_DEFAULT_SPEAKER.exists():
        logger.info(f"XTTS голос (fallback): {XTTS_DEFAULT_SPEAKER}")
        return str(XTTS_DEFAULT_SPEAKER)

    raise FileNotFoundError(f"XTTS: голос не найден: {voice}")


def _deepspeed_available() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            try:
                import deepspeed  # noqa: F401
                return True
            except ImportError:
                pass
    except Exception:
        pass
    return False


def extra() -> dict[str, Any]:
    """Extra metadata for the /engines payload (legacy XTTS-only field)."""
    return {"deepspeed_available": _deepspeed_available()}


def _apply_tts_shims() -> None:
    """Apply compatibility shims for coqui-tts on newer torch/transformers."""
    try:
        import transformers.pytorch_utils as _tpu
        if not hasattr(_tpu, "isin_mps_friendly") and torch is not None:
            _tpu.isin_mps_friendly = lambda elements, test_elements, **kw: torch.isin(elements, test_elements)
    except Exception:
        pass
    try:
        import librosa
        import numpy as _np
        if not hasattr(librosa, "magphase"):
            librosa.magphase = lambda D, power=1.0: (_np.abs(D) ** power, _np.exp(1j * _np.angle(D)))
        if not hasattr(librosa, "pyin"):
            librosa.pyin = lambda *a, **kw: (None, None, None)
    except Exception:
        pass
    try:
        import soundfile as _sf
        import torchaudio as _ta

        def _patched_load(audiopath: str, **kwargs) -> tuple:
            out_frames = kwargs.pop("out_frames", None)
            # always_2d=True → returns (channels, samples) for mono → 2D tensor
            data, sr = _sf.read(audiopath, always_2d=True, dtype="float32")
            # soundfile returns (samples, channels), transpose to (channels, samples)
            import numpy as _np2
            if data.ndim == 2:
                data = data.T
            else:
                data = data.reshape(1, -1)
            tensor = torch.from_numpy(data)
            if out_frames is not None:
                tensor = tensor[:, :out_frames]
            return tensor, sr

        _ta.load = _patched_load
    except Exception:
        pass
    # Patch XTTS tokenizer's per-language char_limit to avoid spurious warnings.
    # char_limits is an *instance* attribute (set in __init__), not a class attr.
    # Monkey-patch __init__ so every instance gets ru→600 instead of ru→182.
    try:
        from TTS.tts.models.xtts import VoiceBpeTokenizer

        _orig_init = VoiceBpeTokenizer.__init__

        def _patched_init(self, vocab_file=None):
            _orig_init(self, vocab_file)
            if hasattr(self, "char_limits") and "ru" in self.char_limits:
                self.char_limits["ru"] = 600

        VoiceBpeTokenizer.__init__ = _patched_init
    except Exception:
        pass


def _load_xtts_model(device: str = "cpu", *, use_deepspeed: bool = False) -> object:
    """Load XTTS model in-process and return the model object.

    When ``use_deepspeed=True`` and CUDA is available, tries optimisations
    in order: DeepSpeed (2–4×), then fp16 (1.5–2×), then standard.
    """
    _apply_tts_shims()

    if use_deepspeed and device == "cuda":
        # Try DeepSpeed first (requires MSVC Build Tools)
        try:
            return _load_xtts_model_deepspeed()
        except Exception as ds_err:
            logger.warning(f"DeepSpeed не удался: {ds_err}")
            # Fall back to standard GPU loading
            try:
                return _load_xtts_model_fp16()
            except Exception as fp16_err:
                logger.warning(f"XTTS fallback не удался: {fp16_err}")

    # Standard loading (CPU or GPU without optimisations)
    from TTS.api import TTS  # type: ignore
    tts = TTS(
        model_path=str(XTTS_MODEL_DIR),
        config_path=str(XTTS_MODEL_DIR / "config.json"),
    )
    tts = tts.to(device)
    return tts


def _load_xtts_model_fp16() -> object:
    """Load XTTS via high-level TTS API — standard path (no fp16 weight conversion).

    fp16 weight conversion is unsafe with coqui-tts (causes dtype mismatch).
    Use standard loading; speedup from GPU inference is already significant.
    """
    import torch
    from TTS.api import TTS  # type: ignore

    tts = TTS(
        model_path=str(XTTS_MODEL_DIR),
        config_path=str(XTTS_MODEL_DIR / "config.json"),
    )
    tts = tts.to("cuda")
    logger.info("XTTS загружен (GPU, стандартный режим)")
    return tts


def _load_xtts_model_deepspeed() -> object:
    """Load XTTS model with DeepSpeed inference enabled.

    Uses the low-level Xtts API because TTS.api.TTS does not expose
    the ``use_deepspeed`` parameter of ``load_checkpoint()``.

    Returns the raw ``Xtts`` model instance (NOT a TTS wrapper).
    Callers must check with ``hasattr(model, 'tts_to_file')`` to know
    which path to use for inference.
    """
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(str(XTTS_MODEL_DIR / "config.json"))

    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir=str(XTTS_MODEL_DIR),
        eval=True,
        use_deepspeed=True,
    )
    model.cuda()
    logger.info("XTTS загружен с DeepSpeed (низкоуровневый API)")
    return model


def _check_xtts_subprocess() -> None:
    """Verify that the helper script can run (fallback path)."""
    if not XTTS_HELPER_SCRIPT.exists():
        raise RuntimeError(
            "XTTS v2 requires coqui-tts (pip install coqui-tts). "
            "See _xtts_synthesize.py for details."
        )
    result = subprocess.run(
        [_xtts_python(), str(XTTS_HELPER_SCRIPT), "--check"],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"XTTS не доступен: {result.stderr.strip() or result.stdout.strip()}"
        )


def _memory_guard(min_free_mb: int = 300) -> None:
    BYTES_IN_MB = 1024 * 1024
    free_mb = psutil.virtual_memory().available / BYTES_IN_MB
    if free_mb < min_free_mb:
        raise MemoryError(f"Low RAM: available {free_mb:.1f}MB")


class XTTSEngine:
    """XTTS v2 voice-cloning adapter (legacy engine)."""

    id = ID
    capabilities = CAPABILITIES

    def __init__(self, request: EngineRequest) -> None:
        self.voice = request.voice
        self.speed = request.speed
        self.use_gpu = request.use_gpu
        self.use_deepspeed = bool(request.options.get("use_deepspeed", False))
        self.low_vram = bool(request.options.get("low_vram", False))
        self.device = "cpu"
        self._xtts_model = None
        self._xtts_speaker_wav: str | None = None
        self._xtts_is_low_level = False  # True when using Xtts directly (DeepSpeed path)
        self._xtts_speaker_latents: tuple | None = None  # (gpt_cond_latent, speaker_embedding)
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
            raise RuntimeError("XTTS v2 requested but model not found in xtts_models/v2.0.2/")

        try:
            # Try in-process loading; fall back to subprocess marker
            _cache_key = f"{XTTS_MODEL_DIR}:ds={self.use_deepspeed}:dev={self.device}"
            if _cache_key not in _XTTS_MODEL_CACHE:
                _XTTS_MODEL_CACHE[_cache_key] = _load_xtts_model(
                    self.device, use_deepspeed=self.use_deepspeed
                )
            self._xtts_model = _XTTS_MODEL_CACHE[_cache_key]
            self._xtts_speaker_wav = resolve_speaker_wav(self.voice)
            # Track whether we got a low-level Xtts model (DeepSpeed path)
            self._xtts_is_low_level = not hasattr(self._xtts_model, "tts_to_file")
            if self._xtts_is_low_level:
                logger.info("XTTS v2 загружен через низкоуровневый API (DeepSpeed)")
            else:
                logger.info("XTTS v2 загружен in-process")
        except ImportError:
            # TTS library not importable — use subprocess path
            logger.warning("TTS import failed, используем subprocess для XTTS")
            self._xtts_model = _XTTS_MARKER
            _check_xtts_subprocess()
            self._xtts_speaker_wav = resolve_speaker_wav(self.voice)
            self._xtts_is_low_level = False
        except Exception as _xtts_err:
            logger.error(f"XTTS v2 загрузка не удалась: {_xtts_err}")
            self._xtts_model = None
            self._xtts_is_low_level = False
            raise RuntimeError(
                f"XTTS v2 requested but failed to load: {_xtts_err}"
            ) from _xtts_err

    def _move_xtts_to_gpu(self) -> None:
        """Move the XTTS model from CPU to GPU for inference (Low VRAM path)."""
        if not self.low_vram:
            return
        if self._xtts_model is None or self._xtts_model is _XTTS_MARKER:
            return
        import torch
        try:
            self._xtts_model.to("cuda")
            logger.debug("XTTS модель перемещена на GPU")
        except Exception as exc:
            logger.warning(f"Не удалось переместить XTTS на GPU: {exc}")

    def _move_xtts_to_cpu(self) -> None:
        """Move the XTTS model from GPU back to CPU (Low VRAM path)."""
        if not self.low_vram:
            return
        if self._xtts_model is None or self._xtts_model is _XTTS_MARKER:
            return
        import torch
        try:
            self._xtts_model.to("cpu")
            torch.cuda.empty_cache()
            logger.debug("XTTS модель перемещена на CPU, CUDA кэш очищен")
        except Exception as exc:
            logger.warning(f"Не удалось переместить XTTS на CPU: {exc}")

    def _get_xtts_latents(self) -> tuple:
        """Get or compute speaker conditioning latents for low-level XTTS model."""
        if self._xtts_speaker_latents is not None:
            return self._xtts_speaker_latents

        if self._xtts_model is None or self._xtts_model is _XTTS_MARKER:
            raise RuntimeError("XTTS model not loaded")

        logger.info(f"Вычисление speaker latents для {self._xtts_speaker_wav}...")
        gpt_cond_latent, speaker_embedding = self._xtts_model.get_conditioning_latents(
            audio_path=[self._xtts_speaker_wav],
        )
        self._xtts_speaker_latents = (gpt_cond_latent, speaker_embedding)
        return self._xtts_speaker_latents

    def synthesize(self, text: str, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prepared = prepare_text(text)
        current_max = len(prepared)
        while True:
            try:
                self._synthesize_once(prepared[:current_max], out_path)
                return
            except MemoryError:
                current_max = max(
                    settings.min_chars_per_chunk,
                    int(current_max * settings.memory_reduction_factor),
                )
                if current_max <= settings.min_chars_per_chunk:
                    raise

    def _synthesize_once(self, text: str, out_path: Path) -> None:
        # RAM guard only for local models
        _memory_guard()
        # Low VRAM: move model to GPU before inference
        self._move_xtts_to_gpu()
        try:
            wav_to_mp3(out_path, lambda wav_path: self._xtts_to_file(text=text, out_path=wav_path))
        finally:
            # Low VRAM: move model back to CPU after inference
            self._move_xtts_to_cpu()

    @staticmethod
    def _validate_xtts_text(text: str, max_tokens: int = 380) -> str:
        """Ensure text fits within XTTS GPT token limit (402 tokens)."""
        if len(text) <= 250:
            return text

        try:
            from TTS.tts.models.xtts import VoiceBpeTokenizer

            tokenizer = VoiceBpeTokenizer(vocab_file=str(XTTS_MODEL_DIR / "vocab.json"))
            # Raise char_limit so check_input_length() doesn't warn.
            # The actual GPT limit is 402 tokens, not 182 characters.
            if hasattr(tokenizer, "char_limits"):
                tokenizer.char_limits["ru"] = 600
            ids = tokenizer.encode(text, "ru")  # type: ignore[arg-type]
            n_tokens = len(ids)
        except Exception:
            # Tokenizer not available (e.g. subprocess path) — use char heuristic:
            # Russian ~1.5–2.0 chars/token; 2.0 is safe worst-case.
            n_tokens = int(len(text) / 2.0)

        if n_tokens <= max_tokens:
            return text

        logger.warning(
            f"XTTS текст превышает лимит ({n_tokens} > {max_tokens} токенов): усекаем"
        )
        # Estimate truncation point in characters
        ratio = len(text) / max(n_tokens, 1)
        trunc_at = int(max_tokens * ratio * 0.85)  # 15% safety margin
        if trunc_at >= len(text):
            return text

        truncated = text[:trunc_at]
        # Try to break at the last sentence-ending punctuation
        for punct in (". ", "! ", "? ", ".\" ", "!\" ", "?\" "):
            last = truncated.rfind(punct)
            if last > trunc_at // 2:
                return truncated[: last + 1]
        # Fallback: break at last space
        last_space = truncated.rfind(" ")
        if last_space > trunc_at // 2:
            return truncated[:last_space]
        return truncated

    def _xtts_to_file(self, text: str, out_path: Path) -> None:
        assert self._xtts_model is not None

        text = self._validate_xtts_text(text)

        _err_output: str = ""

        # ── Low-level path (DeepSpeed / direct Xtts model) ──────────────────
        if self._xtts_is_low_level:
            self._xtts_low_level_to_file(text, out_path)
            return

        # ── High-level path (TTS.api.TTS) ───────────────────────────────────
        if self._xtts_model is not _XTTS_MARKER:
            try:
                logger.debug(f"XTTS in-process синтез: {len(text)} символов")
                self._xtts_model.tts_to_file(
                    text=text,
                    speaker_wav=self._xtts_speaker_wav,
                    language="ru",
                    file_path=str(out_path),
                    temperature=settings.xtts_temperature,
                    top_k=settings.xtts_top_k,
                    top_p=settings.xtts_top_p,
                    repetition_penalty=settings.xtts_repetition_penalty,
                    speed=self.speed,
                )
                logger.debug(f"XTTS in-process синтез завершён: {out_path}")
                return
            except MemoryError:
                # Let the adapter's MemoryError-shrink loop handle OOM
                # instead of falling back to a subprocess.
                raise
            except Exception as _inproc_err:
                _err_output = str(_inproc_err)
                logger.warning(f"XTTS in-process ошибка: {_inproc_err}")

        # ── Subprocess fallback ────────────────────────────────────────────
        self._xtts_subprocess_to_file(text, out_path, _err_output)

    def _xtts_low_level_to_file(self, text: str, out_path: Path) -> None:
        """Synthesize using the low-level Xtts model (DeepSpeed path).

        Uses ``model.inference()`` which returns a dict with a ``"wav"`` tensor.
        Writes int16 PCM WAV (consistent with subprocess and standard paths)
        so that ``_postprocess_wav`` can read it with the wave module.
        """
        assert self._xtts_model is not None
        assert self._xtts_model is not _XTTS_MARKER

        import numpy as np
        import torch

        gpt_cond_latent, speaker_embedding = self._get_xtts_latents()

        logger.debug(f"XTTS DeepSpeed синтез: {len(text)} символов")
        try:
            out = self._xtts_model.inference(
                text,
                "ru",
                gpt_cond_latent,
                speaker_embedding,
                temperature=settings.xtts_temperature,
                top_k=settings.xtts_top_k,
                top_p=settings.xtts_top_p,
                repetition_penalty=settings.xtts_repetition_penalty,
                speed=self.speed,
            )
        except Exception:
            logger.exception("XTTS DeepSpeed inference failed")
            raise

        wav = out["wav"]
        # wav shape: (1, num_samples) or (num_samples,)
        if isinstance(wav, torch.Tensor):
            wav = wav.squeeze().detach().cpu().numpy()
        else:
            wav = np.asarray(wav).squeeze()

        # Convert to int16 PCM (matching subprocess path and _postprocess_wav)
        wav = np.asarray(wav, dtype=np.float32)
        wav = np.clip(wav, -1.0, 1.0)
        wav_int16 = (wav * 32767.0).clip(-32768, 32767).astype(np.int16)
        pcm_bytes = wav_int16.tobytes()

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm_bytes)

        logger.debug(f"XTTS DeepSpeed синтез завершён: {out_path}")

    def _xtts_subprocess_to_file(
        self, text: str, out_path: Path, fallback_error: str = ""
    ) -> None:
        """Run XTTS synthesis via subprocess (fallback path)."""
        logger.debug(f"XTTS subprocess синтез: {len(text)} символов")
        cmd = [
            _xtts_python(),
            str(XTTS_HELPER_SCRIPT),
            str(XTTS_MODEL_DIR),
            self._xtts_speaker_wav or "",
            str(out_path),
            text,
            str(settings.xtts_temperature),
            str(settings.xtts_top_k),
            str(settings.xtts_top_p),
            str(settings.xtts_repetition_penalty),
            str(self.speed),
        ]
        # Pass --deepspeed to subprocess when the user requested it.
        # The subprocess may use a different Python (XTTS_PYTHON) with
        # proper CUDA setup — let it decide if DeepSpeed is available.
        if self.use_deepspeed:
            cmd.append("--deepspeed")
        if self.low_vram:
            cmd.append("--low-vram")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            _msg = result.stderr.strip() or result.stdout.strip() or fallback_error
            logger.warning(f"XTTS subprocess ошибка (rc={result.returncode}): {_msg[:500]}")
            if "libtorchcodec" in _msg or "FFmpeg" in _msg:
                raise RuntimeError(
                    "XTTS требует FFmpeg на Windows. Установите FFmpeg (full-shared) "
                    "или используйте отдельный Python 3.11/3.12 venv.\n"
                    "Скачать FFmpeg: https://ffmpeg.org/download.html"
                )
            raise RuntimeError(f"XTTS subprocess failed: {_msg}")
