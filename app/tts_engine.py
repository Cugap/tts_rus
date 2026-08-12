from __future__ import annotations

import base64
import enum
import os
import subprocess
import sys
import threading
import time as _time_module
import wave
from pathlib import Path

import psutil

from loguru import logger

from app.config import settings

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


XTTS_MODEL_DIR = Path(__file__).resolve().parent.parent / "xtts_models" / "v2.0.2"
XTTS_DEFAULT_SPEAKER = Path(__file__).resolve().parent.parent / "speakers" / "my_voice.wav"
XTTS_HELPER_SCRIPT = Path(__file__).resolve().parent / "_xtts_synthesize.py"
XTTS_PYTHON = Path(os.environ.get("XTTS_PYTHON", sys.executable))


def _xtts_python() -> str:
    return str(XTTS_PYTHON)


_XTTS_MODEL_CACHE: dict[str, object] = {}
_XTTS_MARKER = object()  # Sentinel: use subprocess instead of in-process

# ── Circuit Breaker ────────────────────────────────────────────────────────
# Fast-fail when Edge TTS is degraded: stops burning retries on a dead backend
# and lets it recover before we resume synthesis.

class CircuitState(enum.Enum):
    CLOSED = "closed"        # Normal — requests flow through
    OPEN = "open"            # Failing — reject immediately
    HALF_OPEN = "half_open"  # Testing — allow limited requests


class CircuitBreaker:
    """Tracks failures in a sliding window and opens the circuit when the
    failure rate exceeds the threshold.

    After *recovery_timeout* seconds in OPEN, automatically transitions to
    HALF_OPEN where a limited number of test requests are allowed.  If they
    succeed the circuit closes; a single failure re-opens it.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 120.0,
        window: float = 120.0,
        half_open_successes: int = 2,
    ):
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._window = window
        self._half_open_needed = half_open_successes

        self._state = CircuitState.CLOSED
        self._failure_times: list[float] = []
        self._half_open_ok = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    # -- public read-only ---------------------------------------------------

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition()
            return self._state

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    @property
    def failure_count(self) -> int:
        with self._lock:
            self._clean()
            return len(self._failure_times)

    # -- actions ------------------------------------------------------------

    def allow_request(self) -> bool:
        """Return *False* when the circuit is OPEN — caller should abort."""
        with self._lock:
            self._maybe_transition()
            return self._state != CircuitState.OPEN

    def record_success(self) -> None:
        with self._lock:
            self._clean()
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_ok += 1
                if self._half_open_ok >= self._half_open_needed:
                    self._state = CircuitState.CLOSED
                    self._failure_times.clear()
                    self._half_open_ok = 0
                    logger.info("Edge TTS circuit breaker: HALF_OPEN → CLOSED (recovered)")
            elif self._state == CircuitState.CLOSED:
                # Gradual decay: one success removes one old failure
                if self._failure_times:
                    self._failure_times.pop(0)

    def record_failure(self) -> None:
        with self._lock:
            now = _time_module.monotonic()
            self._failure_times.append(now)
            self._clean()

            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = now
                logger.warning("Edge TTS circuit breaker: HALF_OPEN → OPEN (test request failed)")
            elif self._state == CircuitState.CLOSED and len(self._failure_times) >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now
                logger.warning(
                    f"Edge TTS circuit breaker: CLOSED → OPEN "
                    f"({len(self._failure_times)} failures in {self._window:.0f}s window)"
                )

    def backoff_seconds(self, base: float = 2.0) -> float:
        """Return a recommended delay before the next retry.

        Grows exponentially with the number of recent failures, capped at 60 s.
        Callers should add jitter.
        """
        with self._lock:
            self._clean()
            n = len(self._failure_times)
            if n == 0:
                return base
            return min(base * (2.0 ** n), 60.0)

    # -- internal -----------------------------------------------------------

    def _clean(self) -> None:
        now = _time_module.monotonic()
        self._failure_times = [
            t for t in self._failure_times
            if now - t < self._window
        ]

    def _maybe_transition(self) -> None:
        if self._state == CircuitState.OPEN:
            if _time_module.monotonic() - self._opened_at >= self._recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_ok = 0
                logger.info("Edge TTS circuit breaker: OPEN → HALF_OPEN (testing recovery)")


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


class TTSEngine:
    def __init__(
        self,
        engine: str = "auto",
        voice: str = "default",
        speed: float = 1.0,
        use_gpu: bool = True,
        use_deepspeed: bool = False,
        low_vram: bool = False,
    ):
        self.requested_engine = engine
        self.voice = voice
        self.speed = speed
        self.use_gpu = use_gpu
        self.use_deepspeed = use_deepspeed
        self.low_vram = low_vram
        self.device = "cpu"
        self._engine_mode = "sapi"
        self._hf_model = None
        self._hf_tokenizer = None
        self._xtts_model = None
        self._xtts_speaker_wav: str | None = None
        self._xtts_is_low_level = False  # True when using Xtts directly (DeepSpeed path)
        self._xtts_speaker_latents: tuple | None = None  # (gpt_cond_latent, speaker_embedding)

        self._init_engine()

    @property
    def engine_mode(self) -> str:
        return self._engine_mode

    def _init_engine(self) -> None:
        can_cuda = bool(
            self.use_gpu
            and torch is not None
            and hasattr(torch, "cuda")
            and torch.cuda.is_available()
        )
        self.device = "cuda" if can_cuda else "cpu"

        # ── XTTS v2 ────────────────────────────────────────────────────────
        if self.requested_engine in ("auto", "xtts"):
            xtts_config = XTTS_MODEL_DIR / "config.json"
            if XTTS_MODEL_DIR.exists() and xtts_config.exists():
                try:
                    # Try in-process loading; fall back to subprocess marker
                    _cache_key = f"{XTTS_MODEL_DIR}:ds={self.use_deepspeed}:dev={self.device}"
                    if _cache_key not in _XTTS_MODEL_CACHE:
                        _XTTS_MODEL_CACHE[_cache_key] = _load_xtts_model(
                            self.device, use_deepspeed=self.use_deepspeed
                        )
                    self._xtts_model = _XTTS_MODEL_CACHE[_cache_key]
                    self._engine_mode = "xtts"
                    self._xtts_speaker_wav = self._resolve_speaker_wav(self.voice)
                    # Track whether we got a low-level Xtts model (DeepSpeed path)
                    self._xtts_is_low_level = not hasattr(self._xtts_model, "tts_to_file")
                    if self._xtts_is_low_level:
                        logger.info("XTTS v2 загружен через низкоуровневый API (DeepSpeed)")
                    else:
                        logger.info("XTTS v2 загружен in-process")
                    return
                except ImportError:
                    # TTS library not importable — use subprocess path
                    logger.warning("TTS import failed, используем subprocess для XTTS")
                    self._xtts_model = _XTTS_MARKER
                    _check_xtts_subprocess()
                    self._engine_mode = "xtts"
                    self._xtts_speaker_wav = self._resolve_speaker_wav(self.voice)
                    self._xtts_is_low_level = False
                    return
                except Exception as _xtts_err:
                    logger.error(f"XTTS v2 загрузка не удалась: {_xtts_err}")
                    self._xtts_model = None
                    self._xtts_is_low_level = False
                    if self.requested_engine == "xtts":
                        raise RuntimeError(
                            f"XTTS v2 requested but failed to load: {_xtts_err}"
                        ) from _xtts_err
            elif self.requested_engine == "xtts":
                raise RuntimeError("XTTS v2 requested but model not found in xtts_models/v2.0.2/")

        # ── VITS (HF) ──────────────────────────────────────────────────────
        if self.requested_engine in ("auto", "hf_vits_local"):
            hf_model_dir = (
                Path(__file__).resolve().parent.parent
                / "tts_ru_free_hf_vits_high_multispeaker"
            )
            if hf_model_dir.exists():
                try:
                    from transformers import AutoTokenizer, VitsModel  # type: ignore

                    self._hf_model = VitsModel.from_pretrained(str(hf_model_dir)).to(
                        self.device
                    )
                    self._hf_model.eval()
                    self._hf_tokenizer = AutoTokenizer.from_pretrained(str(hf_model_dir))
                    self._engine_mode = "hf_vits_local"
                    return
                except Exception:
                    self._hf_model = None
                    self._hf_tokenizer = None
                    if self.requested_engine == "hf_vits_local":
                        raise RuntimeError("HF VITS requested but failed to load")
            elif self.requested_engine == "hf_vits_local":
                raise RuntimeError("HF VITS requested but model not found")

        # ── Edge TTS (Microsoft Neural voices, no local model) ──────────
        if self.requested_engine in ("auto", "edge"):
            try:
                import edge_tts  # noqa: F401
                self._engine_mode = "edge"
                logger.info("Edge TTS доступен")
                return
            except ImportError:
                if self.requested_engine == "edge":
                    raise RuntimeError(
                        "Edge TTS requested but edge-tts is not installed. "
                        "Установите: pip install edge-tts"
                    )

        if self.requested_engine not in ("auto", "sapi"):
            raise RuntimeError(f"Requested engine '{self.requested_engine}' is not available.")

        self._engine_mode = "sapi"

    def _resolve_speaker_wav(self, voice: str) -> str:
        """Resolve a speaker reference WAV from voice setting.

        ``voice`` can be an absolute path, a path relative to the repo root,
        or ``"default"`` (uses ``speakers/my_voice.wav``).
        """
        repo_root = Path(__file__).resolve().parent.parent

        # Try as-is (absolute), then relative to repo root
        for candidate in (Path(voice), repo_root / voice):
            if candidate.exists():
                logger.info(f"XTTS голос: {candidate}")
                return str(candidate)

        # Fallback
        if XTTS_DEFAULT_SPEAKER.exists():
            logger.info(f"XTTS голос (fallback): {XTTS_DEFAULT_SPEAKER}")
            return str(XTTS_DEFAULT_SPEAKER)

        raise FileNotFoundError(f"XTTS: голос не найден: {voice}")

    @staticmethod
    def _memory_guard(min_free_mb: int = 300) -> None:
        BYTES_IN_MB = 1024 * 1024
        free_mb = psutil.virtual_memory().available / BYTES_IN_MB
        if free_mb < min_free_mb:
            raise MemoryError(f"Low RAM: available {free_mb:.1f}MB")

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

    def synthesize_to_file(self, text: str, out_path: Path) -> None:
        self._memory_guard()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        is_mp3 = out_path.suffix.lower() == ".mp3"
        temp_wav = out_path.with_suffix(".wav") if is_mp3 else out_path

        # Edge TTS outputs directly to the target format — skip WAV pipeline
        if self._engine_mode == "edge":
            self._edge_to_file(text=text, out_path=out_path)
            return

        # Low VRAM: move model to GPU before inference
        self._move_xtts_to_gpu()

        try:
            if self._engine_mode == "xtts" and self._xtts_model is not None:
                self._xtts_to_file(text=text, out_path=temp_wav)
            elif (
                self._engine_mode == "hf_vits_local"
                and self._hf_model is not None
                and self._hf_tokenizer is not None
                and torch is not None
            ):
                self._hf_vits_to_file(text=text, out_path=temp_wav)
            elif self._engine_mode == "sapi":
                self._sapi_to_file(text=text, out_path=temp_wav)
            else:
                raise RuntimeError("No available TTS engine")
        finally:
            # Low VRAM: move model back to CPU after inference
            self._move_xtts_to_cpu()

        # Постобработка WAV: обрезка тишины + нормализация громкости
        if temp_wav.exists() and temp_wav.stat().st_size > 44:
            self._postprocess_wav(temp_wav)

        if is_mp3:
            self._convert_wav_to_mp3(temp_wav, out_path)

    def _postprocess_wav(self, wav_path: Path) -> None:
        """Trim silence and normalize peak volume of a WAV file in-place."""
        try:
            import numpy as np

            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                nframes = wf.getnframes()
                raw = wf.readframes(nframes)

            if sampwidth == 2:
                dtype = np.int16
            elif sampwidth == 4:
                dtype = np.int32
            else:
                return  # unsupported, skip

            data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            if nchannels > 1:
                data = data.reshape(-1, nchannels)
                # Convert to mono by averaging channels
                data = data.mean(axis=1)

            # ── Trim leading/trailing silence ──────────────────────────────
            if settings.audio_trim_silence:
                threshold_abs = 10.0 ** (settings.audio_trim_threshold_db / 20.0) * 32767.0
                mask = np.abs(data) > threshold_abs
                if mask.any():
                    # Extend boundaries by 50ms for safety
                    safety = int(sr * 0.05)
                    start = max(0, int(np.argmax(mask)) - safety)
                    end = min(len(data), len(data) - int(np.argmax(mask[::-1])) + safety)
                    data = data[start:end]

            # ── Peak normalization (to -1 dB) ──────────────────────────────
            if settings.audio_normalize_peak and len(data) > 0:
                peak = np.max(np.abs(data))
                if peak > 0:
                    target_peak = 32767.0 * 0.89  # -1 dBFS
                    gain = target_peak / peak
                    data = np.clip(data * gain, -32767.0, 32767.0)

            # Write back
            pcm_out = data.astype(dtype).tobytes()
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(sampwidth)
                wf.setframerate(sr)
                wf.writeframes(pcm_out)

        except Exception as exc:
            logger.warning(f"Post-processing WAV не удался: {exc}")

    def _convert_wav_to_mp3(self, wav_path: Path, mp3_path: Path) -> None:
        import lameenc

        with wave.open(str(wav_path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            pcm_data = wav.readframes(wav.getnframes())

        encoder = lameenc.Encoder()
        encoder.set_in_sample_rate(sample_rate)
        encoder.set_channels(channels)
        encoder.set_quality(settings.mp3_quality_normal)

        if settings.mp3_use_vbr:
            # VBR: качество от 0 (лучшее) до 9 (худшее)
            vbr_quality = max(0, min(9, int(round(settings.mp3_vbr_quality))))
            encoder.set_vbr(2)  # mode 2 = vbr_rh (стандартный VBR в LAME)
            encoder.set_vbr_quality(vbr_quality)
        else:
            # CBR с повышенным битрейтом
            encoder.set_bit_rate(settings.mp3_bitrate_kbps)

        mp3_data = encoder.encode(pcm_data)
        mp3_data += encoder.flush()

        mp3_path.write_bytes(mp3_data)
        wav_path.unlink(missing_ok=True)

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

    # Per-class state: warmup flag + lock (one warmup across all instances)
    _edge_warmed_up = False
    _edge_warmup_lock = None
    # Voices that returned NoAudioReceived too many times — skip for
    # the rest of the session (cleared on process restart).
    _EDGE_BLACKLISTED_VOICES: set[str] = set()
    # Circuit breaker — session-wide, fast-fails when the service degrades.
    _edge_circuit_breaker: CircuitBreaker | None = None

    @classmethod
    def _get_edge_circuit_breaker(cls) -> CircuitBreaker:
        """Lazily create the session-wide circuit breaker."""
        if cls._edge_circuit_breaker is None:
            cls._edge_circuit_breaker = CircuitBreaker(
                failure_threshold=settings.edge_cb_failure_threshold,
                recovery_timeout=settings.edge_cb_recovery_timeout_s,
                window=settings.edge_cb_window_s,
                half_open_successes=settings.edge_cb_half_open_successes,
            )
        return cls._edge_circuit_breaker

    @classmethod
    def _edge_warmup(cls) -> None:
        """Run connectivity warmup to the Edge TTS endpoint.

        The first few requests to Microsoft's TTS service often return
        ``NoAudioReceived``.  4-5 warmup calls (short text, discarded)
        reliably establish the connection so real synthesis succeeds.

        Rotates through fallback voices so we warm up more than one
        backend shard — useful when the primary voice is degraded.
        """
        import asyncio
        import random
        import tempfile
        import threading

        import edge_tts

        if cls._edge_warmup_lock is None:
            cls._edge_warmup_lock = threading.Lock()

        with cls._edge_warmup_lock:
            if cls._edge_warmed_up:
                return

            primary_voice = settings.edge_voice
            warmup_voices: list[str] = [primary_voice]
            for v in cls._EDGE_FALLBACK_VOICES:
                if v != primary_voice:
                    warmup_voices.append(v)

            async def _warmup() -> None:
                warmup_ok = 0
                total_attempts = 6  # 2 rounds × 3 voices, or 6 on primary

                for i in range(total_attempts):
                    # Rotate voices: every 2nd attempt switch voice.
                    voice = warmup_voices[(i // 2) % len(warmup_voices)]
                    try:
                        communicate = edge_tts.Communicate("Тест.", voice)
                        with tempfile.NamedTemporaryFile(
                            suffix=".mp3", delete=True
                        ) as tmp:
                            await asyncio.wait_for(
                                communicate.save(tmp.name), timeout=15.0,
                            )
                        warmup_ok += 1
                    except Exception:
                        pass
                    if i < total_attempts - 1:
                        # Small jittered delay between warmup pings.
                        await asyncio.sleep(random.uniform(0.8, 1.5))

                if warmup_ok > 0:
                    logger.info(
                        f"Edge TTS connection warmed up ({warmup_ok}/{total_attempts} ok)"
                    )
                else:
                    logger.warning(
                        f"Edge TTS warmup: all {total_attempts} attempts failed "
                        f"— синтез будет продолжаться с ретраями"
                    )

            try:
                asyncio.run(_warmup())
            except Exception as exc:
                logger.warning(f"Edge TTS warmup error: {exc}")
            finally:
                cls._edge_warmed_up = True  # Proceed regardless

    # Voices to rotate through when the primary fails.
    # Microsoft has multiple Russian neural voices — different voices
    # often hit different backend shards, bypassing per-shard throttling.
    _EDGE_FALLBACK_VOICES: tuple[str, ...] = (
        "ru-RU-SvetlanaNeural",
    )

    def _edge_to_file(self, text: str, out_path: Path) -> None:
        """Synthesize text to audio using Microsoft Edge TTS (cloud).

        Retry strategy (up to 10 attempts):
          - Jittered exponential backoff so requests don't thundering-herd.
          - Voice rotation — switch to a fallback voice after 3 failures.
          - Voice blacklisting — after 2 NoAudioReceived on the same voice,
            skip it for the rest of the session.
          - Cool-down — after 5 consecutive failures, pause 45–60 s.
          - All network-level exceptions are retried, not just timeouts.
        """
        import asyncio
        import html
        import random
        import time

        import edge_tts
        from edge_tts.exceptions import (
            NoAudioReceived,
            UnexpectedResponse,
            UnknownResponse,
            WebSocketError,
        )

        # One-time connectivity warmup on first call
        if not self._edge_warmed_up:
            self._edge_warmup()

        primary_voice = self.voice if self.voice != "default" else settings.edge_voice

        # Build the fallback voice list: primary + alternates (deduplicated).
        # Skip blacklisted voices.
        fallback_voices: list[str] = []
        for v in [primary_voice, *self._EDGE_FALLBACK_VOICES]:
            if v not in fallback_voices and v not in self._EDGE_BLACKLISTED_VOICES:
                fallback_voices.append(v)
        if not fallback_voices:
            # All voices blacklisted — reset and try again (maybe the
            # service recovered while we were failing).
            logger.warning(
                "Edge TTS: все голоса в блэклисте — сбрасываю блэклист"
            )
            self._EDGE_BLACKLISTED_VOICES.clear()
            fallback_voices = [primary_voice, *self._EDGE_FALLBACK_VOICES]

        #
        # Helper: build SSML payload for a given chunk of text.
        #
        def _build_payload(chunk_text: str) -> str:
            if abs(self.speed - 1.0) < 0.01:
                return chunk_text
            rate_pct = f"{int((self.speed - 1.0) * 100):+d}%"
            return (
                f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis"'
                f' xml:lang="ru-RU">'
                f'<prosody rate="{rate_pct}">{html.escape(chunk_text)}</prosody>'
                f'</speak>'
            )

        async def _run() -> None:
            last_err: Exception | None = None
            timeout = settings.edge_request_timeout_s
            number_of_attempts = settings.edge_max_retries

            # ── Circuit breaker ──────────────────────────────────────────
            cb = self._get_edge_circuit_breaker()
            if not cb.allow_request():
                raise RuntimeError(
                    "Edge TTS circuit breaker is OPEN — service appears degraded"
                )

            consecutive_failures = 0
            voice_idx = 0
            # Per-voice NoAudioReceived streak for blacklisting.
            voice_nar_streak: dict[str, int] = {}

            for attempt in range(number_of_attempts):
                # Re-check: circuit may have opened during a long cool-down.
                if not cb.allow_request():
                    raise RuntimeError(
                        "Edge TTS circuit breaker opened during retries"
                    )

                voice = fallback_voices[voice_idx % len(fallback_voices)]
                payload = _build_payload(text)

                communicate = edge_tts.Communicate(payload, voice)
                try:
                    await asyncio.wait_for(
                        communicate.save(str(out_path)),
                        timeout=timeout,
                    )
                    # Validate audio duration to catch truncated responses
                    # (Edge TTS may return partial audio without raising errors)
                    try:
                        self._validate_audio_duration(text, out_path)
                    except RuntimeError as val_err:
                        last_err = val_err
                        logger.warning(
                            f"Edge TTS truncated audio (attempt {attempt + 1}/{number_of_attempts}, "
                            f"voice={voice}, {len(text)} chars): {val_err}"
                        )
                        consecutive_failures += 1
                        cb.record_failure()
                        # Fall through to retry logic below
                    else:
                        cb.record_success()
                        return  # success — audio is valid
                except asyncio.TimeoutError:
                    last_err = TimeoutError(
                        f"Edge TTS request timed out after {timeout}s"
                    )
                    logger.warning(
                        f"Edge TTS timeout (attempt {attempt + 1}/{number_of_attempts}, "
                        f"voice={voice}, {len(text)} chars)"
                    )
                    consecutive_failures += 1
                    cb.record_failure()
                except NoAudioReceived:
                    last_err = NoAudioReceived(
                        "No audio was received. "
                        "Please verify that your parameters are correct."
                    )
                    logger.warning(
                        f"Edge TTS NoAudioReceived (attempt {attempt + 1}/{number_of_attempts}, "
                        f"voice={voice}, {len(text)} chars)"
                    )
                    consecutive_failures += 1
                    cb.record_failure()
                    # Track per-voice NoAudioReceived streak.
                    # Blacklist after 2 consecutive failures — the voice
                    # shard is likely degraded and won't recover this session.
                    voice_nar_streak[voice] = voice_nar_streak.get(voice, 0) + 1
                    if voice_nar_streak[voice] >= 2:
                        if voice not in self._EDGE_BLACKLISTED_VOICES:
                            self._EDGE_BLACKLISTED_VOICES.add(voice)
                            logger.warning(
                                f"Edge TTS: голос {voice} заблокирован "
                                f"(NoAudioReceived ×{voice_nar_streak[voice]})"
                            )
                        # Force voice switch next iteration.
                        if voice_idx < len(fallback_voices) - 1:
                            voice_idx += 1
                            logger.info(
                                f"Edge TTS: принудительно переключаем голос → "
                                f"{fallback_voices[voice_idx]}"
                            )
                except (UnexpectedResponse, UnknownResponse, WebSocketError) as exc:
                    last_err = exc
                    logger.warning(
                        f"Edge TTS {type(exc).__name__} (attempt {attempt + 1}/{number_of_attempts}, "
                        f"voice={voice}): {exc}"
                    )
                    consecutive_failures += 1
                    cb.record_failure()
                except OSError as exc:
                    # Connection reset, EOF, etc. — retryable.
                    last_err = exc
                    logger.warning(
                        f"Edge TTS OS error (attempt {attempt + 1}/{number_of_attempts}, "
                        f"voice={voice}): {exc}"
                    )
                    consecutive_failures += 1
                    cb.record_failure()
                except RuntimeError as exc:
                    # "stream can only be called once" or similar — retryable
                    # with a fresh Communicate object next iteration.
                    last_err = exc
                    logger.warning(
                        f"Edge TTS runtime error (attempt {attempt + 1}/{number_of_attempts}): {exc}"
                    )
                    consecutive_failures += 1
                    cb.record_failure()

                # ── Voice rotation ─────────────────────────────────────────
                # Switch voice every 3 consecutive failures to escape
                # a potentially degraded backend shard.
                if consecutive_failures > 0 and consecutive_failures % 3 == 0:
                    voice_idx += 1
                    if voice_idx < len(fallback_voices):
                        logger.info(
                            f"Edge TTS: переключаем голос {voice} → {fallback_voices[voice_idx]}"
                        )

                # ── Backoff (adaptive via circuit breaker + cool-down) ────
                next_attempt_number = attempt + 1
                if next_attempt_number < number_of_attempts:
                    # Cool-down after many consecutive failures: long pause.
                    if consecutive_failures >= 5:
                        cool_down = random.uniform(45.0, 60.0)
                        logger.warning(
                            f"Edge TTS cool-down {cool_down:.0f}s после "
                            f"{consecutive_failures} ошибок подряд"
                        )
                        await asyncio.sleep(cool_down)
                        consecutive_failures = 0
                    else:
                        # Adaptive delay from circuit breaker (grows with
                        # recent failure count), with ±50 % jitter.
                        delay = cb.backoff_seconds(base=2.0)
                        jitter = random.uniform(0.5, 1.5)
                        await asyncio.sleep(delay * jitter)

            raise last_err  # type: ignore[misc]

        logger.debug(f"Edge TTS синтез: {len(text)} символов")
        asyncio.run(_run())
        logger.debug(f"Edge TTS синтез завершён: {out_path}")

        # Rate limiting between requests
        if settings.edge_request_delay_ms > 0:
            time.sleep(settings.edge_request_delay_ms / 1000.0)

    def _hf_vits_to_file(self, text: str, out_path: Path) -> None:
        PCM_16BIT_MAX = 32767.0
        WAV_CHANNELS = 1
        WAV_SAMPLE_WIDTH_BYTES = 2

        assert self._hf_model is not None
        assert self._hf_tokenizer is not None
        assert torch is not None

        speaker = self._parse_speaker_id(self.voice)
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

    @staticmethod
    def _get_mp3_duration(path: Path) -> float | None:
        """Return MP3 duration in seconds via ffprobe, or None on failure."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "quiet",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except Exception:
            pass
        return None

    @staticmethod
    def _validate_audio_duration(text: str, out_path: Path) -> None:
        """Raise RuntimeError if the output audio is too short for the input text.

        Protects against Edge TTS silently returning truncated audio under load.
        """
        if not settings.audio_validate_duration:
            return
        if len(text) < settings.audio_validation_min_chars:
            return

        duration = TTSEngine._get_mp3_duration(out_path)
        if duration is None:
            return  # ffprobe unavailable — skip validation

        expected = len(text) / settings.audio_expected_chars_per_sec
        ratio = duration / expected if expected > 0 else 0

        if ratio < settings.audio_min_duration_ratio:
            raise RuntimeError(
                f"Audio duration {duration:.1f}s is {ratio:.0%} of expected "
                f"{expected:.1f}s for {len(text)} chars — "
                f"output appears truncated (threshold: {settings.audio_min_duration_ratio:.0%})"
            )

    @staticmethod
    def _parse_speaker_id(value: str) -> int:
        normalized = (value or "").strip().lower()
        if normalized in {"1", "m", "male", "man", "м", "муж", "мужской"}:
            return 1
        return 0
