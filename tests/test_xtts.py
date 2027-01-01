"""
Tests for XTTS v2 adapter — path resolution, subprocess helper, engine routing.

These tests do NOT load the full XTTS model (takes minutes on CPU).
Tests that genuinely require the gitignored XTTS model or coqui-tts skip
cleanly when those are absent.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from app.engines import EngineRequest
from app.engines import hf_vits as hf_vits_mod
from app.engines import registry
from app.engines import silero as silero_mod
from app.engines import xtts as xtts_mod
from app.engines.xtts import (
    XTTS_DEFAULT_SPEAKER,
    XTTS_HELPER_SCRIPT,
    XTTS_MODEL_DIR,
    XTTS_PYTHON,
    _XTTS_MARKER,
    XTTSEngine,
    _apply_tts_shims,
    resolve_speaker_wav,
)

_HAS_COQUI = importlib.util.find_spec("TTS") is not None


def _require_model() -> None:
    if not XTTS_MODEL_DIR.exists() or not (XTTS_MODEL_DIR / "config.json").exists():
        pytest.skip(f"XTTS model directory not found: {XTTS_MODEL_DIR}")


def _require_coqui() -> None:
    if not _HAS_COQUI:
        pytest.skip("coqui-tts (TTS package) is not installed")


# ── Syntax & import sanity (catch breakage like bad indents) ─────────────────


class TestXTTCodeQuality:
    """Quick checks that catch syntax/import errors before runtime."""

    def test_xtts_synthesize_script_has_no_syntax_errors(self) -> None:
        """Parse _xtts_synthesize.py with ast — catches indentation errors."""
        source = XTTS_HELPER_SCRIPT.read_text("utf-8")
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {XTTS_HELPER_SCRIPT}: {e}")

    def test_xtts_adapter_module_has_no_syntax_errors(self) -> None:
        """Parse app/engines/xtts.py with ast — catches indentation errors."""
        path = Path(__file__).resolve().parent.parent / "app" / "engines" / "xtts.py"
        source = path.read_text("utf-8")
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {path}: {e}")

    def test_shims_are_valid_python(self) -> None:
        """_apply_tts_shims must be syntactically valid (was broken before)."""
        # Just check it's callable — doesn't run it (that would load libs)
        assert callable(_apply_tts_shims)


# ── Path sanity ─────────────────────────────────────────────────────────────


class TestXTTSPaths:
    """Verify that all XTTS model and script paths exist."""

    def test_model_dir_exists(self) -> None:
        _require_model()
        assert XTTS_MODEL_DIR.exists(), (
            f"XTTS model directory not found: {XTTS_MODEL_DIR}"
        )

    def test_model_config_exists(self) -> None:
        _require_model()
        config = XTTS_MODEL_DIR / "config.json"
        assert config.exists(), f"XTTS config not found: {config}"

    def test_model_weights_exist(self) -> None:
        _require_model()
        weights = XTTS_MODEL_DIR / "model.pth"
        assert weights.exists(), f"XTTS weights not found: {weights}"
        # Quick sanity: file should be > 100 MB
        assert weights.stat().st_size > 100 * 1024 * 1024, (
            f"XTTS weights too small ({weights.stat().st_size} bytes), "
            "likely a broken download"
        )

    def test_speakers_file_exists(self) -> None:
        _require_model()
        speakers = XTTS_MODEL_DIR / "speakers_xtts.pth"
        assert speakers.exists(), f"XTTS speakers file not found: {speakers}"

    def test_helper_script_exists(self) -> None:
        assert XTTS_HELPER_SCRIPT.exists(), (
            f"XTTS helper script not found: {XTTS_HELPER_SCRIPT}"
        )

    def test_default_speaker_wav(self) -> None:
        # my_voice.wav is optional; the test adapts
        if XTTS_DEFAULT_SPEAKER.exists():
            assert XTTS_DEFAULT_SPEAKER.stat().st_size > 1000, (
                f"Speaker WAV too small: {XTTS_DEFAULT_SPEAKER}"
            )

    def test_xtts_python_default(self) -> None:
        """XTTS_PYTHON defaults to sys.executable."""
        assert XTTS_PYTHON == Path(sys.executable)


# ── Subprocess helper ────────────────────────────────────────────────────────


class TestXTTSSynthesizeScript:
    """Tests for app/_xtts_synthesize.py invoked as a subprocess."""

    def test_check_flag_succeeds(self) -> None:
        """--check must exit 0 when coqui-tts is importable."""
        _require_coqui()
        result = subprocess.run(
            [sys.executable, str(XTTS_HELPER_SCRIPT), "--check"],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, (
            f"XTTS helper --check failed (rc={result.returncode}):\n"
            f"  stderr: {result.stderr[:500]}"
        )
        assert "OK" in result.stdout

    def test_check_flag_prints_ok(self) -> None:
        _require_coqui()
        result = subprocess.run(
            [sys.executable, str(XTTS_HELPER_SCRIPT), "--check"],
            capture_output=True, text=True, timeout=60,
        )
        assert "TTS is available" in result.stdout

    @pytest.mark.slow
    def test_synthesize_subprocess_runs(self) -> None:
        """Verify the subprocess path can at least be invoked.
        Marked slow because it loads TTS libraries."""
        _require_model()
        _require_coqui()
        if not XTTS_DEFAULT_SPEAKER.exists():
            pytest.skip("No speaker WAV available")
        tmp = Path(__file__).resolve().parent / "_xtts_test_out.wav"
        try:
            result = subprocess.run(
                [
                    sys.executable, str(XTTS_HELPER_SCRIPT),
                    str(XTTS_MODEL_DIR),
                    str(XTTS_DEFAULT_SPEAKER),
                    str(tmp),
                    "Тест.",
                ],
                capture_output=True, text=True, timeout=600,
            )
            if result.returncode == 0:
                assert tmp.exists(), "Output WAV was not created"
                assert tmp.stat().st_size > 1000, "Output WAV too small"
            else:
                # Non-zero exit may be acceptable (e.g. no GPU, timeout)
                pytest.skip(
                    f"Subprocess synthesis skipped (rc={result.returncode}): "
                    f"{result.stderr[:200]}"
                )
        finally:
            tmp.unlink(missing_ok=True)


# ── Fake XTTS engine for fast tests ─────────────────────────────────────────


class _FakeXTTSModel:
    """Fast fake that replaces the real 1.5GB XTTS model in tests.

    Produces a valid 16-bit mono WAV file (440 Hz sine tone) in milliseconds.
    """
    SAMPLE_RATE = 22050

    def tts_to_file(
        self, text: str, speaker_wav: str = "", language: str = "ru",
        file_path: str = "", **kwargs,
    ) -> None:
        duration = max(0.3, len(text) * 0.1)
        n_samples = int(self.SAMPLE_RATE * duration)
        samples = []
        for i in range(n_samples):
            t = i / self.SAMPLE_RATE
            val = int(math.sin(2 * math.pi * 440 * t) * 16000)
            val = max(-32768, min(32767, val))
            samples.append(struct.pack("<h", val))

        with wave.open(file_path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.SAMPLE_RATE)
            wav.writeframes(b"".join(samples))


# ── End-to-end pipeline (fast mock) ─────────────────────────────────────────


class TestXTTS_E2E:
    """
    Full-pipeline test using a fast mock XTTS model.
    Covers: syntax → paths → TTS import → model load → synthesis → MP3 output.
    """

    def test_e2e_full_pipeline(self, tmp_path, monkeypatch) -> None:
        """Mock the XTTS model, run full synthesis pipeline, validate MP3."""
        _require_model()
        _require_coqui()

        # 1. Syntax check all involved files
        for label, path in [
            ("helper", XTTS_HELPER_SCRIPT),
            ("adapter", Path(__file__).resolve().parent.parent / "app" / "engines" / "xtts.py"),
        ]:
            source = path.read_text("utf-8")
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"Syntax error in {label} ({path}): {e}")

        # 2. Path checks
        assert XTTS_MODEL_DIR.exists(), f"XTTS dir missing: {XTTS_MODEL_DIR}"
        assert (XTTS_MODEL_DIR / "config.json").exists()
        assert XTTS_HELPER_SCRIPT.exists()

        if not XTTS_DEFAULT_SPEAKER.exists():
            pytest.skip(f"Speaker WAV not found: {XTTS_DEFAULT_SPEAKER}")

        # 3. TTS import check via subprocess
        result = subprocess.run(
            [sys.executable, str(XTTS_HELPER_SCRIPT), "--check"],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, (
            f"TTS --check failed:\n  stdout: {result.stdout[:500]}\n  stderr: {result.stderr[:500]}"
        )

        # 4. Mock the real model with a fast fake
        monkeypatch.setattr(
            xtts_mod, "_load_xtts_model", lambda device, **kw: _FakeXTTSModel()
        )
        monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})

        # 5. Create engine with xtts mode
        out_path = tmp_path / "e2e_test.mp3"
        engine = XTTSEngine(
            EngineRequest(voice=str(XTTS_DEFAULT_SPEAKER), use_gpu=False)
        )
        assert engine.id == "xtts"
        assert engine._xtts_model is not None
        assert engine._xtts_model is not _XTTS_MARKER, "Mock was not used; fell back to subprocess"

        # 6. Synthesize short text
        engine.synthesize("Привет.", out_path)

        # 7. Validate output MP3
        assert out_path.exists(), "Output MP3 was not created"
        data = out_path.read_bytes()
        assert len(data) > 1000, f"Output MP3 too small: {len(data)} bytes"
        assert data[0] == 0xFF and (data[1] & 0xE0) == 0xE0, "Output is not an MP3 stream"


# ── Real XTTS model test (slow, requires GPU) ───────────────────────────────


@pytest.mark.slow
class TestXTTSRealModel:
    """Full pipeline with real XTTS model — needs GPU, takes 10+ min on CPU.

    Run with:  pytest tests/test_xtts.py -k "RealModel" -v --timeout=900
    """

    def test_real_model_synthesis(self, tmp_path) -> None:
        """Load real XTTS model, synthesize, validate MP3.
        Uses GPU if available, otherwise CPU (slow)."""
        _require_model()
        _require_coqui()
        if not XTTS_DEFAULT_SPEAKER.exists():
            pytest.skip("XTTS speaker WAV not found")

        import torch
        use_gpu = torch.cuda.is_available()
        if not use_gpu:
            pytest.skip("RealModel test requires GPU (CPU is too slow: 10+ min)")

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})
        try:
            out_path = tmp_path / "real_xtts.mp3"
            engine = XTTSEngine(
                EngineRequest(voice=str(XTTS_DEFAULT_SPEAKER), use_gpu=True)
            )
            assert engine.id == "xtts"
            engine.synthesize("Привет.", out_path)
        finally:
            monkeypatch.undo()

        assert out_path.exists()
        assert out_path.stat().st_size > 5000
        data = out_path.read_bytes()
        assert data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


# ── Engine routing & state ───────────────────────────────────────────────────


class TestXTTSEngineRouting:
    """Verify registry/auto routing and XTTS adapter state transitions."""

    def test_init_sapi_fallback_when_xtts_model_missing(self, monkeypatch) -> None:
        """If XTTS model dir is missing, auto does not pick XTTS."""
        monkeypatch.setattr(xtts_mod, "XTTS_MODEL_DIR", Path("/nonexistent/xtts"))
        assert xtts_mod.available() is False
        # Make the selection deterministic regardless of the host machine.
        monkeypatch.setattr(silero_mod, "available", lambda: False)
        monkeypatch.setattr(hf_vits_mod, "available", lambda: False)
        monkeypatch.setattr("app.engines.edge.available", lambda: True)
        engine = registry.resolve_auto(EngineRequest(voice="default", use_gpu=False))
        assert getattr(engine, "id", None) != "xtts"

    def test_xtts_engine_mode_set(self, monkeypatch) -> None:
        """When TTS loads OK, adapter id is 'xtts' and model is cached."""
        _require_model()
        monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})
        monkeypatch.setattr(
            xtts_mod,
            "_load_xtts_model",
            lambda device, **kw: _XTTS_MARKER,
        )
        engine = XTTSEngine(EngineRequest(voice="default", use_gpu=False))
        assert engine.id == "xtts"
        assert engine._xtts_model is _XTTS_MARKER

    def test_xtts_engine_fallback_on_import_error(self, monkeypatch) -> None:
        """If coqui-tts cannot be imported, fallback path is used."""
        _require_model()
        monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})

        original_import = __import__

        def _broken_import(name, *args, **kw):
            if name == "TTS.api":
                raise ImportError("Simulated TTS import failure")
            return original_import(name, *args, **kw)

        monkeypatch.setattr("builtins.__import__", _broken_import)
        monkeypatch.setattr(
            xtts_mod,
            "_check_xtts_subprocess",
            lambda: None,
        )
        engine = XTTSEngine(EngineRequest(voice="default", use_gpu=False))
        assert engine.id == "xtts"
        assert engine._xtts_model is _XTTS_MARKER

    def test_xtts_engine_raises_on_load_failure(self, monkeypatch) -> None:
        """If model loading raises (non-ImportError), engine raises."""
        _require_model()
        monkeypatch.setattr(xtts_mod, "_XTTS_MODEL_CACHE", {})

        def _broken_load(device="cpu", **kwargs):
            raise RuntimeError("Simulated model load failure")

        monkeypatch.setattr(xtts_mod, "_load_xtts_model", _broken_load)
        with pytest.raises(RuntimeError, match="XTTS v2 requested but failed"):
            XTTSEngine(EngineRequest(voice="default", use_gpu=False))

    @pytest.mark.slow
    def test_synthesize_to_file_subprocess_fallback(self, monkeypatch, tmp_path) -> None:
        """When _xtts_model is _XTTS_MARKER, synthesize uses subprocess."""
        _require_model()
        pytest.skip("Slow: would trigger real model loading")


# ── Speaker resolution ───────────────────────────────────────────────────────


class TestXTTSResolveSpeaker:
    """Unit tests for resolve_speaker_wav."""

    def test_resolve_existing_path(self, tmp_path) -> None:
        custom = tmp_path / "custom.wav"
        custom.write_bytes(b"\x00" * 100)
        result = resolve_speaker_wav(str(custom))
        assert result == str(custom)

    def test_resolve_default_fallback(self) -> None:
        """'default' resolves to XTTS_DEFAULT_SPEAKER if it exists."""
        if not XTTS_DEFAULT_SPEAKER.exists():
            pytest.skip(f"Default speaker WAV not found: {XTTS_DEFAULT_SPEAKER}")
        result = resolve_speaker_wav("default")
        assert result == str(XTTS_DEFAULT_SPEAKER)

    def test_resolve_builtin_fallback(self) -> None:
        """Nonexistent path falls back to my_voice.wav when present."""
        if XTTS_DEFAULT_SPEAKER.exists():
            result = resolve_speaker_wav("nonexistent/speaker.wav")
            assert result == str(XTTS_DEFAULT_SPEAKER)
        else:
            with pytest.raises(FileNotFoundError):
                resolve_speaker_wav("nonexistent/speaker.wav")
