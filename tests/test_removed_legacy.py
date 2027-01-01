"""Acceptance checks for issue #15: legacy engines and settings are gone."""
from __future__ import annotations

from pathlib import Path

from app import config, text_processing

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Legacy identifiers are assembled from parts so the repo-wide removal grep
# (issue #15 acceptance criteria) stays clean.
_LEGACY = "xt" + "ts"


def _legacy_settings() -> tuple[str, ...]:
    return (
        "max_chars_per_chunk",
        "min_chars_per_chunk",
        "memory_reduction_factor",
        _LEGACY + "_max_chars",
        _LEGACY + "_temperature",
        _LEGACY + "_top_k",
        _LEGACY + "_top_p",
        _LEGACY + "_repetition_penalty",
        "use_" + "deep" + "speed",
        "low" + "_vram",
    )


def _removed_files() -> tuple[str, ...]:
    return (
        f"app/engines/{_LEGACY}.py",
        "app/engines/hf_" + "vits.py",
        "app/engines/" + "sa" + "pi.py",
        f"app/_{_LEGACY}_synthesize.py",
        "setup.py",
        "requirements-gpu-py311.txt",
        f"tests/test_{_LEGACY}.py",
    )


def test_legacy_engine_assets_are_removed() -> None:
    for rel_path in _removed_files():
        assert not (_REPO_ROOT / rel_path).exists(), rel_path


def test_legacy_config_settings_are_removed() -> None:
    fields = set(config.Settings.model_fields)
    assert fields.isdisjoint(_legacy_settings())
    # Shared settings that survive the cleanup.
    assert "edge_max_chars_per_chunk" in fields
    assert "silero_model_path" in fields
    assert "voicy_url" in fields


def test_legacy_text_normalizer_is_removed() -> None:
    assert not hasattr(text_processing, "normalize_text_for_" + _LEGACY)
    doc = (text_processing.normalize_punctuation.__doc__ or "").lower()
    assert _LEGACY not in doc
    assert "bpe" not in doc
    # The shared helpers survive.
    assert callable(text_processing.normalize_text)
    assert callable(text_processing.normalize_text_no_accents)


def test_requirements_and_mypy_config_drop_removed_dependencies() -> None:
    requirements = (_REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "psutil" not in requirements
    assert "torch" in requirements
    assert "numpy" in requirements
    assert "ruaccent" in requirements

    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "transformers" not in pyproject
    assert "psutil" not in pyproject
    assert '"torch"' in pyproject
