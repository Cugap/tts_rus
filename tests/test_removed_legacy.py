"""Acceptance checks for issue #15: legacy engines and settings are gone."""
from __future__ import annotations

from pathlib import Path

from app import config, text_processing
from conftest import LEGACY_ENGINE_A, LEGACY_REMOVED_FILES, LEGACY_SETTINGS

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_legacy_engine_assets_are_removed() -> None:
    for rel_path in LEGACY_REMOVED_FILES:
        assert not (_REPO_ROOT / rel_path).exists(), rel_path


def test_legacy_config_settings_are_removed() -> None:
    fields = set(config.Settings.model_fields)
    assert fields.isdisjoint(LEGACY_SETTINGS)
    # Shared settings that survive the cleanup.
    assert "edge_max_chars_per_chunk" in fields
    assert "silero_model_path" in fields
    assert "voicy_url" in fields


def test_legacy_text_normalizer_is_removed() -> None:
    assert not hasattr(text_processing, "normalize_text_for_" + LEGACY_ENGINE_A)
    doc = (text_processing.normalize_punctuation.__doc__ or "").lower()
    assert LEGACY_ENGINE_A not in doc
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
