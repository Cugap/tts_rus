"""Tests for ruaccent adapter compatibility in app/text_processing.py."""
from __future__ import annotations

import sys
import types

import app.text_processing as tp


def test_get_accentizer_supports_ruaccent_2x_wrapper(monkeypatch) -> None:
    """ruaccent 2.x returns a dispatcher wrapping the legacy engine.

    The dispatcher has no ``accent_model`` attribute; get_accentizer must
    accept it instead of crashing with AttributeError.
    """

    class FakeRUAccent:
        def load(self, **kwargs):
            return self

        def process_all(self, text: str) -> str:
            return f"<{text}>"

    fake_module = types.SimpleNamespace(RUAccent=FakeRUAccent)
    monkeypatch.setitem(sys.modules, "ruaccent", fake_module)
    monkeypatch.setattr(tp, "_accentizer", None)

    acc = tp.get_accentizer()

    assert isinstance(acc, FakeRUAccent)
    assert tp.normalize_text("привет") == "<привет>"


def test_get_accentizer_keeps_ruaccent_1x_patches(monkeypatch) -> None:
    """ruaccent 1.x exposes accent_model directly and still gets patched."""

    class FakeAccentModel:
        def put_accent(self, word: str) -> str:
            return word

    class FakeStressUsagePredictor:
        def predict_stress_usage(self, text: str):
            return None

    class FakeRUAccent:
        def __init__(self) -> None:
            self.accent_model = FakeAccentModel()
            self.stress_usage_predictor = FakeStressUsagePredictor()

        def load(self, **kwargs):
            return self

        def process_all(self, text: str) -> str:
            return text

    fake_module = types.SimpleNamespace(RUAccent=FakeRUAccent)
    monkeypatch.setitem(sys.modules, "ruaccent", fake_module)
    monkeypatch.setattr(tp, "_accentizer", None)

    acc = tp.get_accentizer()

    assert isinstance(acc, FakeRUAccent)
    assert acc.accent_model.put_accent.__name__ == "put_accent_patched"
    assert (
        acc.stress_usage_predictor.predict_stress_usage.__name__
        == "predict_stress_usage_patched"
    )


def test_get_accentizer_returns_false_when_ruaccent_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ruaccent", None)
    monkeypatch.setattr(tp, "_accentizer", None)

    assert tp.get_accentizer() is False
    assert tp.normalize_text("Привет.") == "Привет."
