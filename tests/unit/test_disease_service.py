"""
Unit tests for the disease prediction service.
"""

import pytest
from PIL import Image

import app.services.disease_service as ds


def _png_bytes(size=(32, 32), color=(20, 120, 40)) -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def live_mode(monkeypatch):
    """Deterministic stand-in for a loaded model: no torch, fixed frame."""
    monkeypatch.setattr(ds, "load_model_and_calibration", lambda: None)
    monkeypatch.setattr(ds, "_LOADED_MODEL", None)
    monkeypatch.setattr(ds, "_LOADED_CLASSES", list(ds.FALLBACK_CLASSES))
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", 1.0)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.65)


@pytest.mark.unit
def test_predict_disease_basic(live_mode):
    """Verify prediction output structure."""
    result = ds.predict_disease(_png_bytes(), crop="tomato")
    # Without weights (demo mode) the honest answer is an abstention.
    assert result.demo_mode is True
    assert result.is_uncertain is True
    assert len(result.top_3) <= 3


@pytest.mark.unit
def test_predict_disease_crop_masking():
    """Verify that top-3 predictions never leak another crop's classes."""
    import numpy as np

    classes = list(ds.FALLBACK_CLASSES)
    logits = np.zeros(len(classes), dtype=np.float32)
    for idx, name in enumerate(classes):
        if name.startswith("potato__"):
            logits[idx] = 3.0

    masked = ds.mask_logits_for_crop(logits, "potato", classes)
    probs = ds.softmax_with_temperature(masked, 1.0)
    for idx, name in enumerate(classes):
        if not name.startswith("potato__"):
            assert probs[idx] < 1e-6, f"Non-potato class leaked: {name}"


@pytest.mark.unit
def test_live_path_abstains_below_threshold(monkeypatch):
    """Verify is_uncertain=True when a live prediction falls below the threshold."""
    torch = pytest.importorskip("torch")
    classes = list(ds.FALLBACK_CLASSES)
    healthy_idx = classes.index("tomato__healthy")

    class FixedModel:
        def __call__(self, tensor):
            logits = torch.full((1, len(classes)), 0.0)
            logits[0, healthy_idx] = 4.0
            return logits

    monkeypatch.setattr(ds, "load_model_and_calibration", lambda: None)
    monkeypatch.setattr(ds, "_LOADED_MODEL", FixedModel())
    monkeypatch.setattr(ds, "_LOADED_CLASSES", classes)
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", 5.0)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.9)

    result = ds.predict_disease(_png_bytes(), crop="tomato")

    assert result.demo_mode is False
    assert result.confidence < 0.9
    assert result.is_uncertain is True
