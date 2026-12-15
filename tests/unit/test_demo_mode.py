"""Demo-mode behaviour for uploads with no trained weights (audit items 1-2).

The bundled demo images must still return their scripted result; every other
upload must abstain instead of being scored with made-up logits.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app.services.disease_service as ds

DEMO_DIR = Path("data/demo_images")
DEMO_IMAGES = [
    "demo_early_blight_tomato.jpg",
    "demo_healthy_tomato.jpg",
    "demo_ambiguous_abstain.jpg",
]


@pytest.fixture
def demo_mode(monkeypatch):
    """Force the service into its no-weights branch, regardless of runs/exp1."""
    monkeypatch.setattr(ds, "load_model_and_calibration", lambda: None)
    monkeypatch.setattr(ds, "_LOADED_MODEL", None)
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", 1.866)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.65)
    monkeypatch.setattr(ds, "_LOADED_RUN", "exp1")
    monkeypatch.setattr(ds, "_LOADED_CLASSES", list(ds.FALLBACK_CLASSES))


def gradient_image(size: int = 64) -> bytes:
    """A valid image that is not one of the bundled demo images."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            arr[y, x] = ((x * 4) % 256, (y * 4) % 256, ((x + y) * 2) % 256)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize("name", DEMO_IMAGES)
def test_bundled_demo_images_return_scripted_tomato_result(demo_mode, name):
    data = (DEMO_DIR / name).read_bytes()
    result = ds.predict_disease(data, crop="tomato")

    spec = ds.DEMO_RESULTS[name]
    assert result.demo_mode is True
    assert result.confidence == pytest.approx(spec["confidence"])
    assert result.is_uncertain is spec["is_uncertain"]
    assert result.is_healthy is spec["is_healthy"]


@pytest.mark.unit
def test_demo_image_is_not_served_for_another_crop(demo_mode):
    data = (DEMO_DIR / "demo_early_blight_tomato.jpg").read_bytes()
    result = ds.predict_disease(data, crop="potato")

    assert result.demo_mode is True
    assert result.is_uncertain is True
    assert result.disease_name is None


@pytest.mark.unit
@pytest.mark.parametrize("crop", ["tomato", "potato", "pepper"])
def test_non_demo_upload_without_weights_abstains(demo_mode, crop):
    data = gradient_image()
    assert ds._match_demo_case(data) is None, "test image unexpectedly matches a demo fixture"

    result = ds.predict_disease(data, crop=crop)

    assert result.demo_mode is True
    assert result.is_uncertain is True
    assert result.is_healthy is False
    assert result.disease_name is None
    assert result.confidence == 0.0
    assert result.top_3 == []


@pytest.mark.unit
def test_non_image_is_rejected_before_the_demo_branch(demo_mode):
    with pytest.raises(ds.InvalidImageError):
        ds.predict_disease(b"not an image", crop="tomato")
