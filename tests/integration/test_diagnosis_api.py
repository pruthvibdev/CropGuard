"""
Integration tests for the /diagnose endpoint.
"""

import io

import numpy as np
import pytest
from PIL import Image, ImageFilter


def _leaf_png() -> io.BytesIO:
    rng = np.random.default_rng(42)
    arr = np.full((224, 224, 3), [70, 62, 54], dtype=np.int16)
    yy, xx = np.ogrid[:224, :224]
    leaf = ((xx - 112) / 70.0) ** 2 + ((yy - 112) / 85.0) ** 2 <= 1.0
    arr[leaf] = np.array([50, 128, 42]) + rng.integers(-18, 19, size=(224, 224, 3))[leaf]
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.mark.integration
def test_diagnose_endpoint(client):
    """Test leaf diagnosis POST endpoint with file upload and verify SQLite storage."""
    from app.database import get_session_factory
    from app.models.diagnosis import DiagnosisRecord

    response = client.post(
        "/diagnose",
        files={"image": ("tomato_leaf.png", _leaf_png(), "image/png")},
        data={"crop": "tomato", "language": "en", "region": "Mandya"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "diagnosis" in data
    assert "risk_score" in data
    assert "advice" in data
    assert "is_uncertain" in data["diagnosis"]

    # Verify anonymous persistence in SQLite
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        rec = (
            db.query(DiagnosisRecord)
            .filter(DiagnosisRecord.crop == "tomato")
            .order_by(DiagnosisRecord.id.desc())
            .first()
        )
        assert rec is not None
        assert rec.region == "Mandya"
        assert rec.farmer_id is None  # Preserves farmer anonymity
        assert 0.0 <= rec.confidence <= 1.0


@pytest.mark.integration
def test_diagnose_rejects_a_file_that_is_not_an_image(client):
    """A non-image upload is HTTP 400 in every mode, never a scripted score."""
    response = client.post(
        "/diagnose",
        files={"image": ("notes.jpg", io.BytesIO(b"this is not an image"), "image/jpeg")},
        data={"crop": "tomato", "language": "en"},
    )
    assert response.status_code == 400
    assert "decode" in response.json()["detail"].lower()


@pytest.mark.integration
def test_diagnose_rejects_uploads_over_ten_megabytes(client):
    oversized = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
    response = client.post(
        "/diagnose",
        files={"image": ("huge.jpg", oversized, "image/jpeg")},
        data={"crop": "tomato", "language": "en"},
    )
    assert response.status_code == 413
    assert "10 MB" in response.json()["detail"]


@pytest.mark.integration
def test_diagnose_rejects_non_leaf_image_before_classification(client):
    """Non-leaf images must return invalid_image with no diagnosis prediction."""
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (255, 255, 255)).save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/diagnose",
        files={"image": ("blank.jpg", buf, "image/jpeg")},
        data={"crop": "tomato", "language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["validation_status"] == "invalid_image"
    assert "Invalid Image" in data["validation_message"]
    assert data["diagnosis"] is None
    assert data["advice"] == ""


@pytest.mark.integration
def test_diagnose_rejects_blurry_image_as_uncertain(client):
    """Extremely blurry leaf images must return uncertain_image with no diagnosis prediction."""
    img = Image.open(_leaf_png()).filter(ImageFilter.GaussianBlur(radius=14))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/diagnose",
        files={"image": ("blurry.jpg", buf, "image/jpeg")},
        data={"crop": "tomato", "language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["validation_status"] == "uncertain_image"
    assert "Unable to verify" in data["validation_message"]
    assert data["diagnosis"] is None
