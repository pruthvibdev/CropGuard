"""
Integration tests for the /diagnose endpoint.
"""

import io

import pytest
from PIL import Image


def _leaf_png() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 110, 50)).save(buf, format="PNG")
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
