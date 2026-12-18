"""Safety behaviour of POST /diagnose for items 9 and 11.

The model is monkeypatched out: what is asserted here is the advice gate
(target_met) and the refusal to invent weather.
"""

import io

import numpy as np
import pytest
from PIL import Image

import app.routers.diagnosis as diagnosis_router
from app.schemas.diagnosis import DiagnosisResult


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


def _diseased_result() -> DiagnosisResult:
    return DiagnosisResult(
        disease_name="early_blight",
        confidence=0.93,
        is_healthy=False,
        is_uncertain=False,
        top_3=[{"condition": "early_blight", "class": "tomato__early_blight", "confidence": 0.93}],
    )


@pytest.fixture
def diseased(monkeypatch):
    ws = type("W", (), {"humidity_percent": 82.0, "temperature_c": 27.5})()
    monkeypatch.setattr(diagnosis_router, "predict_disease", lambda *a, **k: _diseased_result())
    monkeypatch.setattr(diagnosis_router, "get_weather", lambda region: ws)


@pytest.mark.integration
def test_unmet_target_withholds_chemical_advice(client, diseased, monkeypatch):
    monkeypatch.setattr(diagnosis_router, "crop_target_met", lambda crop: False)

    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _leaf_png(), "image/png")},
        data={"crop": "tomato", "language": "en", "region": "Mandya"},
    )

    assert response.status_code == 200
    advice = response.json()["advice"]
    assert "early blight" in advice.lower()
    assert "mancozeb" not in advice.lower()
    assert "agricultural officer" in advice.lower()


@pytest.mark.integration
def test_met_target_returns_the_advice_entry(client, diseased, monkeypatch, tmp_path):
    monkeypatch.setattr(diagnosis_router, "crop_target_met", lambda crop: True)

    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _leaf_png(), "image/png")},
        data={"crop": "tomato", "language": "en", "region": "Mandya"},
    )

    assert response.status_code == 200
    assert "mancozeb" in response.json()["advice"].lower()


@pytest.mark.integration
def test_weather_failure_leaves_risk_null(client, diseased, monkeypatch):
    def fail(region):
        raise ConnectionError("DNS resolution failed")

    monkeypatch.setattr(diagnosis_router, "crop_target_met", lambda crop: True)
    monkeypatch.setattr(diagnosis_router, "get_weather", fail)

    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _leaf_png(), "image/png")},
        data={"crop": "tomato", "language": "en", "region": "Mandya"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["risk_score"] is None
    assert payload["risk_level"] is None
    assert payload["unverified_notes"], "the missing weather must be explained"

    from app.database import get_session_factory
    from app.models.diagnosis import DiagnosisRecord

    with get_session_factory()() as db:
        record = db.query(DiagnosisRecord).order_by(DiagnosisRecord.id.desc()).first()
        assert record.risk_score is None
        assert record.risk_level is None


@pytest.mark.integration
def test_no_region_means_no_invented_weather(client, diseased, monkeypatch):
    monkeypatch.setattr(diagnosis_router, "crop_target_met", lambda crop: True)

    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _leaf_png(), "image/png")},
        data={"crop": "tomato", "language": "en"},
    )

    assert response.status_code == 200
    assert response.json()["risk_score"] is None
