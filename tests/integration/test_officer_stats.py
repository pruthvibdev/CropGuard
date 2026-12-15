"""Officer aggregate statistics computed in the database, not over 100 rows."""

import pytest

from app.database import get_session_factory
from app.models.diagnosis import DiagnosisRecord


def _auth_headers(client) -> dict:
    import os

    response = client.post(
        "/api/auth/officer-login",
        json={"officer_id": "KA_AGRI_TEST_01", "pin": os.environ["OFFICER_PIN"]},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def _add(crop, disease, uncertain, risk_level, region):
    with get_session_factory()() as db:
        db.add(
            DiagnosisRecord(
                image_path="leaf.jpg",
                crop=crop,
                disease_name=disease,
                confidence=0.9,
                is_healthy=False,
                is_uncertain=uncertain,
                risk_level=risk_level,
                risk_score=None if risk_level is None else 80.0,
                advice_text="advice",
                language="en",
                region=region,
            )
        )
        db.commit()


@pytest.mark.integration
def test_stats_requires_officer_token(client):
    assert client.get("/diagnose/stats").status_code == 401


@pytest.mark.integration
def test_stats_counts_uncertain_separately(client):
    headers = _auth_headers(client)
    before = client.get("/diagnose/stats", headers=headers).json()

    _add("tomato", "early_blight", False, "critical", "StatsTest")
    _add("tomato", "early_blight", False, "low", "StatsTest")
    _add("tomato", "unknown", True, None, "StatsTest")

    stats = client.get("/diagnose/stats", headers=headers).json()

    assert stats["total"] == before["total"] + 3
    assert stats["uncertain"] == before["uncertain"] + 1
    assert stats["high_risk"] == before["high_risk"] + 1
    # Two certain early-blight cases are added; the uncertain one is not a disease.
    assert stats["by_disease"].get("early_blight", 0) == before["by_disease"].get(
        "early_blight", 0
    ) + 2
    assert "unknown" not in stats["by_disease"]
    assert stats["by_district"].get("StatsTest", 0) == before["by_district"].get(
        "StatsTest", 0
    ) + 3
