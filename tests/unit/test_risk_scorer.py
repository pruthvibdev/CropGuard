"""
Unit tests for the risk score calculation module.
"""

import pytest

from risk.scorer import calculate_risk_score, get_risk_level


@pytest.mark.unit
def test_healthy_crop_risk_score():
    """Healthy crop should always yield minimal risk score."""
    score = calculate_risk_score(disease_confidence=0.0, humidity=90.0, temperature=28.0, is_healthy=True)
    assert score == 5.0
    assert get_risk_level(score) == "low"


@pytest.mark.unit
def test_diseased_high_humidity_risk_score():
    """High disease confidence and high humidity should push score to critical/high."""
    score = calculate_risk_score(disease_confidence=0.9, humidity=85.0, temperature=25.0, is_healthy=False)
    assert score >= 75.0
    assert get_risk_level(score) == "critical"
