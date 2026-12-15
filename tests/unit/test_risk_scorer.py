"""
Unit tests for the risk score calculation module.

The score describes *weather* risk only: model confidence is deliberately not
part of it, and a score is only produced when a sourced agronomy rule exists.
"""

import pytest

from risk.scorer import calculate_risk_score, get_risk_level


@pytest.mark.unit
def test_healthy_crop_has_no_weather_risk_score():
    """A healthy leaf is not a disease-risk question."""
    score, notes = calculate_risk_score(humidity=90.0, temperature=28.0, is_healthy=True)
    assert score is None
    assert get_risk_level(score) is None
    assert notes


@pytest.mark.unit
def test_uncertain_diagnosis_has_no_weather_risk_score():
    score, notes = calculate_risk_score(
        humidity=90.0, temperature=28.0, is_uncertain=True
    )
    assert score is None
    assert notes


@pytest.mark.unit
def test_missing_weather_returns_none_with_a_note():
    score, notes = calculate_risk_score(
        humidity=None,
        temperature=None,
        crop="tomato",
        disease_name="early_blight",
    )
    assert score is None
    assert any("weather" in note.lower() for note in notes)


@pytest.mark.unit
def test_disease_without_a_sourced_rule_returns_none():
    score, notes = calculate_risk_score(
        humidity=90.0,
        temperature=28.0,
        crop="tomato",
        disease_name="septoria_leaf_spot",
    )
    assert score is None
    assert any("rule" in note.lower() for note in notes)


@pytest.mark.unit
def test_unverified_risk_parameter_marked_todo():
    """Unverified disease parameter in config must be marked TODO_VERIFY and excluded."""
    score, notes = calculate_risk_score(
        humidity=95.0,
        temperature=22.0,
        is_healthy=False,
        crop="tomato",
        disease_name="leaf_mold",
    )
    assert score is None
    assert any("TODO_VERIFY" in note for note in notes)


@pytest.mark.unit
def test_sourced_rule_scores_weather_only():
    """Tomato early blight at 85% RH / 25 C hits both sourced rules."""
    score, notes = calculate_risk_score(
        humidity=85.0,
        temperature=25.0,
        crop="tomato",
        disease_name="early_blight",
    )
    assert score == 100.0
    assert get_risk_level(score) == "critical"
    assert notes == []


@pytest.mark.unit
def test_humidity_and_temperature_weights_are_60_40():
    """Sourced rules scale the old 30:20 ratio to 60:40."""
    # 70% RH is inside the "critical - 15" band; 25 C is inside the range.
    score, _ = calculate_risk_score(
        humidity=70.0,
        temperature=25.0,
        crop="tomato",
        disease_name="early_blight",
    )
    assert score == 70.0

    # Temperature outside the optimal range contributes nothing.
    score, _ = calculate_risk_score(
        humidity=85.0,
        temperature=40.0,
        crop="tomato",
        disease_name="early_blight",
    )
    assert score == 60.0


@pytest.mark.unit
def test_conflicting_weather_gives_zero_but_still_a_score():
    score, notes = calculate_risk_score(
        humidity=30.0,
        temperature=2.0,
        crop="tomato",
        disease_name="early_blight",
    )
    assert score == 0.0
    assert get_risk_level(score) == "low"
    assert notes == []


@pytest.mark.unit
def test_model_confidence_is_not_part_of_the_score():
    """The signature no longer accepts a confidence; weather alone decides."""
    import inspect

    parameters = inspect.signature(calculate_risk_score).parameters
    assert "disease_confidence" not in parameters
