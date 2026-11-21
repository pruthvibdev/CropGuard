"""
Risk assessment engine for CropGuard.
Calculates risk scores based on disease confidence and environmental factors.
"""


def calculate_risk_score(
    disease_confidence: float,
    humidity: float,
    temperature: float,
    is_healthy: bool = False,
) -> float:
    """
    Calculate an environmental risk score (0 - 100).

    High humidity (>80%) and temperatures between 20-30°C favor fungal blast.
    """
    if is_healthy:
        return 5.0

    base_risk = disease_confidence * 50.0  # Up to 50 from prediction confidence

    weather_factor = 0.0
    if humidity > 80:
        weather_factor += 30.0
    elif humidity > 60:
        weather_factor += 15.0

    if 20 <= temperature <= 32:
        weather_factor += 20.0

    total_risk = min(100.0, base_risk + weather_factor)
    return round(total_risk, 2)


def get_risk_level(risk_score: float) -> str:
    """Classify risk score into categorical levels."""
    if risk_score >= 75.0:
        return "critical"
    if risk_score >= 50.0:
        return "high"
    if risk_score >= 25.0:
        return "medium"
    return "low"
