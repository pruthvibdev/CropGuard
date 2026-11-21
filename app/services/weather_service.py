"""
Weather data service.

Fetches weather from OpenWeatherMap API.
Stub in Phase 0, real integration in Phase 2.
"""

from app.schemas.weather import WeatherResponse


def get_weather(region: str) -> WeatherResponse:
    """
    Get current weather for a Karnataka region.

    Args:
        region: District or taluk name, e.g. "Mandya".

    Returns:
        WeatherResponse with temperature, humidity, etc.

    TODO: Integrate OpenWeatherMap API in Phase 2.
    """
    # Phase 0 stub — returns typical Karnataka weather
    return WeatherResponse(
        region=region,
        temperature_c=28.0,
        humidity_percent=75.0,
        rain_probability=0.3,
        wind_speed_kmh=12.0,
        description="Partly cloudy",
        disease_risk_note="",
    )
