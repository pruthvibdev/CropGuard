"""
Schemas for the /weather endpoint.
"""

from pydantic import BaseModel, Field


class WeatherResponse(BaseModel):
    """Weather data for a specific region."""
    region: str
    temperature_c: float = Field(description="Temperature in Celsius")
    humidity_percent: float = Field(description="Relative humidity 0-100")
    precipitation_mm: float = Field(default=0.0, ge=0.0, description="Precipitation in millimetres")
    wind_speed_kmh: float = Field(default=0.0)
    description: str = Field(default="", description="Human-readable weather summary")
    disease_risk_note: str = Field(
        default="",
        description="Weather-based disease risk warning, e.g. 'High humidity favours blast'",
    )
