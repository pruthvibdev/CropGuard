"""
Schemas for the /diagnose endpoint.

Separates request and response models per FastAPI best practices.
"""

from pydantic import BaseModel, Field


class DiagnosisRequest(BaseModel):
    """Metadata sent alongside the uploaded leaf image."""
    crop: str = Field(default="ragi", description="Crop type: ragi, tomato, etc.")
    language: str = Field(default="en", description="Response language: en, kn, hi")
    region: str | None = Field(default=None, description="Farmer's region for weather context")


class DiagnosisResult(BaseModel):
    """The ML model's prediction for a leaf image."""
    disease_name: str | None = Field(default=None, description="Detected disease name")
    pest_name: str | None = Field(default=None, description="Detected pest name")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Model confidence 0-1")
    is_healthy: bool = Field(default=False, description="True if no disease detected")


class DiagnosisResponse(BaseModel):
    """Full response from POST /diagnose."""
    diagnosis: DiagnosisResult
    risk_score: float | None = Field(default=None, description="Combined risk score 0-100")
    risk_level: str | None = Field(default=None, description="low, medium, high, critical")
    advice: str = Field(default="", description="Treatment/prevention advice")
    language: str = Field(default="en")
