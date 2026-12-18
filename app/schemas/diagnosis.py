"""
Schemas for the /diagnose endpoint.

Separates request and response models per FastAPI best practices.
"""

from pydantic import BaseModel, Field


class DiagnosisRequest(BaseModel):
    """Metadata sent alongside the uploaded leaf image."""
    crop: str = Field(
        default="tomato",
        description="Crop supported by the loaded model (see /model/info)",
    )
    language: str = Field(default="en", description="Response language: en, kn, hi")
    region: str | None = Field(default=None, description="Farmer's region for weather context")


class DiagnosisResult(BaseModel):
    """The ML model's prediction for a leaf image."""
    disease_name: str | None = Field(default=None, description="Detected disease name")
    pest_name: str | None = Field(default=None, description="Detected pest name")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Model confidence 0-1")
    is_healthy: bool = Field(default=False, description="True if no disease detected")
    is_uncertain: bool = Field(default=False, description="True if top prediction is below abstain threshold")
    top_3: list[dict] = Field(default_factory=list, description="Top-3 predictions with calibrated probabilities")
    demo_mode: bool = Field(
        default=False,
        description="True when the result is scripted because trained model weights are unavailable",
    )


class DiagnosisResponse(BaseModel):
    """Full response from POST /diagnose."""
    validation_status: str = Field(
        default="valid_leaf",
        description="Leaf validation status: valid_leaf, invalid_image, or uncertain_image",
    )
    validation_message: str = Field(
        default="",
        description="Validation message when the uploaded image is rejected",
    )
    diagnosis: DiagnosisResult | None = Field(
        default=None,
        description="ML model prediction (omitted when leaf validation fails)",
    )
    risk_score: float | None = Field(default=None, description="Weather-only risk score 0-100")
    risk_level: str | None = Field(default=None, description="low, medium, high, critical")
    advice: str = Field(default="", description="Treatment/prevention advice")
    language: str = Field(default="en")
    unverified_notes: list[str] = Field(default_factory=list, description="Notice for any unverified agronomy data")
