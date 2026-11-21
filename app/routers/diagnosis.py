"""
Diagnosis endpoints for disease and pest detection.
"""

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.diagnosis import DiagnosisResponse
from app.services.advice_service import get_advice
from app.services.disease_service import predict_disease
from app.services.pest_service import identify_pest
from app.services.translate_service import translate

router = APIRouter(prefix="/diagnose", tags=["Diagnosis"])


@router.post("", response_model=DiagnosisResponse)
async def diagnose_leaf(
    image: UploadFile = File(..., description="Leaf image file"),
    crop: str = Form(default="ragi"),
    language: str = Form(default="en"),
    region: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    """
    Upload a leaf photo to diagnose disease or pest issues.
    Returns prediction, risk score, and management advice.
    """
    image_bytes = await image.read()
    diagnosis_result = predict_disease(image_bytes, crop=crop)

    # If disease detected, check for pest or advice
    if not diagnosis_result.is_healthy and diagnosis_result.disease_name:
        advice_res = get_advice(
            disease_name=diagnosis_result.disease_name,
            crop=crop,
            language=language,
        )
        advice_text = advice_res.treatment
        risk_score = 75.0
        risk_level = "high"
    else:
        advice_text = "Crop appears healthy. Continue regular monitoring."
        risk_score = 10.0
        risk_level = "low"

    advice_text = translate(advice_text, target_language=language)

    return DiagnosisResponse(
        diagnosis=diagnosis_result,
        risk_score=risk_score,
        risk_level=risk_level,
        advice=advice_text,
        language=language,
    )
