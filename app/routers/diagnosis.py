"""
Diagnosis endpoints for disease and pest detection.
"""

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.diagnosis import DiagnosisRecord
from app.routers.auth import require_officer
from app.schemas.diagnosis import DiagnosisResponse
from app.services.advice_service import NO_KANNADA_NOTICE, get_advice
from app.services.disease_service import (
    CalibrationUnavailableError,
    InvalidImageError,
    UnsupportedCropError,
    crop_target_met,
    predict_disease,
    supported_crops,
)
from app.services.leaf_validator import validate_leaf_image
from app.services.weather_service import get_weather
from risk.scorer import calculate_risk_score, get_risk_level

logger = logging.getLogger("CropGuard.Diagnosis")

router = APIRouter(prefix="/diagnose", tags=["Diagnosis"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post("", response_model=DiagnosisResponse)
def diagnose_leaf(
    image: UploadFile = File(..., description="Leaf image file"),
    crop: str = Form(default="tomato"),
    language: str = Form(default="en"),
    region: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    """
    Upload a leaf photo to diagnose disease or pest issues.
    Stores record anonymously in SQLite (crop, disease, confidence, district, uncertain flag, timestamp).
    """
    image_bytes = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    supported = supported_crops()
    if crop.lower().strip() not in supported:
        raise HTTPException(
            status_code=400,
            detail=str(UnsupportedCropError(crop, supported)),
        )

    validation = validate_leaf_image(image_bytes)
    if validation.reason in ("unreadable_image", "empty_bytes"):
        raise HTTPException(
            status_code=400,
            detail="Could not decode uploaded image file.",
        )
    if validation.status != "valid_leaf":
        return DiagnosisResponse(
            validation_status=validation.status,
            validation_message=validation.message,
            diagnosis=None,
            risk_score=None,
            risk_level=None,
            advice="",
            language=language,
            unverified_notes=[],
        )

    try:
        diagnosis_result = predict_disease(image_bytes, crop=crop)
    except (UnsupportedCropError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CalibrationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # 1. Fetch weather context if a region is given. No invented defaults: if
    #    the district is unknown or Open-Meteo fails, the risk score stays None.
    humidity = None
    temperature = None
    if region:
        try:
            w_res = get_weather(region)
            humidity = w_res.humidity_percent
            temperature = w_res.temperature_c
        except Exception as exc:
            logger.warning("Weather unavailable for %s: %s", region, exc)

    # 2. Weather-only risk score with source validation (None when it cannot be
    #    justified — the model confidence is reported separately).
    risk_score, unverified_notes = calculate_risk_score(
        humidity=humidity,
        temperature=temperature,
        is_healthy=diagnosis_result.is_healthy,
        is_uncertain=diagnosis_result.is_uncertain,
        crop=crop,
        disease_name=diagnosis_result.disease_name,
    )
    risk_lvl = get_risk_level(risk_score)

    # 3. Formulate treatment or uncertain guidance
    if diagnosis_result.is_uncertain:
        if language == "kn":
            advice_text = "ರೋಗವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ (ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ). ದಯವಿಟ್ಟು ನಿಮ್ಮ ಸಮೀಪದ ರೈತ ಸಂಪರ್ಕ ಕೇಂದ್ರವನ್ನು ಸಂಪರ್ಕಿಸಿ."
        else:
            advice_text = "Prediction confidence is below safety threshold. Please consult your local Raitha Samparka Kendra."
    elif diagnosis_result.is_healthy:
        if language == "kn":
            advice_text = "ನಿಮ್ಮ ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ! ಸಾಮಾನ್ಯ ಆರೈಕೆಯನ್ನು ಮುಂದುವರಿಸಿ."
        else:
            advice_text = "Crop appears healthy. Continue regular field monitoring."
    elif crop_target_met(crop):
        advice_res = get_advice(
            disease_name=diagnosis_result.disease_name or "",
            crop=crop,
            language=language,
        )
        advice_text = advice_res.treatment
    else:
        # The evaluation did not reach its accuracy target for this crop, so no
        # chemical name or dosage is returned — not even for scripted demo
        # results. The likely disease and a referral are still useful.
        disease_label = (diagnosis_result.disease_name or "uncertain condition").replace("_", " ").title()
        advice_text = (
            f"Possible {disease_label}. Model accuracy for {crop} has not reached the "
            "safety target, so no chemical treatment or dosage is shown. Please confirm "
            "with your local agricultural officer (Raitha Samparka Kendra)."
        )
        if language == "kn":
            advice_text += NO_KANNADA_NOTICE

    # 4. Anonymously persist in SQLite database (NO user identity, NO GPS)
    district_clean = region.strip() if region else None
    record = DiagnosisRecord(
        # Uploaded images are intentionally not persisted (farmer anonymity);
        # only the original filename is kept as a non-identifying reference.
        image_path=image.filename or "leaf.jpg",
        crop=crop,
        disease_name=diagnosis_result.disease_name or ("healthy" if diagnosis_result.is_healthy else "unknown"),
        confidence=diagnosis_result.confidence,
        is_healthy=diagnosis_result.is_healthy,
        is_uncertain=diagnosis_result.is_uncertain,
        risk_score=risk_score,
        risk_level=risk_lvl,
        advice_text=advice_text,
        language=language,
        region=district_clean,
    )
    db.add(record)
    db.commit()

    return DiagnosisResponse(
        validation_status="valid_leaf",
        validation_message="",
        diagnosis=diagnosis_result,
        risk_score=risk_score,
        risk_level=risk_lvl,
        advice=advice_text,
        language=language,
        unverified_notes=unverified_notes,
    )


@router.get("/recent")
def get_recent_diagnoses(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
    _officer: str = Depends(require_officer),
):
    """
    Retrieve recent diagnostic cases for the officer dashboard.
    """
    records = db.query(DiagnosisRecord).order_by(DiagnosisRecord.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "crop": r.crop,
            "disease_name": r.disease_name,
            "confidence": r.confidence,
            "is_healthy": r.is_healthy,
            "is_uncertain": r.is_uncertain,
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
            "region": r.region,
            "language": r.language,
            "created_at": str(r.created_at) if r.created_at else None,
        }
        for r in records
    ]


@router.get("/stats")
def get_officer_stats(
    db: Session = Depends(get_db),
    _officer: str = Depends(require_officer),
):
    """Aggregate counts over every stored case, computed by the database.

    The officer page used to sum the 100 most recent rows and call that a total.
    Uncertain cases are counted separately and excluded from ``by_disease`` so a
    failed prediction is never presented as a disease outbreak.
    """
    total = db.query(func.count(DiagnosisRecord.id)).scalar() or 0
    uncertain = (
        db.query(func.count(DiagnosisRecord.id))
        .filter(DiagnosisRecord.is_uncertain.is_(True))
        .scalar()
        or 0
    )
    high_risk = (
        db.query(func.count(DiagnosisRecord.id))
        .filter(DiagnosisRecord.risk_level.in_(["high", "critical"]))
        .scalar()
        or 0
    )

    by_disease = {
        name: count
        for name, count in db.query(
            DiagnosisRecord.disease_name, func.count(DiagnosisRecord.id)
        )
        .filter(DiagnosisRecord.is_uncertain.is_(False))
        .group_by(DiagnosisRecord.disease_name)
        .all()
    }
    by_district = {
        (region or "Unknown"): count
        for region, count in db.query(
            DiagnosisRecord.region, func.count(DiagnosisRecord.id)
        )
        .group_by(DiagnosisRecord.region)
        .all()
    }

    return {
        "total": total,
        "uncertain": uncertain,
        "high_risk": high_risk,
        "by_disease": by_disease,
        "by_district": by_district,
    }
