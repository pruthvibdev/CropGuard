"""
Disease detection service.

In Phase 0 this returns stub predictions.
Phase 1 will wire this to the actual PyTorch model.
"""

from app.schemas.diagnosis import DiagnosisResult


def predict_disease(image_bytes: bytes, crop: str = "ragi") -> DiagnosisResult:
    """
    Analyze a leaf image and return a disease prediction.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        crop: The crop type for model selection.

    Returns:
        DiagnosisResult with disease name and confidence.

    TODO: Replace stub with actual ML model inference in Phase 1.
    """
    # Phase 0 stub — returns a fake healthy prediction
    return DiagnosisResult(
        disease_name=None,
        pest_name=None,
        confidence=0.95,
        is_healthy=True,
    )
