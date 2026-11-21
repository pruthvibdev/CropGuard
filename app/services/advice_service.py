"""
Treatment and prevention advice service.

Looks up advice from the knowledge base JSON files.
Stub in Phase 0, real KB integration in Phase 2.
"""

from app.schemas.advice import AdviceResponse


def get_advice(disease_name: str, crop: str = "ragi", language: str = "en") -> AdviceResponse:
    """
    Get treatment advice for a detected disease.

    Args:
        disease_name: The detected disease (e.g. "blast").
        crop: Crop type for crop-specific advice.
        language: Target language for the response.

    Returns:
        AdviceResponse with treatment and prevention steps.

    TODO: Load from kb/diseases.json and config/<crop>/ in Phase 2.
    """
    # Phase 0 stub
    return AdviceResponse(
        disease_name=disease_name,
        crop=crop,
        treatment="Consult your local agricultural officer.",
        prevention="Maintain proper crop spacing and drainage.",
        source="TODO_VERIFY",
        language=language,
    )
