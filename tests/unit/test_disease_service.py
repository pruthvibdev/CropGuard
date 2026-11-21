"""
Unit tests for the disease prediction service.
"""

import pytest

from app.services.disease_service import predict_disease


@pytest.mark.unit
def test_predict_disease_stub():
    """Verify stub prediction output format."""
    fake_image_bytes = b"fake_image_content"
    result = predict_disease(fake_image_bytes, crop="ragi")
    assert result.confidence > 0.0
    assert result.is_healthy is True
