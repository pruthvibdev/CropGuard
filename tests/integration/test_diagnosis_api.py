"""
Integration test for the /diagnose endpoint.
"""

import io
import pytest


@pytest.mark.integration
def test_diagnose_endpoint(client):
    """Test leaf diagnosis POST endpoint with file upload."""
    fake_file = io.BytesIO(b"fake leaf image binary data")
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.jpg", fake_file, "image/jpeg")},
        data={"crop": "ragi", "language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "diagnosis" in data
    assert "risk_score" in data
    assert "advice" in data
