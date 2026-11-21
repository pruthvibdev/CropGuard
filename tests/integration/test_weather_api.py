"""
Integration test for the /weather endpoint.
"""

import pytest


@pytest.mark.integration
def test_weather_endpoint(client):
    """Test retrieving weather metrics for a region."""
    response = client.get("/weather/Mandya")
    assert response.status_code == 200
    data = response.json()
    assert data["region"] == "Mandya"
    assert "temperature_c" in data
    assert "humidity_percent" in data
