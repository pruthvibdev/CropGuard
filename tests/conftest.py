"""
Shared pytest fixtures for unit and integration testing.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="session")
def app_instance():
    """Provides a single FastAPI app instance for testing."""
    return create_app()


@pytest.fixture(scope="session")
def client(app_instance):
    """Provides an HTTP test client."""
    with TestClient(app_instance) as c:
        yield c
