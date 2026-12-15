"""
SQLAlchemy ORM models for CropGuard.

All models inherit from app.database.Base.
"""

from app.models.diagnosis import DiagnosisRecord  # noqa: F401
from app.models.user import Farmer  # noqa: F401
