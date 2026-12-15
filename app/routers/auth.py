"""
Authentication router for CropGuard.

Supports:
1. Farmer Login: Simple profile-based login (Name, Phone, District, Language)
   without complex password requirements for accessibility.
2. Agricultural Officer Login: PIN/Passcode-protected authentication
   for accessing surveillance data and diagnostic correction tools.

Officer tokens live in this process's memory with an expiry. That is sufficient
for the single-process demo API; a multi-worker deployment would need shared
storage (Redis or a database table) instead.
"""

import secrets
import time
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.config import get_settings

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

OFFICER_TOKEN_TTL_SECONDS = 12 * 60 * 60

# token -> monotonic expiry. In-memory only: single process, cleared on restart.
_OFFICER_TOKENS: dict[str, float] = {}


class FarmerLoginRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    phone: Optional[str] = Field(None, max_length=15)
    district: str = Field(..., min_length=2, max_length=100)
    language: str = Field(default="kn", pattern="^(en|kn)$")


class OfficerLoginRequest(BaseModel):
    officer_id: str = Field(..., min_length=3, max_length=50)
    pin: str = Field(..., min_length=4)


class AuthResponse(BaseModel):
    success: bool
    role: str  # "farmer" or "officer"
    name: str
    district: Optional[str] = None
    language: Optional[str] = "en"
    token: str
    message: str


def _issue_officer_token() -> str:
    """Create and remember a random bearer token with an expiry."""
    now = time.monotonic()
    for token, expires in list(_OFFICER_TOKENS.items()):
        if expires <= now:
            del _OFFICER_TOKENS[token]

    token = secrets.token_urlsafe(32)
    _OFFICER_TOKENS[token] = now + OFFICER_TOKEN_TTL_SECONDS
    return token


def require_officer(authorization: Optional[str] = Header(default=None)) -> str:
    """FastAPI dependency: a valid ``Authorization: Bearer <token>`` header."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Officer bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expires = _OFFICER_TOKENS.get(token)
    if expires is None or expires <= time.monotonic():
        _OFFICER_TOKENS.pop(token, None)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Officer token expired or invalid; please log in again",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


@router.post("/farmer-login", response_model=AuthResponse)
def login_farmer(payload: FarmerLoginRequest):
    """Authenticate or register a farmer session."""
    token = f"farmer_{payload.name.lower().replace(' ', '_')}_{payload.district.lower()}"
    return AuthResponse(
        success=True,
        role="farmer",
        name=payload.name,
        district=payload.district,
        language=payload.language,
        token=token,
        message="Farmer profile active / ರೈತರ ಪ್ರೊಫೈಲ್ ಸಕ್ರಿಯಗೊಂಡಿದೆ",
    )


@router.post("/officer-login", response_model=AuthResponse)
def login_officer(payload: OfficerLoginRequest):
    """Authenticate an agricultural surveillance officer with a secure PIN."""
    configured_pin = get_settings().officer_pin
    if not configured_pin:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Officer login is not configured. Set the OFFICER_PIN environment "
                "variable on the API server."
            ),
        )

    # Compare UTF-8 bytes: compare_digest rejects non-ASCII str input, which
    # would turn a Kannada PIN into a 500 instead of a 401.
    if not secrets.compare_digest(payload.pin.encode("utf-8"), configured_pin.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Officer PIN / ಅಮಾನ್ಯ ಅಧಿಕಾರಿ ಪಿನ್",
        )

    return AuthResponse(
        success=True,
        role="officer",
        name=f"Officer {payload.officer_id}",
        district="Karnataka State Directorate",
        language="en",
        token=_issue_officer_token(),
        message="Officer authenticated with surveillance clearance.",
    )
