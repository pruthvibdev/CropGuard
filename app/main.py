"""
CropGuard API — main entry point.
Provides a FastAPI app with a /health endpoint for liveness checks.
"""

from fastapi import FastAPI

app = FastAPI(
    title="CropGuard",
    description="Early detection of crop diseases for Karnataka farmers",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    """Return service health status. Used by monitoring and tests."""
    return {"status": "ok"}
