from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import create_tables
from app.routers import advice, assistant, auth, diagnosis, health, model, weather
from app.services.disease_service import load_model_and_calibration


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    create_tables()
    # Load the model once at startup so the first request is not the one that
    # pays for it (and so concurrent first requests cannot race the loader).
    load_model_and_calibration()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title="CropGuard API",
        description="AI-Powered Smart Farming Assistant for early crop disease detection",
        version="0.1.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    # CORS configuration. The dashboard talks to the API server-side and does
    # not use cookies, so credentials are disabled to keep the wildcard origin valid.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(auth.router)
    app.include_router(assistant.router)
    app.include_router(diagnosis.router)
    app.include_router(weather.router)
    app.include_router(advice.router)

    return app


app = create_app()
