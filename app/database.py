"""
Database engine and session management.

Uses SQLAlchemy 2.0 with SQLite. The session factory provides
a dependency-injectable session for FastAPI endpoints.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


def get_engine():
    """Create SQLAlchemy engine from settings."""
    settings = get_settings()
    # SQLite needs check_same_thread=False for FastAPI's threaded usage
    connect_args = {}
    if settings.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(
        settings.database_url,
        connect_args=connect_args,
        echo=settings.debug,
    )


def get_session_factory():
    """Create a session factory bound to the engine."""
    engine = get_engine()
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI dependency: yields a DB session, auto-closes after request."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Create all tables in the database. Called once at startup."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
