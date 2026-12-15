"""
Unit tests for application configuration.
"""

import pytest

from app.config import get_settings


@pytest.mark.unit
def test_default_settings():
    """Verify default configuration parameters."""
    settings = get_settings()
    assert settings.api_port == 8000
    assert "sqlite" in settings.database_url
    assert settings.cropguard_run == "exp1"


@pytest.mark.unit
def test_environment_variables_beat_the_dotenv_file(tmp_path, monkeypatch):
    from app.config import Settings

    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=sqlite:///./from_dotenv.db\nDEBUG=true\n", encoding="utf-8"
    )
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./from_env.db")
    monkeypatch.setenv("DEBUG", "false")

    settings = Settings(_env_file=env_file)

    assert settings.database_url == "sqlite:///./from_env.db"
    assert settings.debug is False


@pytest.mark.unit
def test_non_boolean_debug_value_does_not_crash():
    from app.config import Settings

    assert Settings(debug="release").debug is False
    assert Settings(debug="DEBUG").debug is True
    assert Settings(debug=True).debug is True
