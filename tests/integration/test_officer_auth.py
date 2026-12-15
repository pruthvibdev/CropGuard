"""Officer authentication and the token required by officer-only endpoints."""

import os
import time

import pytest

import app.routers.auth as auth_router

TEST_PIN = os.environ["OFFICER_PIN"]


def _login(client, pin: str = TEST_PIN, officer_id: str = "KA_AGRI_MANDYA_01"):
    return client.post(
        "/api/auth/officer-login",
        json={"officer_id": officer_id, "pin": pin},
    )


def _token(client) -> str:
    response = _login(client)
    assert response.status_code == 200
    return response.json()["token"]


@pytest.mark.integration
def test_officer_login_issues_an_unguessable_token(client):
    response = _login(client)
    assert response.status_code == 200
    token = response.json()["token"]

    assert len(token) >= 32
    assert "officer_" not in token
    assert "mandya" not in token.lower()


@pytest.mark.integration
def test_recent_diagnoses_requires_a_bearer_token(client):
    assert client.get("/diagnose/recent").status_code == 401
    assert (
        client.get("/diagnose/recent", headers={"Authorization": "Bearer not-a-token"}).status_code
        == 401
    )
    # A bare token without the Bearer scheme is rejected too.
    assert client.get("/diagnose/recent", headers={"Authorization": _token(client)}).status_code == 401

    response = client.get(
        "/diagnose/recent", headers={"Authorization": f"Bearer {_token(client)}"}
    )
    assert response.status_code == 200


@pytest.mark.integration
def test_expired_officer_token_is_rejected(client):
    token = _token(client)
    auth_router._OFFICER_TOKENS[token] = time.monotonic() - 1

    response = client.get(
        "/diagnose/recent", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401


@pytest.mark.integration
def test_non_ascii_pin_is_a_401_not_a_500(client):
    response = _login(client, pin="ಅಮಾನ್ಯ ಪಿನ್ ೧೨೩೪")
    assert response.status_code == 401


@pytest.mark.integration
def test_unset_officer_pin_returns_503(client, monkeypatch):
    class Unset:
        officer_pin = ""

    monkeypatch.setattr(auth_router, "get_settings", lambda: Unset())

    response = _login(client)
    assert response.status_code == 503
    assert "OFFICER_PIN" in response.json()["detail"]
