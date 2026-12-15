"""Symptom assistant scoring: distinct matches, negation, Kannada handling."""

import pytest


def _ask(client, symptoms, crop="tomato", language="en"):
    response = client.post(
        "/assistant/chat",
        json={"crop": crop, "symptoms": symptoms, "language": language},
    )
    assert response.status_code == 200
    return response.json()


@pytest.mark.integration
@pytest.mark.parametrize(
    "symptoms",
    ["spots", "brown", "white insects", "no spots, no rings, older plant"],
)
def test_vague_or_negated_tomato_symptoms_are_uncertain(client, symptoms):
    data = _ask(client, symptoms)
    assert data["is_uncertain"] is True, (symptoms, data["matches"])


@pytest.mark.integration
def test_full_english_samples_still_match(client):
    early = _ask(client, "concentric dark brown rings target spots on older leaves")
    assert early["is_uncertain"] is False
    assert "Early Blight" in early["matches"][0]["disease_name"]
    assert "Mancozeb" in early["matches"][0]["treatment"]

    late = _ask(
        client,
        "Water-soaked dark lesions on leaves with white fungal growth underneath",
    )
    assert late["is_uncertain"] is False
    assert "Late Blight" in late["matches"][0]["disease_name"]


@pytest.mark.integration
def test_negated_symptoms_are_ignored_but_the_rest_still_matches(client):
    data = _ask(client, "no yellow margins, concentric dark brown rings on older leaves")
    assert data["is_uncertain"] is False
    assert "Early Blight" in data["matches"][0]["disease_name"]


@pytest.mark.unit
def test_kannada_words_are_replaced_and_unknown_words_excluded():
    import app.routers.assistant as assistant

    tokens = assistant.meaningful_tokens(
        "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಸುಟ್ಟ ಕಲೆಗಳು ಮತ್ತು ಉಂಗುರ"
    )
    # Recognised words become English terms, once each.
    assert {"black", "blight", "rings"} <= tokens
    # Unrecognised Kannada words do not inflate the denominator.
    assert not [token for token in tokens if not token.isascii()]
    # ...and the mapped English term is not added a second time.
    assert len(tokens) == len(set(tokens))
    assert 0 < len(tokens) < 6


@pytest.mark.unit
def test_negation_drops_the_symptom_that_follows():
    import app.routers.assistant as assistant

    assert "spots" not in assistant.meaningful_tokens("no spots")
    assert "spots" in assistant.meaningful_tokens("spots")
