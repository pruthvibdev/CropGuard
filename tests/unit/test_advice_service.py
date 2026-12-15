"""
Unit tests for advice service and localization logic.
"""

import json
from pathlib import Path

import pytest

import app.services.advice_service as advice_service
from app.services.advice_service import (
    NO_KANNADA_NOTICE,
    UNVERIFIED_NOTICE_KN,
    get_advice,
    get_localized_string,
)

KB_DIR = Path("kb")


@pytest.mark.unit
def test_unverified_kannada_translation_notice():
    """Every shipped Kannada entry is unverified, so every lookup is flagged."""
    tip = get_localized_string("experimental_fertilizer_tip", language="kn")
    assert UNVERIFIED_NOTICE_KN in tip

    welcome = get_localized_string("welcome", language="kn")
    assert UNVERIFIED_NOTICE_KN in welcome
    assert "ಸ್ವಾಗತ" in welcome


@pytest.mark.unit
def test_verified_branch_uses_temporary_fixture(tmp_path, monkeypatch):
    """A verified entry must not carry the unverified notice."""
    (tmp_path / "kn.json").write_text(
        json.dumps({"welcome": {"text": "ಸುಸ್ವಾಗತ", "verified": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(advice_service, "TRANSLATIONS_DIR", tmp_path)

    text = get_localized_string("welcome", language="kn")
    assert text == "ಸುಸ್ವಾಗತ"
    assert UNVERIFIED_NOTICE_KN not in text


@pytest.mark.unit
def test_every_shipped_kannada_entry_is_unverified():
    data = json.loads((KB_DIR / "translations" / "kn.json").read_text(encoding="utf-8"))
    for key, value in data.items():
        if isinstance(value, dict):
            assert value.get("verified") is False, f"{key} is still marked verified"


@pytest.mark.unit
def test_get_advice_tomato_early_blight():
    """Verify looking up verified advice for tomato early blight."""
    advice = get_advice("early_blight", crop="tomato", language="en")
    assert "Mancozeb" in advice.treatment or "Chlorothalonil" in advice.treatment
    assert advice.source != "TODO_VERIFY"


@pytest.mark.unit
def test_kannada_advice_is_crop_scoped():
    """Potato must never receive the tomato Kannada treatment text."""
    tomato = get_advice("early_blight", crop="tomato", language="kn")
    potato = get_advice("early_blight", crop="potato", language="kn")
    english_potato = get_advice("early_blight", crop="potato", language="en")

    assert tomato.treatment != potato.treatment
    # No potato Kannada entry ships, so the correct English text is shown,
    # with a notice that the Kannada translation is missing.
    assert english_potato.treatment in potato.treatment
    assert NO_KANNADA_NOTICE in potato.treatment
    assert "ಮ್ಯಾಂಕೋಜೆಬ್" not in potato.treatment


@pytest.mark.unit
def test_get_advice_requires_an_exact_disease_match():
    """'blight' must not substring-match 'Early Blight'."""
    advice = get_advice("blight", crop="tomato", language="en")
    assert "agricultural officer" in advice.treatment.lower()
    assert advice.source == "TODO_VERIFY"


@pytest.mark.unit
def test_get_advice_does_not_borrow_another_crop():
    """A ragi early-blight lookup must not return the tomato entry."""
    advice = get_advice("early_blight", crop="ragi", language="en")
    assert "Mancozeb" not in advice.treatment
    assert "agricultural officer" in advice.treatment.lower()


@pytest.mark.unit
def test_streptocycline_is_removed_from_the_catalog():
    """India drafted a ban on agricultural Streptocycline use."""
    catalog = json.loads((KB_DIR / "diseases.json").read_text(encoding="utf-8"))
    kn = json.loads((KB_DIR / "translations" / "kn.json").read_text(encoding="utf-8"))

    catalog_text = json.dumps(catalog, ensure_ascii=False).lower()
    assert "streptocycline" not in catalog_text
    assert "ಸ್ಟ್ರೆಪ್ಟೊಸೈಕ್ಲಿನ್" not in json.dumps(kn, ensure_ascii=False)

    pepper = next(
        item
        for item in catalog
        if item["crop"] == "pepper" and item["id"] == "bacterial_spot"
    )
    assert pepper["source"] == "TODO_VERIFY"
