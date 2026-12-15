"""Regression tests for run-scoped model selection and crop support."""

import json
from pathlib import Path

import pytest

import app.services.disease_service as ds


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.unit
def test_supported_crops_are_derived_from_classes():
    classes = ["tomato__healthy", "pepper__bacterial_spot", "potato__late_blight"]
    assert ds.supported_crops(classes) == ["pepper", "potato", "tomato"]
    # ragi appears only when the model's class list actually contains it
    assert ds.supported_crops(["ragi__blast"]) == ["ragi"]


@pytest.mark.unit
def test_fallback_classes_do_not_include_ragi():
    assert not [name for name in ds.FALLBACK_CLASSES if name.startswith("ragi__")]


@pytest.mark.unit
def test_resolver_finds_evaluation_by_run_name(tmp_path):
    runs = tmp_path / "runs"
    _write(runs / "exp1" / "classes.json", ["tomato__healthy"])
    _write(runs / "exp1" / "run_args.json", {"mode": "lab_to_field"})
    (runs / "exp1" / "best_model.pth").parent.mkdir(parents=True, exist_ok=True)
    (runs / "exp1" / "best_model.pth").write_bytes(b"weights")
    # Evaluation lives in a differently named directory, linked by run.name.
    _write(
        runs / "eval1" / "evaluation_results.json",
        {
            "run": {"name": "exp1"},
            "calibration": {"temperature": 1.87},
            "abstain_policy": {"recommended_threshold": 0.71},
        },
    )

    artifacts = ds.resolve_run_artifacts(
        "exp1",
        runs_dir=runs,
        models_dir=tmp_path / "models",
        weights_dir=tmp_path / "weights",
    )

    assert artifacts["classes"] == runs / "exp1" / "classes.json"
    assert artifacts["model"] == runs / "exp1" / "best_model.pth"
    assert artifacts["evaluation"] == runs / "eval1" / "evaluation_results.json"
    assert artifacts["run_args"]["mode"] == "lab_to_field"


@pytest.mark.unit
def test_parse_calibration_has_no_defaults():
    data = {
        "calibration": {"temperature": 1.87},
        "abstain_policy": {"recommended_threshold": 0.71},
    }
    assert ds.parse_calibration(data) == (1.87, 0.71)
    assert ds.parse_calibration({}) == (None, None)
    assert ds.parse_calibration({"calibration": {"temperature": 1.87}}) == (None, None)


@pytest.mark.unit
def test_parse_crop_policies_requires_explicit_target_met():
    data = {
        "abstain_policy": {
            "per_crop": {
                "tomato": {"threshold": 0.71, "retained": 120, "target_met": True},
                "potato": {"threshold": 0.86, "retained": 60},
                "pepper": {"threshold": None, "retained": 0, "target_met": False},
            }
        }
    }
    policies = ds.parse_crop_policies(data)

    assert policies["tomato"] == {"threshold": 0.71, "retained": 120, "target_met": True}
    # A file that does not say target_met must never authorise advice.
    assert policies["potato"]["target_met"] is False
    assert policies["pepper"]["threshold"] is None
    # Older artifacts have no per-crop policies at all.
    assert ds.parse_crop_policies(
        {"abstain_policy": {"recommended_threshold": 0.65}}
    ) == {}


@pytest.mark.unit
def test_api_uses_each_crops_threshold(monkeypatch):
    monkeypatch.setattr(
        ds,
        "_LOADED_POLICIES",
        {
            "tomato": {"threshold": 0.62, "retained": 100, "target_met": True},
            "potato": {"threshold": None, "retained": 0, "target_met": False},
        },
    )
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.65)

    assert ds.crop_threshold("tomato") == 0.62
    # No selected threshold for potato: do not borrow the file-level one.
    assert ds.crop_threshold("potato") is None
    # No policy entry at all (older artifact): the file-level threshold applies.
    assert ds.crop_threshold("pepper") == 0.65

    assert ds.crop_target_met("tomato") is True
    assert ds.crop_target_met("potato") is False
    assert ds.crop_target_met("pepper") is False


@pytest.mark.unit
def test_unsupported_crop_raises_explicit_error(monkeypatch):
    monkeypatch.setattr(ds, "load_model_and_calibration", lambda: None)
    monkeypatch.setattr(ds, "_LOADED_CLASSES", ["tomato__healthy", "potato__healthy"])
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", 1.0)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.65)

    with pytest.raises(ds.UnsupportedCropError) as excinfo:
        ds.predict_disease(b"fake", crop="ragi")

    message = str(excinfo.value)
    assert "not supported by the current model" in message
    assert "ragi" in message
    assert "potato, tomato" in message


@pytest.mark.unit
def test_missing_calibration_is_an_error_not_a_guess(monkeypatch):
    import io

    from PIL import Image

    pytest.importorskip("torch")
    monkeypatch.setattr(ds, "load_model_and_calibration", lambda: None)
    # A loaded model requires calibration; without it the request must fail
    # rather than invent a threshold.
    monkeypatch.setattr(ds, "_LOADED_MODEL", object())
    monkeypatch.setattr(ds, "_LOADED_CLASSES", ["tomato__healthy"])
    monkeypatch.setattr(ds, "_LOADED_POLICIES", {})
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", None)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", None)
    monkeypatch.setattr(ds, "_LOADED_RUN", "exp1")

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 90, 10)).save(buf, format="PNG")

    with pytest.raises(ds.CalibrationUnavailableError):
        ds.predict_disease(buf.getvalue(), crop="tomato")
