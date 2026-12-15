"""Evaluation artifacts: CLI defaults, run lookup, and manifest provenance."""

import json
import sys
from pathlib import Path

import pytest

import app.services.disease_service as ds
from ml import evaluate
from scripts import make_results_table as results_table


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- item 23: the CLI works with no arguments on the reference layout --------


@pytest.mark.unit
def test_evaluate_cli_defaults_to_the_reference_model():
    parser = evaluate.build_parser()
    args = parser.parse_args([])

    assert args.model_path == Path("runs/exp1/best_model.pth")
    assert args.manifest == Path("data/processed/manifest.csv")
    # Not set: main() writes results next to the model that was evaluated.
    assert args.out_dir is None


@pytest.mark.unit
def test_evaluate_main_writes_next_to_the_model_by_default(monkeypatch):
    captured = {}

    def fake_evaluate(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(evaluate, "evaluate_model", fake_evaluate)
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])

    evaluate.main()

    assert captured["model_path"] == Path("runs/exp1/best_model.pth")
    assert captured["out_dir"] == Path("runs/exp1")


# --- item 24: one evaluation per training run, found reliably ----------------


@pytest.mark.unit
def test_run_directory_evaluation_wins(tmp_path):
    runs = tmp_path / "runs"
    _write(runs / "exp1" / "evaluation_results.json", {"run": {"name": "exp1"}})
    _write(runs / "eval1" / "evaluation_results.json", {"run": {"name": "exp1"}})

    path, data = ds.find_run_evaluation("exp1", runs)

    assert path == runs / "exp1" / "evaluation_results.json"
    assert data["run"]["name"] == "exp1"


@pytest.mark.unit
def test_evaluation_can_live_in_another_directory(tmp_path):
    runs = tmp_path / "runs"
    _write(runs / "eval1" / "evaluation_results.json", {"run": {"name": "exp1"}})

    path, _ = ds.find_run_evaluation("exp1", runs)

    assert path == runs / "eval1" / "evaluation_results.json"


@pytest.mark.unit
def test_two_evaluations_for_one_run_is_an_error(tmp_path):
    runs = tmp_path / "runs"
    _write(runs / "eval1" / "evaluation_results.json", {"run": {"name": "exp1"}})
    _write(runs / "eval2" / "evaluation_results.json", {"run": {"name": "exp1"}})

    with pytest.raises(ds.AmbiguousEvaluationError) as excinfo:
        ds.find_run_evaluation("exp1", runs)

    message = str(excinfo.value)
    assert "eval1" in message
    assert "eval2" in message


@pytest.mark.unit
def test_results_table_rejects_two_evaluations_for_one_run(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    _write(runs / "exp1" / "metrics.json", {"test_accuracy": 0.5})
    _write(runs / "eval1" / "evaluation_results.json", {"run": {"name": "exp1"}})
    _write(runs / "eval2" / "evaluation_results.json", {"run": {"name": "exp1"}})
    monkeypatch.setattr(results_table, "RUNS", runs)

    with pytest.raises(SystemExit) as excinfo:
        results_table.collect()

    message = str(excinfo.value)
    assert "eval1" in message
    assert "eval2" in message


@pytest.mark.unit
def test_results_table_prefers_the_run_directory(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    _write(runs / "exp1" / "metrics.json", {"test_accuracy": 0.5})
    _write(runs / "exp1" / "evaluation_results.json", {"run": {"name": "exp1"}})
    _write(runs / "eval9" / "evaluation_results.json", {"run": {"name": "exp1"}})
    monkeypatch.setattr(results_table, "RUNS", runs)

    entries = results_table.collect()

    assert entries["exp1"]["eval_dir"] == "exp1"


# --- item 25: the evaluation records which manifest it measured -------------


def _model_dir(tmp_path: Path, recorded_sha: str | None) -> tuple[Path, Path]:
    run_dir = tmp_path / "runs" / "exp1"
    run_dir.mkdir(parents=True)
    model_path = run_dir / "best_model.pth"
    model_path.write_bytes(b"weights")
    if recorded_sha is not None:
        _write(run_dir / "run_args.json", {"manifest_sha256": recorded_sha})
    return model_path, run_dir


@pytest.mark.unit
def test_matching_manifest_is_accepted(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,crop\n", encoding="utf-8")
    sha = evaluate.file_sha256(manifest)
    model_path, _ = _model_dir(tmp_path, sha)

    info = evaluate.verify_manifest(manifest, model_path)

    assert info["manifest_sha256"] == sha
    assert info["mismatch"] is False


@pytest.mark.unit
def test_different_manifest_is_refused(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,crop\n", encoding="utf-8")
    model_path, _ = _model_dir(tmp_path, "0" * 64)

    with pytest.raises(ValueError, match="manifest"):
        evaluate.verify_manifest(manifest, model_path)


@pytest.mark.unit
def test_mismatch_can_be_allowed_and_is_recorded(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,crop\n", encoding="utf-8")
    model_path, _ = _model_dir(tmp_path, "0" * 64)

    info = evaluate.verify_manifest(manifest, model_path, allow_mismatch=True)

    assert info["mismatch"] is True


@pytest.mark.unit
def test_missing_run_manifest_hash_is_recorded_not_assumed(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,crop\n", encoding="utf-8")
    model_path, _ = _model_dir(tmp_path, None)

    info = evaluate.verify_manifest(manifest, model_path)

    assert info["run_args_manifest_sha256"] is None
    assert info["mismatch"] is False


@pytest.mark.unit
def test_results_table_warns_about_missing_and_mismatched_hashes():
    entries = {
        "exp1": {
            "eval_dir": "eval1",
            "eval": {
                "run": {"name": "exp1", "manifest_sha256": "a" * 64},
                "manifest_check": {"mismatch": True},
            },
        },
        "exp2": {"eval_dir": "eval2", "eval": {"run": {"name": "exp2"}}},
    }

    warnings = results_table.manifest_warnings(entries)

    assert any("exp1" in line and "mismatch" in line.lower() for line in warnings)
    assert any("exp2" in line and "missing" in line.lower() for line in warnings)
