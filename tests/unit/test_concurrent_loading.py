"""Model loading must be safe for concurrent requests (item 15)."""

import threading
import time

import pytest

import app.services.disease_service as ds


@pytest.mark.unit
def test_two_threads_never_see_a_half_loaded_model(monkeypatch):
    # Reset to the pre-load state for this test only.
    monkeypatch.setattr(ds, "_INITIALIZED", False)
    monkeypatch.setattr(ds, "_LOADED_MODEL", None)
    monkeypatch.setattr(ds, "_LOADED_CLASSES", [])
    monkeypatch.setattr(ds, "_LOADED_TEMPERATURE", None)
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", None)
    monkeypatch.setattr(ds, "_LOADED_POLICIES", {})

    calls = {"n": 0}
    calls_lock = threading.Lock()

    def slow_resolve(run_name, **kwargs):
        # Without a lock the second thread returns while this is still running.
        with calls_lock:
            calls["n"] += 1
        time.sleep(0.1)
        return {
            "run": run_name,
            "run_dir": None,
            "classes": None,
            "model": None,
            "evaluation": None,
            "run_args": {},
            "evaluation_data": {
                "calibration": {"temperature": 1.75},
                "abstain_policy": {"recommended_threshold": 0.72},
            },
        }

    monkeypatch.setattr(ds, "resolve_run_artifacts", slow_resolve)

    ready = threading.Barrier(2)
    failures = []

    def worker():
        try:
            ready.wait()
            ds.load_model_and_calibration()
            # Exactly what predict_disease relies on after loading.
            assert ds._LOADED_CLASSES, "classes were not loaded yet"
            assert ds._LOADED_TEMPERATURE == 1.75
            assert ds._LOADED_THRESHOLD == 0.72
            assert ds._INITIALIZED is True
        except Exception as exc:  # pragma: no cover - reported below
            failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not failures, failures
    # One thread loads, the other waits and reuses the result.
    assert calls["n"] == 1
