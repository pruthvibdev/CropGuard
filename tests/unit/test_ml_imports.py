"""The ML modules must degrade to a clear ImportError without PyTorch (item 22)."""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ML_DEPENDENCIES = [
    "torch",
    "torch.nn",
    "torch.utils",
    "torch.utils.data",
    "torchvision",
    "torchvision.transforms",
    "timm",
    "sklearn",
    "sklearn.metrics",
    "matplotlib",
    "matplotlib.pyplot",
]


@contextmanager
def without_ml_dependencies():
    """Make ``import torch`` (and friends) raise ImportError for this block."""
    saved = {name: sys.modules.get(name) for name in ML_DEPENDENCIES}
    for name in ML_DEPENDENCIES:
        sys.modules[name] = None
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def load_isolated(module_name: str, filename: str):
    """Import a fresh copy so the real module stays in sys.modules untouched."""
    path = ROOT / filename
    spec = importlib.util.spec_from_file_location(f"isolated_{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_train_imports_without_torch_and_says_what_is_missing():
    with without_ml_dependencies():
        train = load_isolated("train", "ml/train.py")

    assert train.torch is None
    # Calling training must be an ImportError that names the dependency, not a
    # NameError from an undefined module-level symbol.
    with pytest.raises(ImportError) as excinfo:
        train.train_model(Path("manifest.csv"), Path("runs/exp1"))
    assert "PyTorch" in str(excinfo.value)


@pytest.mark.unit
def test_evaluate_imports_without_torch_and_keeps_numpy_helpers():
    with without_ml_dependencies():
        evaluate = load_isolated("evaluate", "ml/evaluate.py")

    assert evaluate.torch is None
    # Pure-numpy helpers do not need torch.
    import numpy as np

    ece = evaluate.compute_ece(np.array([[0.9, 0.1]]), np.array([0]))
    assert ece == pytest.approx(0.1)


@pytest.mark.unit
def test_temperature_scaling_without_torch_is_a_clear_import_error():
    with without_ml_dependencies():
        evaluate = load_isolated("evaluate_scaler", "ml/evaluate.py")

    with pytest.raises(ImportError) as excinfo:
        evaluate.TemperatureScaler()
    assert "PyTorch" in str(excinfo.value)

    with pytest.raises(ImportError) as excinfo:
        evaluate.evaluate_model(Path("model.pth"), Path("manifest.csv"), Path("out"))
    assert "PyTorch" in str(excinfo.value)
