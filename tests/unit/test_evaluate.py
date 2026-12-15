"""
Unit tests for model calibration and abstain thresholding.
Guarded with pytest.importorskip("torch") to pass safely when torch is not installed.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.evaluate import (  # noqa: E402
    MIN_RETAINED_PER_CROP,
    TemperatureScaler,
    compute_ece,
    compute_risk_coverage,
    mask_logits_by_crop,
    select_abstain_threshold,
    select_crop_policies,
)


@pytest.mark.unit
def test_temperature_scaling_bounds():
    """Verify that temperature scaling dampens overconfident logits."""
    scaler = TemperatureScaler()
    logits = torch.tensor([[10.0, 1.0], [8.0, 2.0]], dtype=torch.float)
    scaled = scaler(logits)

    assert scaled.shape == logits.shape
    # Default temp is 1.5, logits should decrease in magnitude
    assert float(scaled.detach()[0, 0]) < float(logits[0, 0])


@pytest.mark.unit
def test_temperature_fit_reaches_the_grid_optimum():
    """LBFGS must land near the NLL minimiser, not stop early."""
    # Mostly-correct and partly-wrong high-confidence logits: NLL is minimised
    # at an interior temperature (about 8), so the optimiser has a real target.
    n_correct, n_wrong = 7, 3
    logits = torch.tensor([[8.0, -8.0]] * (n_correct + n_wrong), dtype=torch.float)
    labels = torch.tensor([0] * n_correct + [1] * n_wrong, dtype=torch.long)

    def nll(t: float) -> float:
        return float(torch.nn.functional.cross_entropy(logits / t, labels))

    grid = np.arange(0.1, 20.0, 0.01)
    best = float(min(grid, key=nll))
    assert 1.0 < best < 19.0  # guard: the optimum must be interior

    scaler = TemperatureScaler()
    fitted = scaler.fit(logits, labels)

    assert nll(fitted) <= nll(best) + 1e-4
    assert abs(fitted - best) < 0.1


@pytest.mark.unit
def test_mask_logits_by_crop():
    """Verify that logits belonging to other crops are masked out to -1e9."""
    # 3 classes: tomato__blight, tomato__healthy, potato__blight
    class_names = ["tomato__blight", "tomato__healthy", "potato__blight"]
    logits = torch.tensor([[5.0, 3.0, 8.0]], dtype=torch.float)  # Higher score for potato

    # Sample is tomato
    masked = mask_logits_by_crop(logits, ["tomato"], class_names)
    probs = torch.softmax(masked, dim=1).numpy()[0]

    # Potato index (2) should be virtually 0 probability
    assert probs[2] < 1e-6
    # Tomato classes should retain relative probabilities
    assert probs[0] > probs[1]


@pytest.mark.unit
def test_compute_ece():
    """Verify ECE calculation on perfectly calibrated vs uncalibrated predictions."""
    # Perfect predictions: confidence = 1.0, accuracy = 1.0
    probs_perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels_perfect = np.array([0, 1])
    ece_perfect = compute_ece(probs_perfect, labels_perfect, n_bins=5)
    assert ece_perfect == 0.0

    # Totally uncalibrated (high confidence on wrong predictions)
    probs_wrong = np.array([[0.95, 0.05], [0.95, 0.05]])
    labels_wrong = np.array([1, 1])
    ece_wrong = compute_ece(probs_wrong, labels_wrong, n_bins=5)
    assert ece_wrong > 0.8


@pytest.mark.unit
def test_select_abstain_threshold_meets_the_target():
    """A reachable 90% target is reported as met at the chosen threshold."""
    # Class 0 vs Class 1
    # Sample 0: true=0, pred=0 with 0.95 conf (correct)
    # Sample 1: true=0, pred=0 with 0.92 conf (correct)
    # Sample 2: true=1, pred=0 with 0.88 conf (wrong! argmax=0 but true=1)
    # Sample 3: true=1, pred=0 with 0.70 conf (wrong! argmax=0 but true=1)
    probs = np.array([
        [0.95, 0.05],  # Correct (pred 0, true 0, conf 0.95)
        [0.92, 0.08],  # Correct (pred 0, true 0, conf 0.92)
        [0.88, 0.12],  # Wrong (pred 0, true 1, conf 0.88)
        [0.70, 0.30],  # Wrong (pred 0, true 1, conf 0.70)
    ])
    labels = np.array([0, 0, 1, 1])

    policy = select_abstain_threshold(probs, labels, target_accuracy=0.90, min_retained=2)

    assert policy["target_met"] is True
    assert policy["threshold"] >= 0.89
    assert policy["retained"] == 2

    # Test risk-coverage curve
    rc = compute_risk_coverage(probs, labels, np.array([0.5, 0.9]))
    assert rc["coverage"][0] == 1.0  # 100% coverage at 0.5
    assert rc["coverage"][1] == 0.5  # 50% coverage at 0.9
    assert rc["accuracy"][1] == 1.0  # 100% accuracy on retained samples


@pytest.mark.unit
def test_threshold_selection_reports_an_unreachable_target():
    """The 90% target is not silenced: target_met must be False."""
    probs = np.array([[0.9, 0.1]] * 10)
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])  # 60% accurate at any threshold

    policy = select_abstain_threshold(probs, labels, target_accuracy=0.90, min_retained=5)

    assert policy["target_met"] is False
    assert policy["retained"] >= 5
    assert policy["accuracy"] is not None and policy["accuracy"] < 0.90


@pytest.mark.unit
def test_threshold_selection_respects_the_retained_minimum():
    """Without enough retained samples no threshold may be selected."""
    probs = np.array([[0.9, 0.1]] * 4)
    labels = np.array([0, 0, 1, 1])

    policy = select_abstain_threshold(probs, labels, target_accuracy=0.90)

    assert policy["threshold"] is None
    assert policy["target_met"] is False
    assert policy["retained"] == 0
    assert MIN_RETAINED_PER_CROP >= 5


@pytest.mark.unit
def test_crop_policies_are_selected_independently():
    """Each crop gets its own threshold and its own target_met flag."""
    tomato_probs = np.array([[0.95, 0.05]] * 8 + [[0.60, 0.40]] * 2)
    tomato_labels = np.array([0] * 8 + [1] * 2)
    pepper_probs = np.array([[0.80, 0.20]] * 8)
    pepper_labels = np.array([0, 0, 0, 1, 1, 1, 1, 0])  # never above 75%

    probs = np.vstack([tomato_probs, pepper_probs])
    labels = np.concatenate([tomato_labels, pepper_labels])
    crops = ["tomato"] * 10 + ["pepper"] * 8

    policies = select_crop_policies(
        probs, labels, crops, target_accuracy=0.90, min_retained=5
    )

    assert set(policies) == {"tomato", "pepper"}
    assert policies["tomato"]["target_met"] is True
    assert policies["pepper"]["target_met"] is False
    assert policies["tomato"]["threshold"] != policies["pepper"]["threshold"]
