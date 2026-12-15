"""
Disease detection and ML inference service.

Features:
- Loads one training run's artifacts (``runs/<CROPGUARD_RUN>/``): model weights,
  class labels, and the matching ``evaluation_results.json`` (found by
  ``run.name``, even when the evaluation lives in a different directory).
- CPU only execution.
- Masks output logits strictly to the requested crop's classes.
- Applies temperature scaling.
- Returns top-3 predictions with calibrated probabilities.
- Abstain policy: if the top probability is below the threshold recorded in that
  run's evaluation, marks is_uncertain=True and advises consulting the local
  Raitha Samparka Kendra.
- Refuses to guess: a missing calibration artifact or an unsupported crop is an
  explicit error, never a silent abstention.
"""

import io
import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from app.services.image_utils import decode_rgb

from app.config import get_settings
from app.schemas.diagnosis import DiagnosisResult

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
except ImportError:
    torch = None
    T = None

try:
    import timm
except ImportError:
    timm = None

logger = logging.getLogger("CropGuard.DiseaseService")

# Global in-memory model cache
_LOADED_MODEL = None
_LOADED_CLASSES: List[str] = []
_LOADED_TEMPERATURE: Optional[float] = None
_LOADED_THRESHOLD: Optional[float] = None
_LOADED_POLICIES: Dict[str, Dict] = {}
_LOADED_RUN: str = ""
_LOADED_MODE: str = "unknown"
_CALIBRATION_SOURCE: Optional[Path] = None
_INITIALIZED: bool = False
# Serialises the one-time load. A request that arrives mid-load waits here
# instead of returning with an empty class list and no calibration.
_LOADER_LOCK = threading.Lock()

# Canonical classes if no classes file is present on disk. These mirror the 15
# classes in runs/exp1/classes.json; ragi is intentionally absent because the
# trained model does not support it.
FALLBACK_CLASSES = [
    "tomato__bacterial_spot",
    "tomato__early_blight",
    "tomato__late_blight",
    "tomato__leaf_mold",
    "tomato__septoria_leaf_spot",
    "tomato__spider_mites",
    "tomato__healthy",
    "potato__early_blight",
    "potato__late_blight",
    "potato__healthy",
    "pepper__bacterial_spot",
    "pepper__healthy",
]


class UnsupportedCropError(ValueError):
    """Raised when the requested crop has no classes in the loaded model."""

    def __init__(self, crop: str, supported: List[str]):
        self.crop = crop
        self.supported = supported
        super().__init__(
            f"Crop '{crop}' is not supported by the current model. "
            f"Supported crops: {', '.join(supported)}."
        )


class InvalidImageError(ValueError):
    """Raised when an uploaded image cannot be decoded for live inference."""


class CalibrationUnavailableError(RuntimeError):
    """Raised when the selected run has no usable calibration artifact."""


class AmbiguousEvaluationError(ValueError):
    """Raised when more than one evaluation artifact claims the same run name."""


def _first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.is_file():
            return path
    return None


def _read_json(path: Optional[Path]):
    if path is None or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        logger.warning(f"Could not read {path}: {exc}")
        return None


def parse_calibration(data: dict) -> Tuple[Optional[float], Optional[float]]:
    """Return (temperature, threshold) recorded in an evaluation artifact.

    Both values must be present; there is deliberately no default. Older
    artifacts carry a single ``recommended_threshold``; newer ones carry one
    threshold per crop, in which case the lowest crop threshold is reported.
    """
    if not isinstance(data, dict):
        return None, None
    calibration = data.get("calibration") or {}
    policy = data.get("abstain_policy") or {}
    temperature = calibration.get("temperature", data.get("temperature"))
    threshold = policy.get("recommended_threshold", data.get("recommended_threshold"))
    if threshold is None:
        crop_thresholds = [
            item["threshold"]
            for item in parse_crop_policies(data).values()
            if item["threshold"] is not None
        ]
        threshold = min(crop_thresholds) if crop_thresholds else None
    if temperature is None or threshold is None:
        return None, None
    return float(temperature), float(threshold)


def parse_crop_policies(data: dict) -> Dict[str, Dict]:
    """Per-crop abstain policies from an evaluation artifact.

    Returns ``{}`` for older artifacts that only recorded a global
    ``recommended_threshold``. A policy that does not explicitly say
    ``target_met: true`` is treated as not met, so an older or truncated file
    never authorises chemical advice.
    """
    policy = data.get("abstain_policy") if isinstance(data, dict) else None
    per_crop = (policy or {}).get("per_crop") or {}
    parsed: Dict[str, Dict] = {}
    for crop, item in per_crop.items():
        if not isinstance(item, dict):
            continue
        threshold = item.get("threshold")
        parsed[str(crop).lower()] = {
            "threshold": None if threshold is None else float(threshold),
            "retained": item.get("retained"),
            "target_met": item.get("target_met") is True,
        }
    return parsed


def find_run_evaluation(
    run_name: str, runs_dir: Path = Path("runs")
) -> Tuple[Optional[Path], dict]:
    """Find the evaluation artifact that belongs to this training run.

    Preference order: the run's own directory, then the single evaluation file
    elsewhere whose ``run.name`` names this run. Two candidates are an error
    rather than an arbitrary pick, because the two would give different
    calibration and threshold numbers for the same weights.
    """
    direct = runs_dir / run_name / "evaluation_results.json"
    direct_data = _read_json(direct)
    if isinstance(direct_data, dict):
        return direct, direct_data

    matches: List[Path] = []
    for path in sorted(runs_dir.glob("*/evaluation_results.json")):
        data = _read_json(path)
        if isinstance(data, dict) and (data.get("run") or {}).get("name") == run_name:
            matches.append(path)

    if len(matches) > 1:
        listed = ", ".join(str(path) for path in matches)
        raise AmbiguousEvaluationError(
            f"Run '{run_name}' has {len(matches)} evaluation artifacts ({listed}). "
            "Keep exactly one so calibration is unambiguous."
        )
    if matches:
        return matches[0], _read_json(matches[0]) or {}
    return None, {}


def resolve_run_artifacts(
    run_name: str,
    runs_dir: Path = Path("runs"),
    models_dir: Path = Path("models"),
    weights_dir: Path = Path("ml/weights"),
) -> dict:
    """Resolve every artifact needed for one training run."""
    run_dir = runs_dir / run_name
    evaluation_path, evaluation_data = find_run_evaluation(run_name, runs_dir)
    return {
        "run": run_name,
        "run_dir": run_dir,
        "classes": _first_existing(
            [run_dir / "classes.json", models_dir / "classes.json"]
        ),
        "model": _first_existing(
            [
                run_dir / "best_model.pth",
                models_dir / "best_model.pth",
                weights_dir / "best_model.pth",
            ]
        ),
        "evaluation": evaluation_path,
        "evaluation_data": evaluation_data,
        "run_args": _read_json(run_dir / "run_args.json") or {},
    }


def supported_crops(class_names: Optional[List[str]] = None) -> List[str]:
    """Crop prefixes present in the loaded model's class list."""
    names = _LOADED_CLASSES if class_names is None else class_names
    return sorted({name.split("__", 1)[0].lower() for name in names if "__" in name})


def load_model_and_calibration():
    """Load one run's classes, calibration, and weights once into memory."""
    global _LOADED_MODEL, _LOADED_CLASSES, _LOADED_TEMPERATURE, _LOADED_THRESHOLD
    global _LOADED_RUN, _LOADED_MODE, _CALIBRATION_SOURCE, _INITIALIZED, _LOADED_POLICIES

    if _INITIALIZED:
        return

    with _LOADER_LOCK:
        if _INITIALIZED:
            return

        run_name = get_settings().cropguard_run.strip() or "exp1"
        artifacts = resolve_run_artifacts(run_name)
        _LOADED_RUN = run_name
        _LOADED_MODE = str(artifacts["run_args"].get("mode", "unknown"))

        # 1. Class list: selected run -> shared models dir -> calibration -> fallback
        loaded_classes = _read_json(artifacts["classes"])
        if isinstance(loaded_classes, list) and loaded_classes:
            _LOADED_CLASSES = [str(name) for name in loaded_classes]

        if not _LOADED_CLASSES:
            embedded = artifacts["evaluation_data"].get("classes")
            if isinstance(embedded, list) and embedded:
                _LOADED_CLASSES = [str(name) for name in embedded]

        if not _LOADED_CLASSES:
            _LOADED_CLASSES = list(FALLBACK_CLASSES)

        # 2. Calibration: only from the selected run's evaluation artifact
        temperature, threshold = parse_calibration(artifacts["evaluation_data"])
        _LOADED_POLICIES = parse_crop_policies(artifacts["evaluation_data"])
        if temperature is None or threshold is None:
            _LOADED_TEMPERATURE = None
            _LOADED_THRESHOLD = None
            _CALIBRATION_SOURCE = None
            logger.error(
                "No calibration found for run '%s' (no evaluation_results.json with "
                "run.name='%s' carrying a temperature and recommended threshold). "
                "Diagnoses will be rejected instead of guessing a threshold.",
                run_name,
                run_name,
            )
        else:
            _LOADED_TEMPERATURE = temperature
            _LOADED_THRESHOLD = threshold
            _CALIBRATION_SOURCE = artifacts["evaluation"]
            logger.info(
                "Calibration for run '%s': temperature=%.4f threshold=%.4f from %s",
                run_name,
                temperature,
                threshold,
                artifacts["evaluation"],
            )

        # 3. Load Model Weights (CPU only) — requires both torch and timm
        if torch is not None and timm is not None:
            model_path = artifacts["model"]
            if model_path is None:
                logger.error("No model weights found for run '%s'", run_name)
            else:
                try:
                    num_classes = len(_LOADED_CLASSES)
                    model = timm.create_model(
                        "efficientnet_b0", pretrained=False, num_classes=num_classes
                    )
                    state = torch.load(
                        model_path, map_location=torch.device("cpu"), weights_only=True
                    )
                    model.load_state_dict(state)
                    model.eval()
                    _LOADED_MODEL = model
                    logger.info(
                        "Loaded ML model from %s with %s temp on CPU",
                        model_path,
                        _LOADED_TEMPERATURE,
                    )
                except Exception as e:
                    logger.error(f"Error loading model weights from {model_path}: {e}")
        else:
            logger.warning(
                "Real inference disabled (torch available=%s, timm available=%s); "
                "the labelled demo/synthetic fallback will be used.",
                torch is not None,
                timm is not None,
            )

        # Set last: no request may observe a half-initialised cache.
        _INITIALIZED = True


def model_info() -> Dict:
    """Metadata about the selected run, for the dashboard footer and crop list."""
    load_model_and_calibration()
    return {
        "run": _LOADED_RUN,
        "mode": _LOADED_MODE,
        "temperature": _LOADED_TEMPERATURE,
        "threshold": _LOADED_THRESHOLD,
        "calibration_source": str(_CALIBRATION_SOURCE) if _CALIBRATION_SOURCE else None,
        "supported_crops": supported_crops(),
        "policies": {
            crop: {"threshold": policy["threshold"], "target_met": policy["target_met"]}
            for crop, policy in _LOADED_POLICIES.items()
        },
        "model_loaded": _LOADED_MODEL is not None,
        "demo_mode": _LOADED_MODEL is None,
    }


def crop_policy(crop: str) -> Dict:
    """Recorded abstain policy for one crop ({} when the artifact has none)."""
    return _LOADED_POLICIES.get(crop.lower().strip(), {})


def crop_threshold(crop: str) -> Optional[float]:
    """This crop's selected abstain threshold.

    A crop with an explicit policy entry but no selected threshold returns None
    (no answer for that crop) instead of borrowing another crop's threshold.
    Older artifacts have no per-crop policies, so their file-level threshold is
    used.
    """
    policy = crop_policy(crop)
    if policy:
        threshold = policy.get("threshold")
        return float(threshold) if threshold is not None else None
    return _LOADED_THRESHOLD

def crop_target_met(crop: str) -> bool:
    """True only when the evaluation explicitly met the target for this crop."""
    return crop_policy(crop).get("target_met") is True


def mask_logits_for_crop(logits: np.ndarray, crop: str, class_names: List[str]) -> np.ndarray:
    """Mask logits of other crops to -1e9 so they are effectively zero in softmax."""
    masked = logits.copy()
    crop_prefix = crop.lower().strip() + "__"
    for idx, c_name in enumerate(class_names):
        if not c_name.lower().startswith(crop_prefix):
            masked[idx] = -1e9
    return masked


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute softmax probabilities with temperature scaling."""
    temp = max(0.01, temperature)
    scaled_logits = logits / temp
    shift_logits = scaled_logits - np.max(scaled_logits)
    exps = np.exp(shift_logits)
    sum_exps = np.sum(exps)
    if sum_exps <= 0:
        return np.ones_like(logits) / len(logits)
    return exps / sum_exps


DEMO_IMAGES_DIR = Path("data/demo_images")
DEMO_HASH_TOLERANCE = 10
_DEMO_HASHES: Optional[Dict[str, int]] = None

# Scripted, clearly-labelled results for the three bundled demo images.
# These are ONLY used when no trained weights are available.
DEMO_RESULTS = {
    "demo_early_blight_tomato.jpg": {
        "disease_name": "early_blight",
        "confidence": 0.892,
        "is_healthy": False,
        "is_uncertain": False,
        "top_3": [
            ("tomato__early_blight", 0.892),
            ("tomato__late_blight", 0.061),
            ("tomato__healthy", 0.047),
        ],
    },
    "demo_healthy_tomato.jpg": {
        "disease_name": None,
        "confidence": 0.934,
        "is_healthy": True,
        "is_uncertain": False,
        "top_3": [
            ("tomato__healthy", 0.934),
            ("tomato__early_blight", 0.039),
            ("tomato__late_blight", 0.027),
        ],
    },
    "demo_ambiguous_abstain.jpg": {
        "disease_name": "early_blight",
        "confidence": 0.412,
        "is_healthy": False,
        "is_uncertain": True,
        "top_3": [
            ("tomato__early_blight", 0.412),
            ("tomato__late_blight", 0.318),
            ("tomato__healthy", 0.270),
        ],
    },
}


def _dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash that survives resize/JPEG re-encoding."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def _load_demo_hashes() -> Dict[str, int]:
    """Hash the bundled demo images once."""
    global _DEMO_HASHES
    if _DEMO_HASHES is not None:
        return _DEMO_HASHES

    _DEMO_HASHES = {}
    for name in DEMO_RESULTS:
        path = DEMO_IMAGES_DIR / name
        if not path.exists():
            continue
        try:
            with Image.open(path) as img:
                _DEMO_HASHES[name] = _dhash(img)
        except Exception as e:
            logger.warning(f"Could not hash demo image {path}: {e}")
    return _DEMO_HASHES


def _match_demo_case(image_bytes: bytes) -> Optional[str]:
    """Return the demo case name if the upload matches a bundled demo image."""
    hashes = _load_demo_hashes()
    if not hashes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            candidate = _dhash(img)
    except Exception:
        return None

    best_name: Optional[str] = None
    best_dist = 65
    for name, ref in hashes.items():
        dist = (candidate ^ ref).bit_count()
        if dist < best_dist:
            best_name, best_dist = name, dist

    if best_name is not None and best_dist <= DEMO_HASH_TOLERANCE:
        logger.info(f"Demo image matched: {best_name} (hamming distance {best_dist})")
        return best_name
    return None


def _demo_result(case_name: str) -> DiagnosisResult:
    """Build a scripted DiagnosisResult for a bundled demo image."""
    spec = DEMO_RESULTS[case_name]
    return DiagnosisResult(
        disease_name=spec["disease_name"],
        pest_name=None,
        confidence=spec["confidence"],
        is_healthy=spec["is_healthy"],
        is_uncertain=spec["is_uncertain"],
        top_3=[
            {
                "condition": cls.split("__", 1)[1],
                "class": cls,
                "confidence": conf,
            }
            for cls, conf in spec["top_3"]
        ],
        demo_mode=True,
    )


def predict_disease(image_bytes: bytes, crop: str = "tomato") -> DiagnosisResult:
    """
    Analyze a leaf photo with crop masking, temperature calibration, top-3
    outputs, and abstention.

    Raises UnsupportedCropError when the crop has no classes in the loaded model,
    and CalibrationUnavailableError when the selected run has no calibration
    artifact (never silently abstains in place of either).
    """
    load_model_and_calibration()

    classes = _LOADED_CLASSES
    crop_lower = crop.lower().strip()

    supported = supported_crops(classes)
    if crop_lower not in supported:
        raise UnsupportedCropError(crop_lower, supported)

    # Decode once, up front: a file that is not an image is always rejected,
    # in demo mode as well as with trained weights. EXIF orientation is applied
    # so a rotated phone photo is not silently misclassified.
    try:
        image = decode_rgb(image_bytes)
    except Exception as e:
        raise InvalidImageError(f"Could not decode uploaded image: {e}") from e

    # If PyTorch model is loaded, execute live inference
    if _LOADED_MODEL is not None and torch is not None:
        if _LOADED_TEMPERATURE is None or _LOADED_THRESHOLD is None:
            raise CalibrationUnavailableError(
                f"No calibration artifact available for run '{_LOADED_RUN}'. "
                "A temperature and abstain threshold recorded by ml/evaluate.py "
                "are required."
            )

        temperature = _LOADED_TEMPERATURE
        threshold = crop_threshold(crop_lower)

        if threshold is None:
            raise CalibrationUnavailableError(
                f"No abstain threshold available for '{crop_lower}' in run "
                f"'{_LOADED_RUN}'."
            )

        try:
            transform = T.Compose([
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            tensor = transform(image).unsqueeze(0)  # Shape: (1, 3, 224, 224)

            with torch.no_grad():
                raw_logits = _LOADED_MODEL(tensor).cpu().numpy()[0]
        except Exception as e:
            logger.error(f"Inference error on uploaded image: {e}")
            raise InvalidImageError(f"Could not process uploaded image: {e}") from e
    else:
        # No trained weights. The bundled demo images get their scripted result
        # (all three are tomato). Anything else has no evidence behind it, so the
        # honest answer is an abstention — never invented logits.
        demo_case = _match_demo_case(image_bytes)
        if demo_case and crop_lower == "tomato":
            return _demo_result(demo_case)

        return DiagnosisResult(
            disease_name=None,
            pest_name=None,
            confidence=0.0,
            is_healthy=False,
            is_uncertain=True,
            top_3=[],
            demo_mode=True,
        )

    # 1. Mask logits to chosen crop
    masked_logits = mask_logits_for_crop(raw_logits, crop_lower, classes)

    # 2. Temperature scaling
    probs = softmax_with_temperature(masked_logits, temperature)

    # 3. Rank top-3 predictions
    sorted_indices = np.argsort(probs)[::-1]
    top_3 = []
    for idx in sorted_indices[:3]:
        full_cls = classes[idx]
        cond_name = full_cls.split("__", 1)[1] if "__" in full_cls else full_cls
        p = float(probs[idx])
        top_3.append({"condition": cond_name, "class": full_cls, "confidence": round(p, 4)})

    top_idx = sorted_indices[0]
    top_prob = float(probs[top_idx])
    top_full_class = classes[top_idx]
    top_disease = top_full_class.split("__", 1)[1] if "__" in top_full_class else top_full_class
    is_healthy = "healthy" in top_disease.lower()

    # 4. Abstention check
    is_uncertain = False
    if top_prob < threshold:
        is_uncertain = True

    return DiagnosisResult(
        disease_name=None if is_healthy else top_disease,
        pest_name=None,
        confidence=round(top_prob, 4),
        is_healthy=is_healthy,
        is_uncertain=is_uncertain,
        top_3=top_3,
    )
