"""
Leaf image pre-validation service.

Validates uploaded images before running disease classification so that
non-leaf photographs (faces, animals, buildings, vehicles, objects,
screenshots, blank images) and unclear/extremely blurry images are
rejected safely instead of producing misleading disease predictions.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

ValidationStatus = Literal["valid_leaf", "invalid_image", "uncertain_image"]

INVALID_LEAF_MESSAGE = (
    "Invalid Image! Please upload a valid image of a Tomato, Potato, or Pepper leaf."
)
UNCERTAIN_IMAGE_MESSAGE = (
    "Unable to verify the image. Please upload a clear leaf image."
)


@dataclass(frozen=True)
class LeafValidationResult:
    """Result of pre-classification leaf image validation."""

    status: ValidationStatus
    message: str
    reason: str
    metrics: dict[str, float]


def _rgb_to_hsv(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert normalized RGB array (H, W, 3) in [0, 1] to (H_deg, S, V)."""
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = np.max(arr, axis=2)
    mn = np.min(arr, axis=2)
    diff = mx - mn

    h = np.zeros_like(mx)
    mask = diff > 1e-6
    rm = mask & (mx == r)
    gm = mask & (mx == g)
    bm = mask & (mx == b)

    h[rm] = (60.0 * ((g[rm] - b[rm]) / diff[rm]) + 360.0) % 360.0
    h[gm] = (60.0 * ((b[gm] - r[gm]) / diff[gm]) + 120.0) % 360.0
    h[bm] = (60.0 * ((r[bm] - g[bm]) / diff[bm]) + 240.0) % 360.0

    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    v = mx
    return h, s, v


def validate_leaf_image(image_bytes: bytes) -> LeafValidationResult:
    """
    Inspect image bytes to verify whether they depict a clear plant leaf.

    Returns one of:
      - ``valid_leaf``: clear foliage characteristics consistent with a leaf photo
      - ``invalid_image``: unreadable, blank/uniform, screenshot-like, skin/face, or non-foliage
      - ``uncertain_image``: too small, dark/overexposed, extremely blurry, or borderline foliage
    """
    if not image_bytes:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="empty_bytes",
            metrics={},
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < 32 or height < 32:
                return LeafValidationResult(
                    status="uncertain_image",
                    message=UNCERTAIN_IMAGE_MESSAGE,
                    reason="image_too_small",
                    metrics={"width": float(width), "height": float(height)},
                )
            rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    except Exception:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="unreadable_image",
            metrics={},
        )

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    gray_255 = gray * 255.0
    gray_std = float(np.std(gray_255))
    mean_brightness = float(np.mean(gray_255))
    p2, p98 = np.percentile(gray_255, [2, 98])
    dynamic_range = float(p98 - p2)

    # 1. Reject blank / solid-color / nearly flat images
    if gray_std < 8.0 or dynamic_range < 20.0:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="blank_or_uniform_image",
            metrics={"gray_std": round(gray_std, 2), "dynamic_range": round(dynamic_range, 2)},
        )

    # 2. Reject pitch-dark or washed-out images as uncertain
    if mean_brightness < 18.0 or mean_brightness > 245.0:
        return LeafValidationResult(
            status="uncertain_image",
            message=UNCERTAIN_IMAGE_MESSAGE,
            reason="extreme_exposure",
            metrics={"mean_brightness": round(mean_brightness, 2)},
        )

    # 3. Color & foliage analysis in HSV
    h, s, v = _rgb_to_hsv(arr)
    green_mask = (
        (h >= 55.0)
        & (h <= 165.0)
        & (s >= 0.15)
        & (v >= 0.12)
        & (v <= 0.95)
        & (g > r * 0.95)
        & (g > b * 1.05)
    )
    # Diseased/chlorotic/necrotic leaf hues (yellowing halos, olive/brown blight)
    chlorotic_mask = (
        (h >= 24.0)
        & (h < 55.0)
        & (s >= 0.20)
        & (v >= 0.12)
        & (v <= 0.92)
    )
    foliage_mask = green_mask | chlorotic_mask

    # Human skin-tone mask (common in face/selfie uploads)
    skin_mask = (
        (h <= 32.0)
        & (s >= 0.15)
        & (s <= 0.68)
        & (v >= 0.30)
        & (r > g)
        & (g > b)
        & ((r - g) >= (15.0 / 255.0))
    )

    green_ratio = float(np.mean(green_mask))
    foliage_ratio = float(np.mean(foliage_mask))
    skin_ratio = float(np.mean(skin_mask))

    # Center 70% crop foliage presence
    margin = 34  # ~15% on each side of 224x224
    center_foliage = float(np.mean(foliage_mask[margin:-margin, margin:-margin]))

    # 4. Blur & flat-region (screenshot/UI) analysis
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    ) * 255.0
    lap_var = float(np.var(lap))

    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    flat_ratio = float(np.mean((gx[:-1, :] < 0.004) & (gy[:, :-1] < 0.004)))

    metrics = {
        "green_ratio": round(green_ratio, 4),
        "foliage_ratio": round(foliage_ratio, 4),
        "center_foliage": round(center_foliage, 4),
        "skin_ratio": round(skin_ratio, 4),
        "lap_var": round(lap_var, 2),
        "flat_ratio": round(flat_ratio, 4),
        "gray_std": round(gray_std, 2),
    }

    # Screenshots / UI graphics have large exact-flat areas and minimal foliage
    if flat_ratio > 0.70 and green_ratio < 0.12:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="screenshot_or_synthetic_graphic",
            metrics=metrics,
        )

    # Human faces / skin-dominant photos without meaningful foliage
    if skin_ratio >= 0.22 and green_ratio < 0.10:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="skin_or_portrait_detected",
            metrics=metrics,
        )

    # Clearly non-leaf photographs (buildings, vehicles, animals, unrelated objects)
    if green_ratio < 0.05 and foliage_ratio < 0.12:
        return LeafValidationResult(
            status="invalid_image",
            message=INVALID_LEAF_MESSAGE,
            reason="insufficient_foliage_color",
            metrics=metrics,
        )

    # Extremely blurry images (even if greenish) cannot be reliably diagnosed
    if lap_var < 25.0:
        return LeafValidationResult(
            status="uncertain_image",
            message=UNCERTAIN_IMAGE_MESSAGE,
            reason="image_too_blurry",
            metrics=metrics,
        )

    # Clear leaf criteria: healthy green or diseased leaf with central foliage
    has_leaf_color = green_ratio >= 0.12 or (
        green_ratio >= 0.07 and foliage_ratio >= 0.22
    )
    if has_leaf_color and center_foliage >= 0.08 and skin_ratio < 0.35:
        return LeafValidationResult(
            status="valid_leaf",
            message="",
            reason="valid_leaf_foliage",
            metrics=metrics,
        )

    return LeafValidationResult(
        status="uncertain_image",
        message=UNCERTAIN_IMAGE_MESSAGE,
        reason="borderline_foliage_signal",
        metrics=metrics,
    )
