"""
Unit tests for the Leaf Image Validation service.

Tests healthy/diseased leaf images, non-leaf images (faces, animals, buildings/vehicles,
random objects, screenshots, blank images), and unclear/extremely blurry images.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.services.leaf_validator import (
    INVALID_LEAF_MESSAGE,
    UNCERTAIN_IMAGE_MESSAGE,
    validate_leaf_image,
)

DEMO_DIR = Path("data/demo_images")


def _to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_textured_leaf(
    base_rgb: tuple[int, int, int],
    lesion_rgb: tuple[int, int, int] | None = None,
    seed: int = 42,
) -> Image.Image:
    """Create a realistic textured leaf image on a neutral soil/shadow background."""
    rng = np.random.default_rng(seed)
    arr = np.full((224, 224, 3), [70, 62, 54], dtype=np.int16)
    yy, xx = np.ogrid[:224, :224]
    # Elliptical leaf mask in the center
    leaf_mask = ((xx - 112) / 72.0) ** 2 + ((yy - 112) / 88.0) ** 2 <= 1.0
    noise = rng.integers(-18, 19, size=(224, 224, 3))
    arr[leaf_mask] = np.array(base_rgb, dtype=np.int16) + noise[leaf_mask]
    # Add midrib and lateral veins for natural leaf texture
    midrib = leaf_mask & (np.abs(xx - 112) <= 2)
    arr[midrib] = np.array([base_rgb[0] + 25, min(255, base_rgb[1] + 25), base_rgb[2] + 15])
    if lesion_rgb is not None:
        spot1 = ((xx - 95) ** 2 + (yy - 100) ** 2) <= 18**2
        spot2 = ((xx - 130) ** 2 + (yy - 125) ** 2) <= 15**2
        arr[spot1 | spot2] = np.array(lesion_rgb, dtype=np.int16) + noise[spot1 | spot2] // 2
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.unit
def test_valid_healthy_and_diseased_tomato_demo_leaves():
    healthy_bytes = (DEMO_DIR / "demo_healthy_tomato.jpg").read_bytes()
    diseased_bytes = (DEMO_DIR / "demo_early_blight_tomato.jpg").read_bytes()

    res_h = validate_leaf_image(healthy_bytes)
    assert res_h.status == "valid_leaf"

    res_d = validate_leaf_image(diseased_bytes)
    assert res_d.status == "valid_leaf"


@pytest.mark.unit
def test_valid_potato_and_pepper_leaves():
    potato_leaf = _make_textured_leaf((58, 128, 44), lesion_rgb=(135, 110, 42), seed=7)
    pepper_leaf = _make_textured_leaf((40, 118, 38), seed=11)

    assert validate_leaf_image(_to_jpeg_bytes(potato_leaf)).status == "valid_leaf"
    assert validate_leaf_image(_to_jpeg_bytes(pepper_leaf)).status == "valid_leaf"


@pytest.mark.unit
def test_rejects_human_face_skin_portrait():
    rng = np.random.default_rng(1)
    arr = np.full((224, 224, 3), [210, 215, 220], dtype=np.int16)
    yy, xx = np.ogrid[:224, :224]
    face = ((xx - 112) / 60.0) ** 2 + ((yy - 112) / 76.0) ** 2 <= 1.0
    arr[face] = np.array([216, 162, 132]) + rng.integers(-8, 9, size=(224, 224, 3))[face]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    res = validate_leaf_image(_to_jpeg_bytes(img))
    assert res.status == "invalid_image"
    assert res.message == INVALID_LEAF_MESSAGE


@pytest.mark.unit
def test_rejects_animal_building_vehicle_and_object():
    rng = np.random.default_rng(2)
    # Animal (warm brown/tan fur texture)
    animal = Image.fromarray(
        np.clip(np.array([155, 112, 78]) + rng.integers(-25, 26, (224, 224, 3)), 0, 255).astype(np.uint8)
    )
    assert validate_leaf_image(_to_jpeg_bytes(animal)).status == "invalid_image"

    # Building / vehicle (concrete/steel gray + blue sky)
    building = Image.new("RGB", (224, 224), (120, 175, 230))
    draw = ImageDraw.Draw(building)
    draw.rectangle([40, 60, 185, 220], fill=(135, 138, 142), outline=(70, 72, 75), width=3)
    for wy in range(75, 200, 30):
        for wx in range(55, 175, 30):
            draw.rectangle([wx, wy, wx + 18, wy + 18], fill=(60, 90, 120))
    assert validate_leaf_image(_to_jpeg_bytes(building)).status == "invalid_image"

    # Random object (red mug/ball on wooden table)
    obj = Image.new("RGB", (224, 224), (140, 100, 70))
    draw_obj = ImageDraw.Draw(obj)
    draw_obj.ellipse([60, 60, 164, 164], fill=(210, 45, 45))
    assert validate_leaf_image(_to_jpeg_bytes(obj)).status == "invalid_image"


@pytest.mark.unit
def test_rejects_blank_screenshot_and_corrupt_images():
    blank_white = Image.new("RGB", (224, 224), (255, 255, 255))
    blank_black = Image.new("RGB", (224, 224), (5, 5, 5))
    assert validate_leaf_image(_to_jpeg_bytes(blank_white)).status == "invalid_image"
    assert validate_leaf_image(_to_jpeg_bytes(blank_black)).status == "invalid_image"

    # Screenshot-like UI (mostly flat light background with dark header bar)
    screenshot = Image.new("RGB", (224, 224), (245, 247, 250))
    draw = ImageDraw.Draw(screenshot)
    draw.rectangle([0, 0, 224, 36], fill=(32, 41, 56))
    draw.rectangle([20, 60, 200, 90], fill=(220, 225, 232))
    assert validate_leaf_image(_to_jpeg_bytes(screenshot)).status == "invalid_image"

    # Corrupt / non-image bytes
    assert validate_leaf_image(b"not an image at all").status == "invalid_image"


@pytest.mark.unit
def test_rejects_extremely_blurry_image_as_uncertain():
    leaf = _make_textured_leaf((55, 132, 42), seed=99)
    blurry_leaf = leaf.filter(ImageFilter.GaussianBlur(radius=14))

    res = validate_leaf_image(_to_jpeg_bytes(blurry_leaf))
    assert res.status == "uncertain_image"
    assert res.message == UNCERTAIN_IMAGE_MESSAGE
