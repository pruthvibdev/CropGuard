"""EXIF orientation is applied before any resizing (item 17)."""

import io

import pytest
from PIL import Image

from app.services.image_utils import decode_rgb, resize_image_max_800


def _rotated_jpeg() -> bytes:
    """A 10x20 image whose EXIF says 'rotate 90 CW' (orientation 6)."""
    image = Image.new("RGB", (10, 20), (40, 90, 40))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    image.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


@pytest.mark.unit
def test_decode_applies_exif_orientation():
    image = decode_rgb(_rotated_jpeg())
    assert image.size == (20, 10)


@pytest.mark.unit
def test_dashboard_resize_applies_exif_orientation():
    resized = Image.open(io.BytesIO(resize_image_max_800(_rotated_jpeg())))
    assert resized.size == (20, 10)


@pytest.mark.unit
def test_non_image_bytes_are_rejected():
    with pytest.raises(Exception):
        decode_rgb(b"not an image")
