"""Small, testable image helpers shared by the API and the dashboard."""

import io

from PIL import Image, ImageOps


def decode_rgb(image_bytes: bytes) -> Image.Image:
    """Decode bytes to RGB, honouring the camera's EXIF orientation."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def resize_image_max_800(image_bytes: bytes, max_px: int = 800) -> bytes:
    """Shrink to at most ``max_px`` on the long side, as JPEG, EXIF-corrected."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
