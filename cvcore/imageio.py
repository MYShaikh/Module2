"""
Image loading helpers.

Smartphones usually store photos in the sensor's native (landscape) orientation
and record the way the phone was held in an EXIF "Orientation" tag. OpenCV's
cv2.imread ignores some of those tags while browsers honour them, so the same
photo can appear rotated depending on who opens it. That would silently break
calibration (the intrinsic matrix K is tied to a specific pixel grid).

Every image in this project therefore goes through `load_image`, which applies
the EXIF orientation with Pillow *before* converting to an OpenCV array. As
long as calibration and measurement photos are both loaded this way, their
pixel grids agree.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # iPhones save HEIC by default; pillow-heif lets Pillow open those files
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # optional dependency
    pass

ImageSource = Union[str, Path, bytes, bytearray]


def load_image(source: ImageSource) -> np.ndarray:
    """Load an image file (path or raw bytes) as a BGR uint8 array, EXIF-upright."""
    if isinstance(source, (bytes, bytearray)):
        pil = Image.open(io.BytesIO(source))
    else:
        pil = Image.open(str(source))
    pil = ImageOps.exif_transpose(pil)  # apply phone rotation tag
    pil = pil.convert("RGB")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def to_jpeg_bytes(img_bgr: np.ndarray, max_dim: int | None = None, quality: int = 90) -> bytes:
    """Encode a BGR image as JPEG, optionally downscaling so the longest side <= max_dim."""
    if max_dim is not None:
        h, w = img_bgr.shape[:2]
        s = max_dim / max(h, w)
        if s < 1.0:
            img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
