"""Synthetic capture images, generated per test rather than committed as binaries.

Each image is a textured greyscale-ish photo built from a seed, so two seeds give unrelated
views, the same seed gives a near-duplicate, and a Gaussian blur gives a soft frame.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

MAIN_LENS = {
    "make": "Google",
    "model": "Pixel 10a",
    "lens_model": "Pixel 10a back camera 4.38mm f/1.7",
    "focal": 4.38,
    "focal_35mm": 25,
}
ULTRA_WIDE_LENS = {
    "make": "Google",
    "model": "Pixel 10a",
    "lens_model": "Pixel 10a back camera 1.95mm f/2.2",
    "focal": 1.95,
    "focal_35mm": 13,
}

# A real, minimal MP4 start: an `ftyp` box followed by filler standing in for the video.
FAKE_MP4 = (
    b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00\x00\x00\x08free" + bytes(200)
)
MOTION_XMP = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
    b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description xmlns:GCamera="http://ns.google.com/photos/1.0/camera/" '
    b'GCamera:MotionPhoto="1" GCamera:MotionPhotoVersion="1"/></rdf:RDF></x:xmpmeta>'
)

BASE_TIME = datetime(2026, 10, 21, 7, 40, 0)


def textured(seed: int, size: tuple[int, int]) -> np.ndarray:
    """Low-frequency blobs plus fine detail, so blur visibly lowers sharpness."""
    rng = np.random.default_rng(seed)
    w, h = size
    coarse = Image.fromarray(rng.integers(0, 256, (h // 16, w // 16), dtype=np.uint8))
    coarse = coarse.resize((w, h), Image.Resampling.BICUBIC)
    fine = rng.normal(0, 25, (h, w))
    return np.clip(np.asarray(coarse, dtype=np.float64) * 0.7 + 40 + fine, 0, 255)


ImageFactory = Callable[..., Path]
