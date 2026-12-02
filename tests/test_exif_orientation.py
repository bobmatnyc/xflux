"""Regression tests: EXIF Orientation must be honored at pixel-ingest sites.

Why: Photos that carry an EXIF `Orientation` tag (e.g. a portrait shot stored as
     a landscape raster + `Orientation=6`) were coming out rotated 90° / sideways
     through the Improve/develop flow, because pixel-ingest sites called
     `Image.open(...)` without `ImageOps.exif_transpose()`. This bakes the raw
     (mis-oriented) raster into the array, and every downstream stage inherits it.
What: Synthesize a small in-memory JPEG whose raster is LANDSCAPE (60w x 40h) with
     `Orientation=6` ("rotate 90° CW to display" → displays as 40w x 60h portrait).
     Assert both ingest sites produce upright/portrait output:
       - `_load_source` → array shape (60, 40, 3) i.e. tall (height > width).
       - `_make_thumbnail` → a thumbnail taller than it is wide.
Test: This module IS the test. Fully offline — no network, no models, no RAW.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from xgen.develop.pipeline import _load_source
from xgen.lightbox.app import _make_thumbnail


def _write_landscape_jpeg_orientation6(path: Path) -> None:
    """Write a 60x40 (landscape) JPEG tagged EXIF Orientation=6.

    Orientation=6 means "the camera was rotated 90° CW; rotate the stored raster
    90° CW to display it upright" — so a 60(w)x40(h) raster should display as a
    40(w)x60(h) portrait image.
    """
    # Landscape raster: width=60, height=40. Distinct halves so a real (not just
    # shape-based) rotation would also be detectable if ever needed.
    raster = np.zeros((40, 60, 3), dtype=np.uint8)
    raster[:, :30] = (200, 0, 0)  # left half red
    raster[:, 30:] = (0, 0, 200)  # right half blue
    img = Image.fromarray(raster, mode="RGB")

    exif = Image.Exif()
    exif[0x0112] = 6  # 0x0112 == Orientation tag; 6 == rotate 90° CW to display
    img.save(path, format="JPEG", exif=exif, quality=95)


def test_load_source_honors_exif_orientation(tmp_path: Path) -> None:
    """_load_source returns an upright (portrait) array for an Orientation=6 JPEG.

    Without exif_transpose the array would be (40, 60, 3) — the raw landscape
    raster. With the fix it is (60, 40, 3) — upright portrait.
    """
    src = tmp_path / "portrait_tagged_landscape.jpg"
    _write_landscape_jpeg_orientation6(src)

    arr = _load_source(src)

    height, width = arr.shape[0], arr.shape[1]
    assert arr.shape == (60, 40, 3), (
        f"expected upright portrait (60, 40, 3), got {arr.shape}; "
        "EXIF Orientation was not applied at ingest"
    )
    assert height > width, "ingested array must be taller than wide (portrait)"


def test_make_thumbnail_honors_exif_orientation(tmp_path: Path) -> None:
    """_make_thumbnail produces a portrait (taller-than-wide) thumbnail.

    Without exif_transpose the thumbnail would be landscape (wider than tall),
    mismatching the browser-rendered upright full image.
    """
    src = tmp_path / "portrait_tagged_landscape_thumb.jpg"
    _write_landscape_jpeg_orientation6(src)

    thumb_path = _make_thumbnail(src, size=256)

    with Image.open(thumb_path) as thumb:
        width, height = thumb.size

    assert height > width, (
        f"expected portrait thumbnail (height > width), got {width}x{height}; "
        "EXIF Orientation was not applied before thumbnailing"
    )
