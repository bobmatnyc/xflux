"""Generate the xflux app icon source PNG (packaging/desktop-app/icon-1024.png).

Why: The .icns app icon needs a single crisp 1024x1024 source image. Hand-authoring
     that in a raster editor isn't reproducible or reviewable; a small deterministic
     script (committed alongside its output) means the exact mark can be regenerated
     or tweaked by editing constants below, with no external rasterizer dependency
     (Pillow + numpy are already project dependencies).
What: Draws the brand mark — a gradient "X" glyph with trailing motion-dashes,
      matching src/xgen/lightbox/static/favicon.svg's proportions and gradient
      stops (#2f6bff -> #8b3cf0 -> #e24bf2) — centered on a dark (#0a0b14) rounded
      square, at 4x supersampling for clean anti-aliased edges, then downsamples to
      1024x1024 and writes icon-1024.png next to this script.
Test: Run `uv run python packaging/desktop-app/make_icon.py` and visually inspect
      the resulting icon-1024.png (no automated test — this is a design tool, not
      shipped application code covered by `make check`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Coordinate system matches favicon.svg's 64x64 viewBox so the two marks stay
# visually consistent; SCALE maps that space onto the render canvas.
BASE = 64
SUPERSAMPLE = 4096  # 4x final 1024 output, downsampled at the end for AA.
SCALE = SUPERSAMPLE / BASE
FINAL_SIZE = 1024

# macOS app icons leave a transparent safe-area margin around the artwork —
# the rounded-square content occupies ~80% of the canvas (Apple's icon grid:
# ~824px of a 1024px canvas), not the full edge-to-edge bleed. Without this,
# the icon's opaque content reaches the canvas edges and renders visibly
# larger than neighboring Dock icons that follow the convention.
CONTENT_FRACTION = 824 / 1024

BG_COLOR = (0x0A, 0x0B, 0x14, 255)
BG_CORNER_RADIUS = 13.0  # favicon units; ~20% of canvas, standard macOS squircle feel.

GRADIENT_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.0, (0x2F, 0x6B, 0xFF)),
    (0.5, (0x8B, 0x3C, 0xF0)),
    (1.0, (0xE2, 0x4B, 0xF2)),
]
GRADIENT_LINE = (4.0, 6.0, 60.0, 58.0)  # x1, y1, x2, y2 in favicon units.

# X strokes: two round-capped lines, bolder than the favicon's 9-unit stroke
# so the glyph reads clearly at 16px after macOS downsampling.
STROKE_WIDTH = 10.5
STROKE_LINES = [
    ((12.5, 12.5), (36.5, 51.5)),
    ((12.5, 51.5), (36.5, 12.5)),
]

# Trailing motion-dashes (x, y, w, h, corner_radius): a fading speed-line
# motif to the right of the X, monotonically shrinking to read as motion.
# Held clear of the X's stroke end-caps (x >= 44) so the glyph and the
# dashes stay visually separate rather than fusing into one blob.
DASHES = [
    (44.0, 10.0, 14.0, 5.4, 2.7),
    (47.0, 19.6, 11.0, 5.4, 2.7),
    (49.5, 29.2, 8.5, 5.4, 2.7),
    (51.5, 38.8, 6.5, 5.4, 2.7),
    (53.0, 48.4, 5.0, 5.4, 2.7),
]


def _u(v: float) -> float:
    """Convert a favicon-unit coordinate to a supersampled canvas pixel."""
    return v * SCALE


def make_gradient(size: int, line: tuple[float, float, float, float]) -> Image.Image:
    """Render an RGB linear gradient across `line` (in favicon units).

    Why: Pillow has no built-in multi-stop linear gradient primitive; numpy lets
         this be computed as one vectorized projection instead of a Python loop
         over ~4M supersampled pixels.
    What: Projects every pixel onto the vector (x1,y1)->(x2,y2), clamps the
          projection to [0, 1], and interpolates GRADIENT_STOPS along it.
    Test: See module docstring — visual inspection of icon-1024.png.
    """
    x1, y1, x2, y2 = (_u(v) for v in line)
    xs, ys = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    t = ((xs - x1) * dx + (ys - y1) * dy) / length_sq
    t = np.clip(t, 0.0, 1.0)

    channels = []
    for c in range(3):
        values = np.zeros_like(t)
        for (o0, col0), (o1, col1) in zip(GRADIENT_STOPS, GRADIENT_STOPS[1:], strict=False):
            span = max(o1 - o0, 1e-9)
            local_t = np.clip((t - o0) / span, 0.0, 1.0)
            segment = col0[c] + (col1[c] - col0[c]) * local_t
            mask = (t >= o0) & (t <= o1)
            values = np.where(mask, segment, values)
        channels.append(values)

    rgb = np.stack(channels, axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def make_mark_mask(size: int) -> Image.Image:
    """Render the X-glyph + motion-dashes as a white-on-black alpha mask."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)

    stroke_px = STROKE_WIDTH * SCALE
    for (x1, y1), (x2, y2) in STROKE_LINES:
        p1, p2 = (_u(x1), _u(y1)), (_u(x2), _u(y2))
        draw.line([p1, p2], fill=255, width=round(stroke_px))
        r = stroke_px / 2
        for px, py in (p1, p2):
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)

    for x, y, w, h, rx in DASHES:
        box = [_u(x), _u(y), _u(x + w), _u(y + h)]
        draw.rounded_rectangle(box, radius=rx * SCALE, fill=255)

    return mask


def make_background(size: int) -> Image.Image:
    """Render the dark rounded-square tile, transparent outside its corners."""
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(bg)
    draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=_u(BG_CORNER_RADIUS), fill=BG_COLOR)
    return bg


def build_icon() -> Image.Image:
    """Compose background + gradient-filled mark, then downsample for AA.

    The mark and background are drawn full-bleed (as before) at supersample
    resolution, then the whole composition is scaled down to CONTENT_FRACTION
    of the final canvas and centered on a transparent 1024x1024 canvas — this
    adds the macOS safe-area margin without redrawing or restyling the glyph.
    """
    size = SUPERSAMPLE
    background = make_background(size)
    gradient = make_gradient(size, GRADIENT_LINE).convert("RGBA")
    mark_mask = make_mark_mask(size)

    composed = Image.composite(gradient, background, mark_mask)

    content_size = round(FINAL_SIZE * CONTENT_FRACTION)
    content = composed.resize((content_size, content_size), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (FINAL_SIZE, FINAL_SIZE), (0, 0, 0, 0))
    offset = (FINAL_SIZE - content_size) // 2
    canvas.alpha_composite(content, (offset, offset))
    return canvas


def main() -> None:
    icon = build_icon()
    out_path = Path(__file__).parent / "icon-1024.png"
    icon.save(out_path)
    print(f"Wrote {out_path} ({icon.size[0]}x{icon.size[1]})")


if __name__ == "__main__":
    main()
