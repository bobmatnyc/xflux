---
name: ControlNet from Sketch
description: >
  Turn a hand-drawn sketch, scan, or line-art into a finished illustration
  using dev-controlnet-canny and --control-image. Use when you want to preserve
  the exact composition of a drawing while the model fills in rendering.
---

# ControlNet from Sketch

## When to use

You have a drawing whose *lines* you want to keep — a thumbnail, an inked
sketch, a scanned doodle, an architectural lineart — and you want the model
to honour that structure while painting the final image. Canny ControlNet
extracts edges from your control image and constrains generation to them.

Model: `dev-controlnet-canny` (`supports_controlnet=True`). Note this model
has `default_guidance=4.0` and **does not support a user-side negative
prompt** (`supports_negative_prompt=False`).

## Core technique

```bash
# Render a sketch into a finished illustration, preserving the linework
xflux image "a fantasy treehouse village, lush foliage, warm lantern light,
  detailed digital illustration" \
  --model dev-controlnet-canny \
  --control-image hand-sketch.png \
  --controlnet-strength 0.7 \
  --steps 20 --guidance 4.0 --seed 42
```

`--control-image` is the path to your sketch/line-art. `--controlnet-strength`
is a 0.0–1.0 float controlling how tightly the output adheres to the edges.

## Controlnet-strength calibration

| Range | Effect | Use when |
|---|---|---|
| 0.40–0.55 | Loose — lines guide, model improvises | Rough thumbnails |
| 0.60–0.75 | Balanced — clear structure, painterly fill | Default starting point |
| 0.80–0.90 | Tight — output hugs every line | Precise inked art / layouts |

Start at `0.7`. Raise toward `0.9` if the model drifts from your composition;
lower toward `0.4` if the result feels stiff or traced.

```bash
# Loose — let the model interpret a rough thumbnail
xflux image "a sweeping mountain vista at dawn, epic concept art" \
  --model dev-controlnet-canny --control-image thumbnail.png \
  --controlnet-strength 0.45 --steps 20 --guidance 4.0 --seed 7

# Tight — faithfully render clean inked line-art
xflux image "a mechanical dragon, intricate clockwork plating" \
  --model dev-controlnet-canny --control-image inked-lineart.png \
  --controlnet-strength 0.88 --steps 20 --guidance 4.0 --seed 7
```

## Preparing the control image

- Clean, high-contrast lines give the cleanest Canny edges. Scan at decent
  resolution and boost contrast before feeding it in.
- Busy shading can produce noisy edges — prefer line-dominant input.
- The control image defines composition; your text prompt defines subject
  matter, palette, and rendering style.

## No negative prompt

Because `dev-controlnet-canny` has `supports_negative_prompt=False`, steer
*away* from unwanted elements through positive phrasing in the prompt itself
(e.g. "clean background, single subject") rather than a negative prompt.

## Related skills

- To direct the color scheme of the rendered output, see `color-palette`.
- To iterate further on the result with denoising control, see
  `img2img-iteration`.
- To keep a recurring character on-model across sketches, see
  `character-consistency`.

## Source-verified commands

- `--model dev-controlnet-canny` (supports_controlnet, no negative prompt) —
  `src/xgen/model_registry.py` line 228
- `--control-image` — `src/xgen/cli.py` (image command, `control_image` parameter)
- `--controlnet-strength` (0.0–1.0) — `src/xgen/cli.py` (image command)
- `--guidance` (default 4.0) — `src/xgen/cli.py` (image command, `guidance` parameter)
