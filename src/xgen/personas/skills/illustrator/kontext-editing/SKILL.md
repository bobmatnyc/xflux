---
name: Kontext Editing
description: >
  Apply targeted instruction-based edits to an existing illustration using
  dev-kontext and --image, without needing to paint a mask. Use when you
  want to change palette, swap props, adjust costume, or alter atmosphere.
---

# Kontext Editing

## When to use

`dev-kontext` accepts a source image and a text instruction, then applies
the change without requiring a mask. It understands the image structure and
makes targeted edits.

Use Kontext when:
- You want to change something but the region is hard to mask
- The change spans multiple areas (e.g. "change the lighting to blue-hour")
- You want a palette shift, weather change, or style refinement

Use `dev-fill` instead when you want to regenerate a clearly bounded region
(background swap, specific object replacement). See the `fill-inpaint` skill.

## Core technique

**Model:** `dev-kontext` (28 steps)
**Flags:** `--image <source>` (required), `--guidance` controls adherence

```bash
# Palette change — shift mood without touching content
xflux image "change the overall colour palette to warm amber and burnt orange" \
  --model dev-kontext \
  --image base-illustration.png \
  --guidance 3.5 \
  --seed 42

# Weather/atmosphere edit
xflux image "change the background to a stormy night sky with lightning" \
  --model dev-kontext \
  --image daylight-scene.png \
  --guidance 3.0

# Costume change
xflux image "change the character's outfit to a flowing red silk dress" \
  --model dev-kontext \
  --image character-render.png \
  --guidance 3.5

# Add weather effect
xflux image "add heavy falling snow to the scene" \
  --model dev-kontext \
  --image outdoor-scene.png \
  --guidance 2.5

# Subtle refinement — lower guidance gives model more latitude
xflux image "soften the facial features slightly, make the expression more contemplative" \
  --model dev-kontext \
  --image portrait.png \
  --guidance 2.0 \
  --seed 77
```

## Guidance calibration

`--guidance` controls how literally the model follows the instruction:
- `2.0–2.5`: loose interpretation — subtle, blended edits
- `3.0–3.5`: standard — clear change, faithful to source structure
- `4.0–5.0`: strong — aggressive change; watch for artefacts

Start at `--guidance 3.0` and adjust based on how dramatic the edit needs
to be. More destructive changes (total lighting overhaul) need lower guidance;
precise spot fixes (change one element) need higher guidance.

## Iterative editing loop

Kontext edits can be chained — use the output of one edit as the input to
the next. Keep `--seed` consistent to reduce structural drift:

```bash
# Step 1: change background
xflux image "change background to a rain-soaked city alley at night" \
  --model dev-kontext \
  --image illustration-v1.png \
  --guidance 3.0 --seed 42

# Step 2: adjust lighting on the character to match the new background
xflux image "adjust character lighting to match the rainy night scene, blue-tinted shadows" \
  --model dev-kontext \
  --image illustration-v2.png \
  --guidance 2.5 --seed 42
```

## Source-verified commands

- `--model dev-kontext` — `src/xgen/model_registry.py` line 288
- `--image` — `src/xgen/cli.py` (image command, `image` parameter)
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
