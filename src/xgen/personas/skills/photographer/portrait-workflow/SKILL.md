---
name: Portrait Workflow
description: >
  End-to-end session for a high-quality portrait: fast seed exploration
  with zimage-turbo, composition refinement with dev, targeted retouching
  with dev-fill or dev-kontext. Use for any portrait-grade output.
---

# Portrait Workflow

## When to use

A complete session from initial concept to publication-ready frame. Follow
this workflow for portrait, headshot, editorial, and product photography —
any work where a single high-quality frame is the goal.

## Stage 1 — Seed exploration (zimage-turbo)

Cheaply sweep seeds to find a composition you like before committing to
the full dev model. Aim for 4–6 seeds.

```bash
for seed in 100 200 300 400 500 600; do
  xflux image "woman, early morning light, soft focus, 85mm lens" \
    --model zimage-turbo \
    --width 576 --height 768 \
    --seed "$seed"
done
```

Or use the `photographer-street` preset (zimage-turbo, 1024×1024):
```bash
xflux image "candid portrait, café terrace, morning light" \
  --preset photographer-street \
  --seed 42
```

## Stage 2 — Composition draft (dev, portrait preset)

Pick your best seed from Stage 1. Refine the prompt and render at full
resolution with `dev`.

```bash
# Golden-hour portrait (1152×1536)
xflux image "woman in park, golden hour backlight, 85mm portrait lens, bokeh, cinematic" \
  --preset photographer-golden-hour \
  --seed 200 \
  --steps 25

# Studio portrait (1152×1536)
xflux image "executive headshot, three-point studio lighting, neutral grey background" \
  --preset photographer-studio-portrait \
  --seed 200
```

## Stage 3 — Style transfer (optional)

If you have a reference photograph for mood, add `--style-ref`:

```bash
xflux image "woman in park, golden hour backlight" \
  --preset photographer-golden-hour \
  --style-ref reference-mood.jpg \
  --redux-strength 0.72 \
  --seed 200
```

## Stage 4 — Targeted retouch

**Option A — dev-fill (mask-based):** Replace a specific region (background,
clothing, hair). Create a white mask over the region to regenerate.

```bash
# Swap background: white mask over background area
xflux image "lush botanical garden, soft sunlight" \
  --model dev-fill \
  --image stage2-output.png \
  --mask background-mask.png
```

**Option B — dev-kontext (instruction-based):** Edit without a mask. Works
well for colour changes, style adjustments, and object modifications.

```bash
# Change jacket colour — no mask needed
xflux image "change the jacket to a deep navy blue" \
  --model dev-kontext \
  --image stage2-output.png \
  --guidance 3.0
```

## Quick-reference presets

| Preset | Model | Dims | Best for |
|---|---|---|---|
| `photographer-golden-hour` | `dev`, 25 steps | 1152×1536 | Warm outdoor portraits |
| `photographer-studio-portrait` | `dev`, 20 steps | 1152×1536 | Studio and headshots |
| `photographer-street` | `zimage-turbo`, 4 steps | 1024×1024 | Seed exploration |
| `photographer-product` | `dev`, 20 steps | 1536×1536 | Products and objects |

## Source-verified commands

- `--preset photographer-golden-hour` — `src/xgen/presets/builtin/photographer-golden-hour/`
- `--preset photographer-studio-portrait` — `src/xgen/presets/builtin/photographer-studio-portrait/`
- `--preset photographer-street` — `src/xgen/presets/builtin/photographer-street/`
- `--preset photographer-product` — `src/xgen/presets/builtin/photographer-product/`
- `--model dev-fill` — `src/xgen/model_registry.py` line 269
- `--model dev-kontext` — `src/xgen/model_registry.py` line 288
- `--style-ref` / `--redux-strength` — `src/xgen/cli.py` (image command)
