---
name: Style Reference Transfer
description: >
  Transfer the mood, colour palette, and lighting of a reference photograph
  to a new generation using FLUX Redux (--style-ref). Use when you have a
  photo whose look you want to replicate without copying its content.
---

# Style Reference Transfer

## When to use

You have a reference photograph whose mood, colour grading, or light quality
you want to carry into a new subject. FLUX Redux reads the style embedding
from the reference and blends it with your text prompt.

This is different from img2img (`--image --strength`): Redux transfers
**style**, not structure. Use Redux for mood/palette; use img2img for
compositional evolution.

## Core technique

**Model:** `dev` (20-25 steps, guidance 3.5)

The key parameter is `--redux-strength` (0.0–1.0):
- `0.5–0.65`: subtle tint — text prompt dominates
- `0.70–0.85`: strong mood transfer — sweet spot for most work
- `0.90+`: reference dominates; text prompt fades

```bash
# Basic style transfer
xflux image "portrait of a woman in a city at dusk" \
  --model dev \
  --style-ref reference-golden-hour.jpg \
  --redux-strength 0.75 \
  --width 1152 --height 1536 \
  --steps 25 --guidance 3.5 \
  --seed 42

# Lighter touch — text prompt still clearly dominant
xflux image "product shot, olive oil bottle on stone surface" \
  --model dev \
  --style-ref moody-warm-ref.jpg \
  --redux-strength 0.60 \
  --width 1536 --height 1536

# Heavy mood transfer — reference palette drives the image
xflux image "city street at night, rainy" \
  --model dev \
  --style-ref noir-film-still.jpg \
  --redux-strength 0.82 \
  --width 1920 --height 816
```

## Combining with a preset

Presets in the `photographer` tier already set model, steps, and dimensions.
Add `--style-ref` on top:

```bash
# photographer-golden-hour preset + a specific reference
xflux image "landscape, misty mountains" \
  --preset photographer-golden-hour \
  --style-ref warm-ref.jpg \
  --redux-strength 0.72
```

## Multiple references

Pass `--style-ref` multiple times to average two reference styles:

```bash
xflux image "editorial portrait" \
  --model dev \
  --style-ref ref1.jpg \
  --style-ref ref2.jpg \
  --redux-strength 0.70 \
  --width 1152 --height 1536
```

## Calibration workflow

1. Start at `--redux-strength 0.70` with `--seed 42`
2. If text prompt feels lost, reduce to 0.55–0.65
3. If reference mood is too faint, increase to 0.80–0.85
4. Lock in the strength, then vary seed for composition diversity

## Source-verified commands

- `--style-ref` — `src/xgen/cli.py` (image command, `style_ref` parameter)
- `--redux-strength` — `src/xgen/cli.py` (image command, `redux_strength` parameter)
- `--model dev` — `src/xgen/model_registry.py` line 105 ("dev")
- `--preset photographer-golden-hour` — `src/xgen/presets/builtin/photographer-golden-hour/`
