---
name: ControlNet Composition
description: >
  Recompose a scene around an edge structure from a reference image using
  dev-controlnet-canny and --control-image. Use when you need strict
  compositional control that text prompts alone cannot provide.
---

# ControlNet Composition

## When to use

You need to lock in a specific compositional structure — pose, object
arrangement, architectural silhouette — and then generate new content
around it. ControlNet Canny extracts edge maps from a reference and
constrains the model to follow that structure.

Use this instead of Redux when you want **structure preservation**, not
style transfer.

## Core technique

**Model:** `dev-controlnet-canny` (20 steps, guidance 4.0)

The key parameter is `--controlnet-strength` (0.0–1.0):
- `0.4–0.55`: loose — suggestion of structure, more creative freedom
- `0.60–0.75`: standard — structure clear but not rigid
- `0.80–1.0`: tight — edges dominate; use for exact pose replication

```bash
# Recompose a product shot around an existing structural reference
xflux image "ceramic vase, minimalist white background, studio lighting" \
  --model dev-controlnet-canny \
  --control-image product-outline.png \
  --controlnet-strength 0.65 \
  --width 1536 --height 1536 \
  --steps 20 --guidance 4.0

# Pose-guided portrait — provide a silhouette/pose reference
xflux image "cyberpunk warrior, neon lights, dramatic atmosphere" \
  --model dev-controlnet-canny \
  --control-image pose-reference.png \
  --controlnet-strength 0.72 \
  --width 1152 --height 1536 \
  --seed 42

# Loose structural suggestion — architectural layout
xflux image "cozy coffee shop interior, warm light, afternoon" \
  --model dev-controlnet-canny \
  --control-image floor-plan-sketch.png \
  --controlnet-strength 0.50 \
  --width 1920 --height 1080
```

## Preparing control images

The `--control-image` should be:
- A photo of the subject (Canny extracts edges automatically)
- A hand-drawn outline or sketch
- An architectural drawing or floor plan
- A silhouette or mask

For best results, the control image and output should share the same
aspect ratio (or you can crop/resize before passing it in).

## Combining with a preset

```bash
# Photographer product preset + ControlNet structure
xflux image "glass perfume bottle, luxury editorial look" \
  --preset photographer-product \
  --model dev-controlnet-canny \
  --control-image bottle-edges.png \
  --controlnet-strength 0.68
```

Note: when you explicitly pass `--model dev-controlnet-canny`, that overrides
any model set by `--preset`.

## Calibration workflow

1. Start at `--controlnet-strength 0.65` — reasonable balance
2. If control structure is barely visible, increase to 0.78
3. If the image looks too constrained and sterile, lower to 0.50
4. Always use `--seed 42` during calibration; vary seed only after locking strength

## Source-verified commands

- `--model dev-controlnet-canny` — `src/xgen/model_registry.py` line 228
- `--control-image` — `src/xgen/cli.py` (image command, `control_image` parameter)
- `--controlnet-strength` — `src/xgen/cli.py` (image command, `controlnet_strength` parameter)
- `--preset photographer-product` — `src/xgen/presets/builtin/photographer-product/`
