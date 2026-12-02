---
name: Fill Inpaint
description: >
  Replace a bounded region in an existing illustration using dev-fill with
  --image and --mask. Use for background swaps, prop replacement, anatomy
  fixes, and any edit where the target region can be masked.
---

# Fill Inpaint

## When to use

`dev-fill` regenerates a masked region of an image while preserving
everything outside the mask. The mask is a greyscale image:
- **White** = area to regenerate
- **Black** = area to preserve

Use Fill when:
- You have a clearly bounded region to replace (background, clothing, object)
- The target region is easy to paint as a mask
- You want to extend the canvas (outpainting with a mask at the edge)

Use `dev-kontext` instead when the edit is structural (palette, atmosphere)
and a mask would be difficult to define precisely. See the `kontext-editing`
skill.

## Core technique

**Model:** `dev-fill` (50 steps)
**Required flags:** `--image <source>`, `--mask <mask>`

```bash
# Background swap — mask covers the background (white), character is black
xflux image "lush tropical rainforest, afternoon dappled light, vibrant green" \
  --model dev-fill \
  --image portrait.png \
  --mask background-mask.png \
  --seed 42

# Clothing replacement — white mask over the garment only
xflux image "same character wearing a tailored charcoal grey suit" \
  --model dev-fill \
  --image character.png \
  --mask garment-mask.png

# Prop swap — replace an object in the hand
xflux image "the character is holding a glowing magical staff" \
  --model dev-fill \
  --image character.png \
  --mask hand-region-mask.png \
  --seed 100

# Anatomy correction — fix a poorly rendered hand
xflux image "a realistic human hand holding a pen, correct anatomy" \
  --model dev-fill \
  --image illustration.png \
  --mask bad-hand-mask.png
```

## Mask authoring tips

1. **Paint coverage carefully:** leave a 5–10 px feathered border where
   mask transitions from white to black — hard edges create visible seams.
2. **Expand slightly:** mask the target region plus a small buffer around
   it; fill respects the boundary and blends into the preserved region.
3. **Keep prompts scene-aware:** the fill prompt should describe what should
   appear in the masked region, consistent with the rest of the image.

## Combining Fill with Kontext

A common sequence: Fill replaces a region, then Kontext adjusts the
resulting composite for cohesive lighting and atmosphere:

```bash
# Step 1: replace background
xflux image "cyberpunk city street at night, rain puddles" \
  --model dev-fill --image portrait.png --mask bg-mask.png --seed 42

# Step 2: unify lighting (no mask needed)
xflux image "unify the character lighting to match the cyberpunk neon environment" \
  --model dev-kontext --image fill-output.png --guidance 2.5
```

## Source-verified commands

- `--model dev-fill` — `src/xgen/model_registry.py` line 269
- `--image` — `src/xgen/cli.py` (image command, `image` parameter)
- `--mask` — `src/xgen/cli.py` (image command, `mask` parameter)
