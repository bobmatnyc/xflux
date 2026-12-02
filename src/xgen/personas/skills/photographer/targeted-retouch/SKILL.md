---
name: Targeted Retouch
description: >
  Localized editing using dev-fill (mask-based inpainting) and dev-kontext
  (instruction-based editing without a mask). Covers when to use each, their
  default parameters, and practical mask-authoring tips.
---

# Targeted Retouch

## When to use

You have a generated or real photograph and need to change **one specific region**
without regenerating the whole image. Two tools are available:

| Tool | Model | Requires | Best for |
|---|---|---|---|
| `dev-fill` | mask-based inpaint | `--image` + `--mask` | Precise region replacement: backgrounds, clothing, props |
| `dev-kontext` | instruction edit | `--image` only | Text-described changes where masking is impractical |

## dev-fill — mask-based inpainting

**Default parameters:** 50 steps, guidance 30.0 (high CFG for sharp fill boundaries)

The mask is a greyscale image the same size as the source:
- **White** pixels (1.0) are regenerated
- **Black** pixels (0.0) are preserved

```bash
# Swap the background: paint white over the background region
xflux image "lush tropical garden, soft dappled sunlight" \
  --model dev-fill \
  --image portrait-final.png \
  --mask background-mask.png

# Remove an unwanted object in a product shot
xflux image "clean white studio surface, no objects" \
  --model dev-fill \
  --image product-shot.png \
  --mask object-to-remove-mask.png

# Change clothing: white mask over jacket area
xflux image "red wool blazer, sharp tailoring" \
  --model dev-fill \
  --image person-photo.png \
  --mask jacket-mask.png

# Repair / extend a portrait background
xflux image "blurred bokeh garden background, warm afternoon light" \
  --model dev-fill \
  --image portrait.png \
  --mask background-mask.png
```

### Mask-authoring tips

- Use any image editor to paint the region: white = regenerate, black = preserve.
- Soft feathered edges give smoother blends than hard binary edges.
- Match image and mask to the same pixel dimensions; mflux does not auto-resize.
- For a full background swap, invert a subject-segmentation mask.

## dev-kontext — instruction-based editing

**Default parameters:** 28 steps, guidance 2.5

No mask required. The prompt is a natural-language instruction applied to
the source image. Lower default guidance (2.5) suits instruction-following;
increase to 3.5–4.0 for stronger adherence to the instruction.

```bash
# Change jacket colour — no mask
xflux image "change the jacket to a deep navy blue" \
  --model dev-kontext \
  --image source.png

# Add weather to a landscape
xflux image "add dramatic storm clouds to the sky, keep the foreground unchanged" \
  --model dev-kontext \
  --image landscape.png \
  --guidance 3.0

# Adjust skin tones warmer
xflux image "make the skin tones warmer and more golden" \
  --model dev-kontext \
  --image portrait.png \
  --guidance 2.5

# Replace background with a specific scene (less precise than dev-fill)
xflux image "replace the background with a busy Tokyo street at night" \
  --model dev-kontext \
  --image portrait.png
```

### Guidance calibration for kontext

- `--guidance 2.0–2.5` (default): gentle, preserves most of the original
- `--guidance 3.0–3.5`: stronger, good for clear colour/style changes
- `--guidance 4.0+`: aggressive — may diverge from source

## Choosing between dev-fill and dev-kontext

**Use dev-fill when:**
- The target region has clear spatial boundaries (a jacket, a background, a prop)
- You need pixel-precise control over what is regenerated vs preserved
- The replacement is a specific visual description

**Use dev-kontext when:**
- The change is hard to spatially mask (skin tone, lighting adjustment, atmospheric)
- You want to describe the edit in natural language
- The change affects soft, distributed regions with no clear boundary

## Source-verified commands

- `--model dev-fill` — `src/xgen/model_registry.py` line 269 ("dev-fill"); kind="edit", 50 steps, guidance 30.0, `supports_fill=True`
- `--model dev-kontext` — `src/xgen/model_registry.py` line 288 ("dev-kontext"); kind="edit", 28 steps, guidance 2.5, `supports_kontext=True`
- `--image` — `src/xgen/cli.py` (image command, `input_image` parameter)
- `--mask` — `src/xgen/cli.py` (image command, `mask` parameter; required for dev-fill)
- `--guidance` — `src/xgen/cli.py` (image command)
