---
name: Depth of Field and Lens
description: >
  Control depth of field, bokeh, and focal-length rendering via prompt. Covers
  24mm wide, 50mm standard, 85mm portrait, and 135mm telephoto vocabulary,
  plus guidance tuning for accurate lens rendering on dev.
---

# Depth of Field and Lens

## When to use

Any shot where lens character matters: shallow bokeh isolation, wide-angle
environmental context, telephoto compression, or macro close-up. Lens language
is among the most reliable prompt techniques — `dev` responds well to
focal-length priming.

## Core technique

**Model:** `dev` (20–25 steps, guidance 3.5–4.0)

Focal-length vocabulary combines naturally with aperture and DoF language.
Use **one focal length** per prompt; combining two creates ambiguity.

### Focal-length vocabulary

| Lens | Typical use | Prompt fragment |
|---|---|---|
| 16–24mm wide | Architecture, landscape, interior | `16mm ultra-wide, expansive perspective, stretched foreground, dramatic sky` |
| 35mm | Street, environmental portrait | `35mm lens, slight wide perspective, subject in context, natural proportions` |
| 50mm | Standard, documentary | `50mm standard lens, natural field of view, minimal distortion, reportage` |
| 85mm portrait | Portrait, product isolation | `85mm portrait lens, shallow depth of field, smooth bokeh background, slight compression` |
| 135mm telephoto | Compressed portrait, wildlife | `135mm telephoto, strong background compression, subject isolated, smooth bokeh` |
| 200–400mm | Wildlife, sport | `400mm telephoto, extreme background compression, subject pinned against blurred world` |
| Macro | Close-up product, nature | `macro photography, extreme close-up, razor-thin depth of field, fine detail` |

### Depth-of-field vocabulary

| Effect | Prompt fragment |
|---|---|
| Shallow / wide open | `f/1.4, razor-thin focus plane, creamy bokeh, out-of-focus background` |
| Medium / moderate | `f/4, soft background blur, subject sharp, moderate separation` |
| Deep / landscape | `f/11, near-to-far sharpness, hyperfocal depth of field` |
| Tilt-shift miniature | `tilt-shift lens, selective focus band, miniaturise effect` |

### Bokeh quality

- `circular bokeh` — modern lenses
- `cat-eye bokeh` — vintage lens character at edges
- `specular highlights, out-of-focus circles` — points of light in bokeh
- `busy bokeh` — non-smooth background rendering (vintage glass)

## Quick examples

```bash
# Shallow 85mm portrait
xflux image "woman in garden, 85mm portrait lens, shallow depth of field, creamy bokeh, afternoon light" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1152 --height 1536 \
  --seed 42

# Wide-angle architecture interior
xflux image "modern kitchen interior, 24mm wide angle, dramatic perspective, morning light" \
  --model dev \
  --steps 20 --guidance 4.0 \
  --width 1920 --height 1080

# 135mm compressed street portrait
xflux image "street vendor, 135mm telephoto, background compressed to blur, candid moment" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1152 --height 1536 \
  --seed 88

# Macro product close-up
xflux image "water droplet on flower petal, macro photography, razor-thin focus" \
  --model dev \
  --steps 20 --guidance 4.0 \
  --width 1536 --height 1536

# Telephoto wildlife
xflux image "fox in snow, 400mm telephoto, background blurred beyond recognition, sharp eyes" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1920 --height 1080
```

## Guidance tuning for lens accuracy

`dev` at guidance 3.5 is creative and accurate. For tight lens simulation
(specific focal length + aperture character), push to 4.0–4.5:

```bash
xflux image "tilt-shift cityscape, miniature effect, selective focus band" \
  --model dev \
  --steps 25 --guidance 4.5 \
  --width 1920 --height 1080
```

Above 5.0 the model tends to over-interpret and produce harsh rendering.
Stay at 3.5–4.5 for the best lens character work.

## Source-verified commands

- `--model dev` — `src/xgen/model_registry.py` line 105 ("dev")
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter; valid range gt 0.0)
- `--steps` — `src/xgen/cli.py` (image command)
- `--width`, `--height` — `src/xgen/cli.py` (image command)
- `--seed` — `src/xgen/cli.py` (image command; omit for random)
