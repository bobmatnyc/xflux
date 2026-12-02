---
name: Color Palette Direction
description: >
  Direct color palettes, harmonies, and limited-palette looks through prompt
  technique, with ernie-image for CFG-controlled color fidelity. Use when the
  color scheme matters as much as the subject.
---

# Color Palette Direction

## When to use

When the mood of an illustration lives in its color — a brand palette, a
seasonal scheme, a deliberately limited set of hues — you steer it through the
prompt. There is no dedicated color flag; color is a language problem.

## Three prompt techniques

### 1. Hex-adjacent language

Pair a named color with a hex code so the model anchors on a precise hue:

```bash
xflux image "an autumn forest path, deep crimson #8B0000 maples,
  burnt sienna #A0522D undergrowth, muted ochre light" \
  --model ernie-image --guidance 4.0 --steps 20 --seed 42
```

### 2. Named palettes and harmonies

Use established color-theory terms — the model understands them:

```bash
# Analogous, muted
xflux image "a coastal village at dusk, muted earth tones,
  analogous blue-green palette, soft desaturated light" \
  --model ernie-image --guidance 4.0 --steps 20 --seed 7

# Split-complementary, vivid
xflux image "a neon arcade interior, split-complementary palette of
  teal and warm orange-magenta, high saturation" \
  --model ernie-image --guidance 4.0 --steps 20 --seed 7
```

### 3. Limited-palette technique

Constrain the count of colors explicitly for a graphic, cohesive look:

```bash
# Strict three-color scheme
xflux image "a retro travel poster of a desert mesa,
  limited three-color palette: cream, rust orange, deep teal,
  flat shapes, screen-print texture" \
  --model ernie-image --guidance 4.0 --steps 20 --seed 42
```

## Why ernie-image for color work

`ernie-image` runs with `default_guidance=4.0`, giving CFG-controlled
adherence so your color directions land faithfully. It also returns a PIL
image directly (`returns_pil_directly=True`) — useful to know, though it means
some pipeline metadata differs from MLX-native models.

Higher `--guidance` tightens color adherence; lower loosens it toward more
naturalistic blending:

```bash
# Tight color fidelity
xflux image "a still life, strict monochromatic blue palette" \
  --model ernie-image --guidance 5.0 --steps 20 --seed 99

# Looser, more organic color
xflux image "a still life, soft cool palette" \
  --model ernie-image --guidance 3.0 --steps 20 --seed 99
```

## Tips

- Put color directives early and group them — scattered color words dilute.
- Combine a named harmony with one or two hex anchors for both structure and
  precision.
- Limited palettes read as more "designed"; full palettes read as more
  naturalistic. Choose deliberately.
- Keep `--seed` fixed while sweeping color language to isolate the change.

## Related skills

- To match the palette of a reference image rather than describe it, see
  `style-transfer-redux`.
- To shift the palette of an existing image, see `kontext-editing`
  ("change the overall colour palette to...").
- To browse models by style, see `style-library`.

## Source-verified commands

- `--model ernie-image` (default guidance 4.0, returns PIL directly) —
  `src/xgen/model_registry.py` line 200
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
- `--seed` — `src/xgen/cli.py` (image command, `seed` parameter)
