---
name: Studio Lighting
description: >
  Studio and strobe setups via prompt: three-point, Rembrandt, butterfly,
  split, and high-key. Use with dev and the photographer-studio-portrait
  preset for headshots and editorial work.
---

# Studio Lighting

## When to use

Any controlled interior shoot where the light is artificial — strobe,
continuous, softbox, beauty dish. For ambient or sunlight-based work,
see `natural-light`.

## Core technique

**Model:** `dev` (20–25 steps, guidance 3.5 — higher guidance 4.0–4.5 for
sharper studio look)
**Go-to preset:** `--preset photographer-studio-portrait` (dev, 20 steps, 1152×1536)

### Classic setup vocabulary

| Setup | Prompt fragment |
|---|---|
| Three-point (key + fill + rim) | `three-point studio lighting, key light from camera-left, soft fill from right, rim light from behind` |
| Rembrandt | `Rembrandt lighting, 45-degree key light, characteristic triangle shadow on cheek, deep shadow on opposite side` |
| Butterfly / paramount | `butterfly lighting, key light directly above lens, symmetrical shadows under nose, classic Hollywood glamour` |
| Split / half-and-half | `split lighting, hard key light from 90 degrees, half face in shadow, dramatic contrast` |
| High-key / commercial | `high-key studio lighting, bright even exposure, neutral grey background, minimal shadows, commercial product look` |
| Low-key / moody | `low-key studio, single hard key light, deep shadows, dark background, chiaroscuro` |
| Beauty dish | `beauty dish, direct frontal light, even warm illumination on face, subtle catch-lights` |

### Background language

`neutral grey seamless`, `white studio cyclorama`, `dark charcoal background`,
`gradient studio background`. Combine with the lighting setup.

## Quick examples

```bash
# Executive headshot — three-point studio via preset
xflux image "executive headshot, three-point studio lighting, neutral grey background, sharp focus" \
  --preset photographer-studio-portrait \
  --seed 42

# Rembrandt portrait with explicit flags
xflux image "portrait of a man, Rembrandt lighting, dark background, film grain" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --width 1152 --height 1536 \
  --seed 100

# High-key product / commercial
xflux image "perfume bottle, high-key studio lighting, white background, clean commercial" \
  --preset photographer-product \
  --seed 42

# Beauty-dish glamour — slight overexposure on skin tones
xflux image "actress, beauty dish lighting, Hollywood studio, classic glamour portrait" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1152 --height 1536

# Low-key moody portrait
xflux image "jazz musician, low-key lighting, single key from left, dark background, noir mood" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --width 1152 --height 1536 \
  --seed 77
```

## Calibrating guidance for studio work

`dev` default guidance is 3.5. Studio lighting has precise shadow structure;
pushing to `--guidance 4.0`–`4.5` helps the model commit to specific light
placements. Above 5.0 tends to over-sharpen and produce artefacts.

## Combining with a preset

Presets set model, steps, and dimensions. Add guidance or style-ref on top:

```bash
xflux image "fashion editorial, butterfly lighting, white background" \
  --preset photographer-studio-portrait \
  --guidance 4.0 \
  --style-ref editorial-reference.jpg \
  --redux-strength 0.65
```

## Source-verified commands

- `--preset photographer-studio-portrait` — `src/xgen/presets/builtin/photographer-studio-portrait/preset.yaml`
- `--preset photographer-product` — `src/xgen/presets/builtin/photographer-product/preset.yaml`
- `--model dev` — `src/xgen/model_registry.py` line 105 ("dev")
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
- `--steps` — `src/xgen/cli.py` (image command, `steps` parameter)
