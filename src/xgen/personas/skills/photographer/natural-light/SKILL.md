---
name: Natural Light
description: >
  Outdoor and window light recipes for daylight, golden hour, blue hour, and
  overcast shooting. Covers prompt vocabulary for light quality and direction
  and the preset to reach for first.
---

# Natural Light

## When to use

Any shoot where sunlight is the primary source — direct, diffused, or
reflected. Covers daylight portraits, landscape, reportage, and window-light
still life. If you are setting up a strobe or modelling light, see
`studio-lighting` instead.

## Core technique

**Model:** `dev` (20–25 steps, guidance 3.5) for final output.
**Fast draft:** `zimage-turbo` (4 steps) for composition exploration.
**Go-to preset:** `--preset photographer-golden-hour` (dev, 25 steps, 1152×1536).

### Light-quality vocabulary

| Condition | Prompt fragment |
|---|---|
| Golden hour backlight | `golden hour photography, warm backlight, rim light halo, soft diffuse shadows, cinematic color grade` |
| Golden hour front-fill | `golden hour, warm directional sidelight, golden fill from camera position, soft contrast` |
| Window light (soft) | `window light from camera-left, soft north-facing daylight, no hard shadows, diffuse wrap` |
| Overcast / cloudy | `overcast sky, soft diffuse daylight, even shadowless illumination, muted saturation` |
| Harsh midday sun | `high-noon direct sunlight, hard shadows, strong contrast, bleached highlights` |
| Blue hour / dusk | `blue hour, cool 8000K ambient, last light on horizon, city glow in background` |
| Golden hour wide | `landscape, golden hour side-rake, long shadows, warm saturated sky` |

### Direction shorthand

`light from camera-left` / `camera-right` / `above` / `behind subject` is the
clearest way to specify placement. Add `single-source` to suppress multi-light
ambiguity.

## Quick examples

```bash
# Golden-hour portrait at full resolution via preset
xflux image "woman in park at golden hour, 85mm portrait lens, bokeh" \
  --preset photographer-golden-hour \
  --seed 42

# Soft window-light still life — explicit flags
xflux image "coffee cup on wooden table, window light from left, soft morning" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --width 1536 --height 1536

# Blue-hour landscape
xflux image "coastal cliff at blue hour, cool ambient, fading horizon glow" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1920 --height 816

# Fast seed sweep at 512×512 before committing to full render
xflux image "woman by window, morning light, soft focus" \
  --model zimage-turbo \
  --width 512 --height 512 \
  --seed 100
xflux image "woman by window, morning light, soft focus" \
  --model zimage-turbo \
  --width 512 --height 512 \
  --seed 200
```

## Adding a style reference

Once you have the right light language, add a reference photograph to
transfer its exact colour temperature and tonal grade:

```bash
xflux image "landscape, blue hour, coastal cliffs" \
  --preset photographer-golden-hour \
  --style-ref blue-hour-ref.jpg \
  --redux-strength 0.70 \
  --seed 42
```

See `style-ref-transfer` for `--redux-strength` calibration guidance.

## Source-verified commands

- `--preset photographer-golden-hour` — `src/xgen/presets/builtin/photographer-golden-hour/preset.yaml`
- `--model dev` — `src/xgen/model_registry.py` line 105 ("dev")
- `--model zimage-turbo` — `src/xgen/model_registry.py` line 124 ("zimage-turbo")
- `--style-ref` / `--redux-strength` — `src/xgen/cli.py` (image command)
- `--steps`, `--guidance`, `--width`, `--height`, `--seed` — `src/xgen/cli.py` (image command)
