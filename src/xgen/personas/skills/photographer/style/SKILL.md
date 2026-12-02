---
name: Photographic Style
description: >
  Photographic style and genre vocabulary: street, documentary, fine art,
  editorial, portrait, landscape, film noir, and more. Shows how to express
  genre in the prompt and how structured controls flags (--preset,
  --lighting-style, --color-grade, --film-stock) reinforce the look.
---

# Photographic Style

## When to use

When the user names a photographic genre ("street photography", "editorial
portrait", "fine art landscape") or a period aesthetic ("film noir", "1970s
documentary"), this skill maps that intent to the right model, structured
control flags, and prompt vocabulary.

## Core technique

**Photographic style is expressed primarily through the prompt.** There is no
single `--style` enum flag. Instead, style emerges from the combination of:

1. Genre keywords in the prompt
2. Structured flags for lighting, colour grade, and film stock
3. The right model and preset for the target look

### Genre → recipe table

| Genre | Prompt keywords | Structured flags | Model / preset |
|---|---|---|---|
| Street | `candid street photography, 35mm lens, gritty urban` | `--color-grade desaturated` or `--film-stock kodak_tri_x` | `zimage-turbo`, `--preset photographer-street` |
| Documentary | `photojournalism, reportage, natural light, moment of truth` | `--natural-light overcast` | `dev` or `zimage-turbo` |
| Fine art | `fine art photography, long exposure, meditative, minimal` | `--exposure-style soft_matte` or `--color-grade black_and_white` | `dev` |
| Editorial | `editorial fashion, high contrast, magazine cover` | `--lighting-style three_point` or `--lighting-style butterfly` | `dev`, `--preset photographer-studio-portrait` |
| Portrait | `intimate portrait, 85mm, bokeh, shallow DOF` | `--aperture f_1_4` `--shot-size CU` | `dev`, `--preset photographer-golden-hour` |
| Landscape | `sweeping landscape, golden hour, wide angle` | `--natural-light golden_hour_backlight` `--color-grade teal_orange` | `dev` |
| Film noir | `film noir, shadows, venetian blinds, high contrast` | `--lighting-style low_key` `--color-grade black_and_white` | `dev` |
| Golden hour | `warm backlight, rim light halo, cinematic` | `--natural-light golden_hour_backlight` `--film-stock kodak_portra_400` | `dev`, `--preset photographer-golden-hour` |
| Product | `clean white background, commercial product shot, sharp` | `--lighting-style high_key` | `dev`, `--preset photographer-product` |

## Quick examples

```bash
# Street — structured flags reinforce the gritty aesthetic
xflux image "cyclist weaving through pedestrians, rainy night, wet reflections on asphalt" \
  --model zimage-turbo \
  --color-grade desaturated \
  --film-stock kodak_tri_x \
  --preset photographer-street \
  --seed 55

# Fine art landscape — soft matte grade + golden backlight
xflux image "sand dunes at dawn, lone acacia tree, dramatic sky" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --natural-light golden_hour_backlight \
  --exposure-style soft_matte \
  --width 1920 --height 1080

# Editorial portrait — butterfly studio lighting + teal-orange grade
xflux image "fashion model, tailored blazer, neutral background, direct eye contact" \
  --model dev \
  --lighting-style butterfly \
  --color-grade teal_orange \
  --preset photographer-studio-portrait \
  --seed 42

# Film noir — low-key studio + black-and-white grade
xflux image "detective at a rain-slicked window, blinds casting shadow bars, 1940s" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --lighting-style low_key \
  --color-grade black_and_white \
  --width 1152 --height 1536

# Documentary natural light — overcast sky + desaturated palette
xflux image "market vendor arranging produce, morning light, hands and goods in frame" \
  --model dev \
  --natural-light overcast \
  --color-grade desaturated \
  --seed 88
```

## Using presets for genre consistency

Presets bundle the model, steps, dimensions, and often a style fragment into one
named look. Use a preset as the genre baseline, then override individual flags:

```bash
# Golden-hour portrait preset + explicit film stock emulation
xflux image "woman in sunflower field, backlit, summer" \
  --preset photographer-golden-hour \
  --film-stock kodak_portra_400 \
  --seed 7
```

Presets available in the photographer tier:

| Preset | Genre fit |
|---|---|
| `photographer-golden-hour` | Warm outdoor portrait, landscape |
| `photographer-studio-portrait` | Editorial, headshot, beauty |
| `photographer-street` | Street, documentary, candid |
| `photographer-product` | Product, still life, commercial |

## Layering genre + structured controls + prompt

Structured flags extend the prompt with deterministic vocabulary. The order:
**base prompt** + **style genre keywords** + **assembled controls fragment**.

For "film noir portrait" the combined prompt becomes approximately:
```
detective at a rainy window, 1940s, [prompt keywords],
low-key studio, single hard key light, deep shadows, dark background, chiaroscuro,
black and white, monochrome, classic greyscale
```

## Related skills

- `shot-size` — frame the subject tightly (ECU, CU) or wide (WS, EWS)
- `composition` — guide eye movement: rule of thirds, leading lines
- `color-grading` — colour grade and film stock emulation
- `xflux-photographer/studio-lighting` — studio setup details
- `xflux-photographer/natural-light` — outdoor and window light recipes
- `xflux-photographer/exposure-tones` — tonal range and HDR aesthetics

## Source-verified commands

- `--preset photographer-golden-hour` — `src/xgen/presets/builtin/photographer-golden-hour/`
- `--preset photographer-studio-portrait` — `src/xgen/presets/builtin/photographer-studio-portrait/`
- `--preset photographer-street` — `src/xgen/presets/builtin/photographer-street/`
- `--preset photographer-product` — `src/xgen/presets/builtin/photographer-product/`
- `--lighting-style` — `src/xgen/cli.py` (image command; values: `three_point rembrandt butterfly split high_key low_key beauty_dish`)
- `--natural-light` — `src/xgen/cli.py` (image command; values: `golden_hour_backlight golden_hour_frontfill window_soft overcast harsh_midday blue_hour`)
- `--color-grade` — `src/xgen/cli.py` (image command; values: `teal_orange faded_matte cross_processed sepia black_and_white warm cool desaturated vibrant`)
- `--film-stock` — `src/xgen/cli.py` (image command; values: `kodak_portra_400 fujifilm_velvia kodak_tri_x ilford_hp5 kodachrome ektachrome`)
- `--exposure-style` — `src/xgen/cli.py` (image command; values: `high_key low_key overexposed_film underexposed_noir high_contrast_editorial soft_matte hdr silhouette`)
