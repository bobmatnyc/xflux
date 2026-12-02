---
name: Exposure and Tones
description: >
  Tonal range, exposure aesthetics, contrast, and highlight/shadow character
  via prompt on dev. Covers overexposed film, underexposed noir, HDR, and
  flat matte looks. Includes negative-prompt discipline for dev.
---

# Exposure and Tones

## When to use

Any shot where the tonal distribution is a deliberate creative choice —
bleached highlights, crushed blacks, high-contrast editorial, airy matte,
film emulation. This is distinct from light *direction* (see `natural-light`
or `studio-lighting`) and focuses on the *character* of the exposure.

## Core technique

**Model:** `dev` (20–25 steps, guidance 3.5)

`dev` supports `negative_prompt` (via `--no-anatomy-guard` to suppress the
auto-appended anatomy guard fragment, or just trust that the anatomy guard
negative fragment does not interfere with tonal work — it usually doesn't).
Use the negative prompt for explicit tonal exclusions.

### Exposure vocabulary

| Exposure intent | Prompt fragment |
|---|---|
| High-key / bright airy | `high-key exposure, airy light tones, lifted shadows, minimal contrast` |
| Low-key / dark moody | `low-key exposure, dark dramatic tones, crushed blacks, deep shadows` |
| Overexposed film | `intentionally overexposed, blown highlights, hazy bloom, faded film look` |
| Underexposed noir | `underexposed, murky shadows, near-black mid-tones, noir darkness` |
| High contrast editorial | `high contrast, punchy blacks, bright whites, bold tonal separation` |
| Soft matte / flat | `flat matte colour grade, lifted blacks, desaturated, no deep shadows` |
| HDR / landscape | `HDR photography, full tonal range, detail in highlights and shadows, vivid` |
| Silhouette | `silhouette against bright sky, subject as dark outline, backlit only` |
| ETTR (expose-to-the-right) | `bright accurate exposure, detail retained in highlights, clean tonal range` |

### Contrast vocabulary

| Contrast intent | Prompt fragment |
|---|---|
| High contrast | `extreme contrast, bright whites, deep blacks, graphic tonal separation` |
| Low contrast | `low contrast, narrow tonal range, hazy soft rendering` |
| S-curve (film) | `filmic S-curve tonal grade, slightly boosted blacks and compressed highlights` |
| Split toning | `split toning: warm highlights cool shadows, cross-process aesthetic` |

### Colour temperature and grade

| Look | Prompt fragment |
|---|---|
| Warm | `warm 3200K color grade, amber cast, golden tones` |
| Cool | `cool 8000K, steel blue cast, cold tonal quality` |
| Desaturated | `desaturated palette, near-monochrome, faded colour` |
| Vibrant / saturated | `highly saturated, vivid colour, punchy grade` |
| Film emulation | `Kodak Portra 400 film grain, subtle colour shift, organic tones` |

## Quick examples

```bash
# Airy high-key portrait
xflux image "woman in white dress, high-key exposure, bright airy tones, lifted shadows" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1152 --height 1536 \
  --seed 42

# Low-key noir headshot
xflux image "man in suit, low-key studio lighting, crushed blacks, deep shadow on half face" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --width 1152 --height 1536 \
  --seed 77

# Overexposed film look for landscape
xflux image "summer meadow, overexposed film aesthetic, hazy bloom highlights, warm" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --width 1920 --height 816

# Matte grade editorial
xflux image "fashion portrait, flat matte grade, lifted blacks, desaturated, editorial" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --width 1152 --height 1536

# Silhouette at sunset
xflux image "person silhouette on hill, bright sky, backlit, minimalist" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --width 1920 --height 816 \
  --seed 33
```

## Negative-prompt discipline

`dev` supports `--no-anatomy-guard` to suppress auto-appended anatomy guard
fragments if you want a completely clean negative. Typical tonal exclusions:

```bash
# Exclude blown highlights in a controlled tonal image
# (pass via a preset's negative_prompt_fragment — see preset-authoring)
```

Directly passing a negative prompt via CLI is not exposed as a standalone
flag — it flows through themes (`negative_prompt_fragment`) and presets
(`negative_prompt_fragment`). For ad-hoc tonal work, rely on positive
prompt framing: `detail retained in highlights` beats a negative of `blown highlights`.

## Source-verified commands

- `--model dev` — `src/xgen/model_registry.py` line 105 ("dev"); `supports_negative_prompt=True`
- `--guidance` — `src/xgen/cli.py` (image command)
- `--steps` — `src/xgen/cli.py` (image command)
- `--no-anatomy-guard` — `src/xgen/cli.py` (image command, `--anatomy-guard/--no-anatomy-guard`)
