---
name: Text and Layout
description: >
  Generate type-heavy compositions, poster layouts, and editorial graphics
  using the ideogram model, which excels at rendering legible text within
  imagery. Use for posters, cover art, titles, and infographic illustrations.
---

# Text and Layout

## When to use

The `ideogram` model is uniquely capable of rendering readable text within
generated images — where `dev`, `qwen`, and `flux2-klein` all struggle with
letter coherence. Use it for:
- Posters with title text
- Book/magazine cover layouts
- Badge and label designs
- Editorial graphics with headlines

## Core technique

**Model:** `ideogram` (28 steps, no explicit guidance needed)

The model accepts standard text prompts. Enclose text-to-render in quotes
within your prompt for best results:

```bash
# Vintage travel poster with rendered title
xflux image "vintage travel poster, 'VISIT MARS', bold retro sans-serif,
  rocket ship launching from red desert, starry sky, art deco borders,
  burnt orange and cream colour palette" \
  --model ideogram \
  --steps 28 \
  --width 1152 --height 1536 \
  --seed 42

# Magazine cover layout
xflux image "fashion magazine cover, model in avant-garde outfit,
  title 'VOGUE FUTURE' in bold capitals top-left,
  subheadings in smaller text, clean white margins" \
  --model ideogram \
  --steps 28 \
  --width 1152 --height 1536

# Badge / emblem with text
xflux image "circular badge design, 'CERTIFIED ORGANIC' around the edge,
  wheat stalk in the centre, forest green and gold, vintage seal style" \
  --model ideogram \
  --steps 28 \
  --width 1024 --height 1024
```

## Using the illustrator-editorial preset

The `illustrator-editorial` preset bundles `ideogram`, 28 steps, and
portrait dimensions:

```bash
xflux image "editorial illustration, headline 'THE FUTURE OF CITIES',
  dense urban skyline, bold graphic style, primary colour palette" \
  --preset illustrator-editorial \
  --seed 77
```

## Raw prompt escape (--raw-prompt)

By default, `ideogram` prompts are wrapped in the model's JSON caption
format automatically. If you want to compose the raw ideogram JSON yourself
(for advanced layout control), pass `--raw-prompt` to bypass wrapping:

```bash
xflux image '{"caption":{"text_instructions":"vintage concert poster for THE NEON OWLS, bold typography, psychedelic art","elements":[]}}' \
  --model ideogram \
  --raw-prompt \
  --steps 28 \
  --width 1152 --height 1536
```

Avoid `--raw-prompt` unless you are familiar with the ideogram caption schema.

## Tips for legible text

1. Keep text short: 1–4 words per text element renders most reliably
2. Specify font style explicitly ("bold sans-serif", "italic serif", "block capitals")
3. High contrast: request the text on a plain background or with a text-shadow
4. Increase `--steps` to 35–40 for improved letter coherence on complex layouts

## Source-verified commands

- `--model ideogram` — `src/xgen/model_registry.py` line 144
- `--raw-prompt` — `src/xgen/cli.py` (image command, `raw_prompt` parameter)
- `--preset illustrator-editorial` — `src/xgen/presets/builtin/illustrator-editorial/`
