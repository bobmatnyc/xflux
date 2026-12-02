---
name: Medium and Rendering Style
description: >
  Illustration medium and rendering technique vocabulary mapped to the --medium
  and --rendering-style flags. Covers all eight Medium enum values and six
  RenderingStyle values with canonical prompt phrases, plus brief guidance on
  line-weight and texture via free-text prompt.
---

# Medium and Rendering Style

## When to use

When the physical or digital material and the shading technique matter: a loose
watercolour wash vs. tight ink linework; cel-shaded anime fills vs. stippled
pen illustration. Use `--medium` for the material character and `--rendering-style`
for the shading method. Both inject deterministic vocabulary; they compose freely.

## Core technique

**Flags:**
- `--medium <VALUE>` — illustration medium / material
- `--rendering-style <VALUE>` — shading and rendering technique

Combine both with a subject prompt and `--model qwen` (for long descriptive prompts)
or `--model dev` (for painterly and high-quality illustration work).

### Medium vocabulary table

| CLI value | Prompt phrase injected | Character | Best model |
|---|---|---|---|
| `watercolor` | `watercolour medium, loose washes, visible paper texture, soft wet-on-wet edges` | Soft, organic, diffuse colour | `dev` |
| `oil` | `oil painting, thick impasto texture, visible brushstrokes, rich pigment` | Textured, classical, luminous | `dev` |
| `ink` | `ink illustration, bold outlines, fluid line work` | Graphic, precise, high contrast | `dev` or `qwen` |
| `gouache` | `gouache painting, opaque matte finish, flat bold colours` | Graphic, commercial, flat | `dev` |
| `digital` | `digital illustration, clean crisp edges, smooth gradients` | Polished, commercial, any style | `qwen` or `dev` |
| `vector` | `vector illustration, geometric shapes, clean flat design` | Scalable, editorial, minimal | `ideogram` or `dev` |
| `pastel` | `pastel drawing, soft chalky texture, blended colour` | Delicate, impressionistic | `dev` |
| `charcoal` | `charcoal drawing, textured smudged marks, tonal shading` | Raw, expressive, gestural | `dev` |

### RenderingStyle vocabulary table

| CLI value | Prompt phrase injected | Character | Combine with |
|---|---|---|---|
| `painterly` | `painterly rendering, expressive brushwork, artistic texture` | Loose, artistic, textured | `--medium oil` or `--medium watercolor` |
| `cel_shaded` | `cel shading, flat colour fills, bold outlines, anime style` | Anime, cartoon, graphic | `--medium digital` |
| `flat` | `flat design, minimal shading, solid fills, clean graphic look` | Editorial, modern, minimal | `--medium vector` or `--medium gouache` |
| `cross_hatched` | `cross-hatching, parallel line shading, pen-and-ink style` | Technical, vintage, etching | `--medium ink` |
| `stippled` | `stippling, dot-pattern shading, pointillist texture` | Detailed, engraving-like | `--medium ink` |
| `line_art` | `line art, clean outlines, minimal colour, graphic illustration` | Minimal, coloring-book clean | `--medium digital` or `--medium ink` |

## Quick examples

```bash
# Watercolour landscape — loose washes, paper texture
xflux image "cherry blossom trees along a river path, spring morning, soft mist" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --medium watercolor \
  --rendering-style painterly \
  --preset illustrator-watercolor \
  --seed 7

# Ink illustration — bold linework, cross-hatched shading
xflux image "Victorian street scene, gas lamps, fog, carriages" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --medium ink \
  --rendering-style cross_hatched \
  --color-palette "monochrome black, sepia wash" \
  --width 1152 --height 1536 \
  --seed 42

# Cel shading — anime character portrait
xflux image "a young sorceress with silver braids, violet robe, spell book in hand,
  confident expression, looking into the distance" \
  --model qwen \
  --steps 4 --guidance 4.0 \
  --medium digital \
  --rendering-style cel_shaded \
  --preset illustrator-anime \
  --seed 100

# Oil painting — dark fantasy concept art
xflux image "ruined cathedral at dusk, stained glass casting crimson light, lone knight" \
  --model flux2-klein-9b \
  --steps 20 --guidance 3.5 \
  --medium oil \
  --rendering-style painterly \
  --preset illustrator-concept-dark \
  --seed 55

# Vector illustration — editorial graphic
xflux image "stylised map of a fantasy island, minimalist, bold shapes, no labels" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --medium vector \
  --rendering-style flat \
  --color-palette "muted earth tones, terracotta, sage" \
  --width 1024 --height 1024

# Charcoal sketch — gestural portrait
xflux image "elderly man reading by lamplight, deep shadows, textured paper" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --medium charcoal \
  --rendering-style line_art \
  --width 1152 --height 1536 \
  --seed 88
```

## Line-weight and texture guidance (prompt-text)

Line weight and paper texture are not yet enumerated flags — add them directly
to the prompt for fine control:

| Effect | Prompt text to add |
|---|---|
| Heavy linework | `thick confident outlines, bold line weight` |
| Delicate linework | `thin precise linework, hairline outlines, fine pen strokes` |
| Rough paper texture | `rough watercolour paper texture, deckled edges visible` |
| Smooth paper | `smooth hot-press paper, no visible tooth` |
| Stippled texture | `stippling, dot-matrix shading, pointillist marks` |
| Wax-resist / batik | `wax-resist texture, batik-like bleeding at edges` |

Combine these with `--medium` and `--rendering-style` for precise material character by
embedding the texture phrase within the main prompt string:

```bash
xflux image "botanical illustration of a fern, scientific style,
  thin precise linework, hairline outlines, smooth hot-press paper" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --medium ink \
  --rendering-style line_art \
  --seed 7
```

## Combining medium + rendering-style

Not all combinations are natural — ink with cel-shading is unusual. The most
coherent pairings:

| Medium | Natural rendering style | Result |
|---|---|---|
| `watercolor` | `painterly` | Loose expressive washes |
| `oil` | `painterly` | Classical impasto portrait |
| `ink` | `cross_hatched` or `stippled` or `line_art` | Pen-and-ink illustration |
| `gouache` | `flat` | Commercial editorial flat-colour |
| `digital` | `cel_shaded` or `flat` or `line_art` | Polished digital illustration |
| `vector` | `flat` | Minimal scalable graphic |
| `pastel` | `painterly` | Soft chalky impressionism |
| `charcoal` | `line_art` or `painterly` | Raw gestural sketch |

## Source-verified commands

- `--medium` — `src/xgen/cli.py` (image command; values: `watercolor oil ink gouache digital vector pastel charcoal`)
- `--rendering-style` — `src/xgen/cli.py` (image command; values: `painterly cel_shaded flat cross_hatched stippled line_art`)
- `--color-palette` — `src/xgen/cli.py` (image command; free-form string)
- `--preset illustrator-watercolor` — `src/xgen/presets/builtin/illustrator-watercolor/`
- `--preset illustrator-anime` — `src/xgen/presets/builtin/illustrator-anime/`
- `--preset illustrator-concept-dark` — `src/xgen/presets/builtin/illustrator-concept-dark/`
- Enum definitions: `src/xgen/controls/_enums.py` classes `Medium`, `RenderingStyle`
