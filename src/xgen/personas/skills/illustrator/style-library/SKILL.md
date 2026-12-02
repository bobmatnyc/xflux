---
name: Style Library
description: >
  A curated catalogue of named illustration styles mapped to the right model,
  step count, and preset. Use when you need to pick the fastest, best-fitting
  model+settings combination for a target visual style.
---

# Style Library

## When to use

You know the look you want — anime cel, editorial vector, loose watercolour,
dark concept art — but you are not sure which model, step count, or preset
gets there fastest. This skill is a lookup table from style to recipe.

## Style → recipe table

| Style | Model | Steps | Guidance | Preset | Notes |
|---|---|---|---|---|---|
| Anime / manga | `qwen` | 4 | 4.0 | `illustrator-anime` | Long prompts, cel shading |
| Editorial / vector / text-in-image | `ideogram` | 28 | (auto) | `illustrator-editorial` | Layout + typography |
| Watercolour / painterly | `dev` | 20 | 3.5 | `illustrator-watercolor` | Soft, organic blends |
| Dark concept / fantasy | `flux2-klein-9b` | 20 | 3.5 | `illustrator-concept-dark` | Cinematic, moody |
| Long narrative scene | `qwen-2512` | 4 | 4.0 | — | Higher-res qwen arch |
| Commercial-safe (Apache-2.0) | `flux2-klein-4b` | 20 | 3.5 | — | Lower memory than 9b |
| Photoreal color fidelity | `ernie-image` | 20 | 4.0 | — | Returns PIL directly |

## Quick examples per category

```bash
# Anime cel — qwen excels at long descriptive prompts at 4 steps
xflux image "magical girl with twin teal pigtails, sailor uniform,
  dynamic transformation pose, sparkle particles, cel shading,
  vibrant anime key frame" \
  --preset illustrator-anime --seed 42

# Editorial / typographic poster — ideogram handles text + layout
xflux image "minimalist science magazine cover, bold sans-serif title,
  clean vector illustration of a neuron, two-color palette" \
  --preset illustrator-editorial

# Watercolour — dev with painterly descriptors
xflux image "a quiet harbour at dawn, loose watercolour washes,
  visible paper texture, soft wet-on-wet edges, muted palette" \
  --preset illustrator-watercolor --seed 7

# Dark concept art — flux2-klein-9b, cinematic and moody
xflux image "ruined cathedral overtaken by glowing fungus,
  volumetric god rays, ominous scale, matte painting" \
  --preset illustrator-concept-dark
```

## Picking by constraint

- **Need it fast?** `qwen` / `qwen-2512` run at 4 steps; `zimage-turbo`-tier
  speed without sacrificing prompt length.
- **Need text rendered correctly?** `ideogram` (28 steps) is purpose-built
  for typography and layout — see the `text-and-layout` skill.
- **Need a permissive license for client work?** `flux2-klein-4b` /
  `flux2-klein-9b` are Apache-2.0 — see the `commercial-safe` skill.
- **Tight on memory?** `flux2-klein-4b` peaks ~16 GB vs `9b` ~32 GB and
  `qwen` ~38 GB.

## Combining with other skills

- For dense, multi-clause prompts on `qwen`, see `long-prompt-architecture`.
- To transfer a reference image's style onto a new subject, see
  `style-transfer-redux`.
- To direct specific color schemes, see `color-palette`.
- To bottle a style into a reusable `--preset`, see `preset-authoring`.

## Overriding a preset's defaults

Presets set model/steps/guidance, but explicit CLI flags always win. Borrow a
preset's style fragment while nudging one parameter:

```bash
# Watercolour look but at higher guidance for sharper adherence
xflux image "a fox curled in autumn leaves, watercolour" \
  --preset illustrator-watercolor --guidance 4.5 --seed 99
```

## Source-verified commands

- `--model qwen` — `src/xgen/model_registry.py` line 135
- `--model qwen-2512` — `src/xgen/model_registry.py` line 309
- `--model ideogram` — `src/xgen/model_registry.py` line 144
- `--model dev` — `src/xgen/model_registry.py` line 105
- `--model flux2-klein-4b` — `src/xgen/model_registry.py` line 172
- `--model flux2-klein-9b` — `src/xgen/model_registry.py` line 182
- `--model ernie-image` — `src/xgen/model_registry.py` line 200
- `--preset illustrator-anime` — `src/xgen/presets/builtin/illustrator-anime/`
- `--preset illustrator-editorial` — `src/xgen/presets/builtin/illustrator-editorial/`
- `--preset illustrator-watercolor` — `src/xgen/presets/builtin/illustrator-watercolor/`
- `--preset illustrator-concept-dark` — `src/xgen/presets/builtin/illustrator-concept-dark/`
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
