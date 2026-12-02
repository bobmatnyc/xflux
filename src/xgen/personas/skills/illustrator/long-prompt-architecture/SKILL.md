---
name: Long Prompt Architecture
description: >
  Structure 100+ word prompts for qwen and qwen-2512 models that excel at
  rich, detailed natural-language descriptions. Use when you need complex
  scene compositions, character details, or layered narrative imagery.
---

# Long Prompt Architecture

## When to use

`qwen` and `qwen-2512` are purpose-built for long, multi-clause prompts that
describe subject, pose, environment, style, and technical quality together.
Unlike `dev` (which favours concise prompts), `qwen` improves with specificity
and runs at 4 steps — making it fast despite the long text.

Use `qwen-2512` for the same capabilities at higher effective resolution
(2512-pixel native long side).

## Recommended prompt ordering

```
[character/subject] → [pose/action] → [setting/location] → [lighting/atmosphere]
→ [style descriptor] → [technical quality suffix]
```

Every clause adds specificity; none subtract from each other.

## Quick examples

```bash
# Fantasy character portrait (qwen, 4 steps)
xflux image "a young sorceress with silver braids and violet eyes,
  standing in a ruined temple colonnade, arms raised mid-incantation,
  moonlight streaming through broken arches casting long dramatic shadows,
  wearing a tattered violet robe with golden rune embroidery,
  ancient leather-bound spell book floating open beside her,
  dark fantasy illustration, detailed linework, painterly rendering,
  cinematic composition, 4k concept art" \
  --model qwen \
  --steps 4 --guidance 4.0 \
  --width 1024 --height 1024 \
  --seed 42

# Dense urban scene
xflux image "aerial view of a rain-soaked Tokyo alley at midnight,
  neon signs reflected in puddles, street vendors with paper lanterns,
  a lone figure in a yellow raincoat walking away from camera,
  bokeh headlights in the distance, cinematic colour grade,
  photorealistic, sharp foreground detail, shallow depth of field" \
  --model qwen \
  --steps 4 --guidance 4.0 \
  --width 1536 --height 1024

# Using the illustrator-anime preset (qwen, 4 steps, 1024×1024)
xflux image "teenage samurai girl with cyan hair and ornate katana,
  cherry blossom storm, traditional Japanese castle background,
  dynamic action pose mid-leap, speed lines, manga crosshatching,
  cel shading, vibrant colours, anime key frame" \
  --preset illustrator-anime \
  --seed 100
```

## Model comparison

| Model | Steps | Best prompt length | Notes |
|---|---|---|---|
| `qwen` | 4 | 50–200 words | Long scene descriptions; ~38 GB peak |
| `qwen-2512` | 4 | 50–200 words | Same arch, higher-res; ~39 GB peak |
| `dev` | 20 | 20–60 words | Concise, precise; guidance matters more |

## Guidance tuning

For `qwen`, `--guidance 4.0` is the sweet spot for detailed prompts.
Higher guidance (5.0+) sharpens adherence but can oversaturate colours.
Lower guidance (2.0–3.0) adds painterly looseness.

```bash
# Loose, painterly output
xflux image "<long prompt>" --model qwen --steps 4 --guidance 2.5 --seed 42

# Sharp, adherent output
xflux image "<long prompt>" --model qwen --steps 4 --guidance 5.0 --seed 42
```

## Iterating with qwen-edit

After a good `qwen` base, use `qwen-edit` with `--image` to evolve the
illustration without starting fresh. Edit degree is controlled by the prompt
instruction and `--guidance` — not by `--strength` (which is silently
discarded for edit models). Pass the same `--seed` for consistency across
iterations.

## Source-verified commands

- `--model qwen` — `src/xgen/model_registry.py` line 135
- `--model qwen-2512` — `src/xgen/model_registry.py` line 309
- `--preset illustrator-anime` — `src/xgen/presets/builtin/illustrator-anime/`
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
