---
name: Commercial-Safe Generation
description: >
  Generate illustrations with the Apache-2.0 licensed FLUX.2 Klein models
  (flux2-klein-4b, flux2-klein-9b) for client and commercial work. Use when
  license permissiveness matters more than any single feature.
---

# Commercial-Safe Generation

## When to use

For client deliverables, products, or anything where you need a permissively
licensed model, reach for the FLUX.2 Klein family. Both `flux2-klein-4b` and
`flux2-klein-9b` are **Apache-2.0 licensed**.

Pick by memory and quality budget:

| Model | Default steps | Default guidance | Peak memory | Use for |
|---|---|---|---|---|
| `flux2-klein-4b` | 20 | 3.5 | ~16 GB | Lighter, faster, lower-RAM machines |
| `flux2-klein-9b` | 20 | 3.5 | ~32 GB | Higher quality / more detail |

## Core technique

```bash
# 4B — lower memory footprint
xflux image "a friendly robot mascot waving, flat vector style,
  clean studio background, brand illustration" \
  --model flux2-klein-4b \
  --steps 20 --guidance 3.5 --seed 42

# 9B — higher quality for hero artwork
xflux image "a sweeping fantasy city skyline at golden hour,
  cinematic concept art, intricate architecture" \
  --model flux2-klein-9b \
  --steps 20 --guidance 3.5 --seed 42
```

## No user-side negative prompt

Both Klein models have `supports_negative_prompt=False`. You **cannot** pass a
negative prompt — steer away from unwanted content through positive phrasing
in the prompt itself (e.g. "clean uncluttered background, single subject,
sharp focus").

## Guidance and CFG

`--guidance` greater than `1.0` enables classifier-free guidance. The default
`3.5` already runs with CFG on, so you get prompt-adherent output out of the
box. Nudge it up for tighter adherence, down for more creative latitude:

```bash
# Tighter adherence
xflux image "minimalist line-art logo of a mountain" \
  --model flux2-klein-4b --guidance 4.5 --steps 20 --seed 7

# Looser, more painterly
xflux image "a dreamy abstract background, soft gradients" \
  --model flux2-klein-9b --guidance 2.5 --steps 20 --seed 7
```

## Choosing between 4B and 9B

- Start with `flux2-klein-4b` if you are memory-constrained or iterating fast;
  ~16 GB peak fits comfortably alongside other work.
- Move to `flux2-klein-9b` for final hero pieces where detail and fidelity
  justify the ~32 GB peak.
- Both default to 20 steps — there is no step-count penalty for choosing 9B.

## The dark-concept preset

The built-in `illustrator-concept-dark` preset uses `flux2-klein-9b` at 20
steps, 1152×1536 — a ready-made commercial-safe dark concept recipe:

```bash
xflux image "a derelict space station drifting past a gas giant,
  ominous scale, volumetric light" \
  --preset illustrator-concept-dark --seed 42
```

## Related skills

- To bottle a commercial-safe recipe into a `--preset`, see `preset-authoring`.
- To browse styles across all models, see `style-library`.
- To direct the color scheme, see `color-palette`.

## Source-verified commands

- `--model flux2-klein-4b` (Apache-2.0, no negative prompt) —
  `src/xgen/model_registry.py` line 172
- `--model flux2-klein-9b` (Apache-2.0, no negative prompt) —
  `src/xgen/model_registry.py` line 182
- `--preset illustrator-concept-dark` —
  `src/xgen/presets/builtin/illustrator-concept-dark/`
- `--guidance` (default 3.5, CFG when > 1.0) —
  `src/xgen/cli.py` (image command, `guidance` parameter)
