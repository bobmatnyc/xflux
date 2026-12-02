---
name: Detail Upscale
description: >
  Two-pass workflow: generate a fast composition draft with zimage-turbo,
  then refine it with dev-controlnet-upscaler to add fine detail. Use when
  you want high-quality output without paying full dev steps up front.
---

# Detail Upscale (Two-Pass Workflow)

## When to use

You want a high-resolution, detail-rich final image but need to explore
composition cheaply first. The two-pass approach:
1. Draft: `zimage-turbo` at reduced size — 4 steps, instant feedback
2. Polish: `dev-controlnet-upscaler` using the draft as the control image —
   adds texture, detail, and resolution fidelity

This produces sharper results than simple `--image --strength` upscaling
because the ControlNet upscaler is specifically trained for detail injection.

## Core technique

**Pass 1 — composition draft:**
```bash
# Fast draft at half resolution for composition review
xflux image "coastal lighthouse at sunset, dramatic clouds" \
  --model zimage-turbo \
  --width 576 --height 768 \
  --seed 42
# Output: output/YYYY-MM-DD/coastal-lighthouse..._zimage-turbo_42_<ts>.png
```

**Pass 2 — detail polish:**
```bash
# Use the draft as the control image for the upscaler
xflux image "coastal lighthouse at sunset, dramatic clouds, photorealistic" \
  --model dev-controlnet-upscaler \
  --control-image output/YYYY-MM-DD/coastal-lighthouse..._zimage-turbo_42_<ts>.png \
  --controlnet-strength 0.60 \
  --width 1152 --height 1536 \
  --steps 20 --guidance 4.0 \
  --seed 42
```

## Recommended parameters

| Parameter | Draft pass | Polish pass |
|---|---|---|
| Model | `zimage-turbo` | `dev-controlnet-upscaler` |
| Steps | 4 (default) | 20 |
| Width/Height | ~half final size | Final size |
| `--controlnet-strength` | N/A | 0.55–0.70 |
| `--seed` | pick seed | Same seed for consistency |

`--controlnet-strength` for the upscaler:
- `0.50–0.60`: upscaler adds significant new detail (can diverge from draft)
- `0.60–0.75`: faithful upscale with moderate detail injection
- `0.80+`: very faithful — little new detail, essentially a clean resize

## Practical example — portrait session

```bash
# 1. Rapid seed sweep at 512×512
xflux image "studio portrait, rembrandt lighting, professional headshot" \
  --model zimage-turbo --width 512 --height 512 --seed 100
xflux image "studio portrait, rembrandt lighting, professional headshot" \
  --model zimage-turbo --width 512 --height 512 --seed 200
xflux image "studio portrait, rembrandt lighting, professional headshot" \
  --model zimage-turbo --width 512 --height 512 --seed 300

# 2. Pick best seed (e.g. 200) — polish to 1152×1536
xflux image "studio portrait, rembrandt lighting, professional headshot" \
  --model dev-controlnet-upscaler \
  --control-image <path-to-seed-200-draft.png> \
  --controlnet-strength 0.65 \
  --width 1152 --height 1536 \
  --steps 20 --seed 200
```

## Source-verified commands

- `--model zimage-turbo` — `src/xgen/model_registry.py` line 124
- `--model dev-controlnet-upscaler` — `src/xgen/model_registry.py` line 251
- `--control-image` — `src/xgen/cli.py` (image command)
- `--controlnet-strength` — `src/xgen/cli.py` (image command)
