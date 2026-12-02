---
name: Style Transfer (Redux)
description: >
  Transfer the visual style of one or more reference images onto a new subject
  using FLUX Redux (--style-ref + --redux-strength) on the dev model. Use when
  you want a new illustration that matches an existing look.
---

# Style Transfer (Redux)

## When to use

You have a reference image whose style you love — palette, brushwork, mood —
and you want to render a *different* subject in that same style. FLUX Redux
conditions generation on a reference image rather than copying its content.

Redux is supported on `dev` (`supports_redux=True`). Pass one or more
`--style-ref` images and dial the influence with `--redux-strength`.

## Core technique

```bash
# Single reference: render a new subject in the reference's style
xflux image "a lighthouse on a rocky cliff at sunset" \
  --model dev \
  --style-ref reference-painting.png \
  --redux-strength 0.7 \
  --steps 20 --guidance 3.5 --seed 42
```

`--redux-strength` is a 0.0–1.0 float controlling how strongly the reference
style dominates the output.

## Redux-strength calibration

| Range | Effect | Use when |
|---|---|---|
| 0.50–0.60 | Light — subject leads, style hints through | Subject must stay literal |
| 0.65–0.75 | Balanced — style and subject share weight | Default starting point |
| 0.75–0.85 | Strong — reference style dominates | You want a faithful style match |

Start at `0.7`. If the output ignores your prompt, lower it; if it does not
look enough like the reference, raise it.

```bash
# Light transfer — keep the subject literal, borrow only a hint of style
xflux image "a vintage bicycle leaning on a brick wall" \
  --model dev --style-ref watercolor-ref.png \
  --redux-strength 0.55 --steps 20 --seed 7

# Strong transfer — fully adopt the reference look
xflux image "a vintage bicycle leaning on a brick wall" \
  --model dev --style-ref watercolor-ref.png \
  --redux-strength 0.82 --steps 20 --seed 7
```

## Multiple references

Repeat `--style-ref` to blend several references. The model fuses their
styles, which is useful for averaging out idiosyncrasies of any single image.

```bash
# Blend two style references
xflux image "a quiet cafe interior, morning light" \
  --model dev \
  --style-ref ref-palette.png \
  --style-ref ref-brushwork.png \
  --redux-strength 0.72 \
  --steps 20 --guidance 3.5 --seed 42
```

## Reference precedence with presets and themes

When a preset or theme also defines redux reference images, the resolution
order is: **explicit `--style-ref` wins, then theme refs, then preset refs.**
So an explicit `--style-ref` on the command line always overrides any refs
baked into a preset or theme.

## Tips

- Keep `--seed` fixed while sweeping `--redux-strength` so you isolate the
  effect of strength alone.
- Redux conditions *style*, not composition — use your prompt to drive layout.
- For instruction-based edits to an existing image (not style transfer),
  use `dev-kontext` instead — see the `kontext-editing` skill.
- To bottle a set of references into a reusable bundle, see `preset-authoring`
  (`redux_reference_images` + `redux_strength` fields).

## Source-verified commands

- `--model dev` (supports_redux) — `src/xgen/model_registry.py` line 105
- `--style-ref` (repeatable) — `src/xgen/cli.py` (image command, multiple references)
- `--redux-strength` — `src/xgen/cli.py` (image command, 0.0–1.0)
- Redux ref precedence — `src/xgen/request_builder.py` (explicit > theme > preset)
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
