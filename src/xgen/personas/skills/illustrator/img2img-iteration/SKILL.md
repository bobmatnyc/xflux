---
name: Image-to-Image Iteration
description: >
  Use --image + --strength to evolve an existing illustration along a denoising
  ladder, from rough redraw to locked detail. Use when refining a draft instead
  of generating from scratch.
---

# Image-to-Image Iteration

## When to use

You already have an image — a rough sketch, a previous render, a photo — and
you want the next version to build on it rather than start over. The
`--strength` flag controls how much the model is allowed to change.

Two model families support `--image`:

- **t2i models like `dev`**: img2img mode. `--strength` is **required** when
  you pass `--image` — it sets the denoising amount.
- **edit models like `qwen-edit`**: `--image` is the source reference;
  edit degree is controlled by the **prompt instruction** and `--guidance`
  (not by `--strength` — strength is silently discarded for edit models).

## The strength ladder

`--strength` is a 0.0–1.0 float. Lower preserves the source; higher rewrites it.

| Strength | Effect | Use for |
|---|---|---|
| 0.85 | Rough draft — most of the source is redrawn | Turning a sketch into a render |
| 0.50 | Variation — clear changes, recognisable base | Exploring alternatives |
| 0.30 | Locked detail — minor refinement only | Polishing a near-final image |

## dev (t2i img2img)

```bash
# Rough draft: redraw a loose sketch into a finished illustration
xflux image "a knight in ornate silver armour, dramatic lighting,
  detailed illustration" \
  --model dev \
  --image rough-sketch.png \
  --strength 0.85 \
  --steps 20 --guidance 3.5 --seed 42

# Variation: same base, explore a different rendering
xflux image "a knight in ornate silver armour, dramatic lighting" \
  --model dev --image render-v1.png \
  --strength 0.5 --steps 20 --seed 7

# Locked detail: subtle polish, keep composition intact
xflux image "a knight in ornate silver armour, sharper highlights" \
  --model dev --image render-v2.png \
  --strength 0.3 --steps 20 --seed 7
```

Remember: for `dev`, omitting `--strength` while passing `--image` is an
error. Always set it.

## qwen-edit (edit mode)

`qwen-edit` is an instruction-based editor — the prompt describes **what to
change**. Edit degree is controlled by prompt phrasing and `--guidance`, not
by `--strength` (`--strength` is silently discarded for edit models).

```bash
# Edit an existing illustration; --image is the source reference
xflux image "make the armour gold instead of silver, warmer lighting" \
  --model qwen-edit \
  --image render-final.png \
  --steps 4 --guidance 4.0 --seed 42
```

For smaller changes, write a conservative prompt ("slightly warm up the
lighting"). For bigger changes, use a more directive prompt and raise
`--guidance` (e.g. `--guidance 5.0`).

## Iteration loop

Feed each output back in as the next `--image`. Keep `--seed` fixed to limit
structural drift, and step *down* the ladder as you converge:

```bash
# Pass 1 — establish (high strength)
xflux image "<prompt>" --model dev --image draft.png --strength 0.8 --seed 42
# Pass 2 — refine (medium strength) on the pass-1 output
xflux image "<prompt>" --model dev --image pass1.png --strength 0.45 --seed 42
# Pass 3 — polish (low strength) on the pass-2 output
xflux image "<prompt>" --model dev --image pass2.png --strength 0.25 --seed 42
```

## Related skills

- For instruction-based edits without a strength ladder, see `kontext-editing`.
- For regenerating a masked region only, see `fill-inpaint`.
- To keep a character stable across many img2img passes, see
  `character-consistency`.

## Source-verified commands

- `--model dev` (t2i, img2img via --strength) — `src/xgen/model_registry.py` line 105
- `--model qwen-edit` (edit) — `src/xgen/model_registry.py` line 156
- `--image` — `src/xgen/cli.py` (image command, `image` parameter)
- `--strength` (0.0–1.0, t2i models only; silently discarded for edit models) — `src/xgen/cli.py` (image command)
- `--guidance` — `src/xgen/cli.py` (image command, `guidance` parameter)
