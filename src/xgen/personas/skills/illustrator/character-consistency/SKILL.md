---
name: Character Consistency
description: >
  Keep a character looking the same across multiple illustrations using fixed
  seeds, Redux style refs, and qwen-edit reference loops. Use when you need a
  recurring character on-model across images.
---

# Character Consistency

## When to use

A single great character render is easy; making the *same* character appear
consistently across many images is the hard part. There is no character-lock
flag — consistency comes from technique. Three strategies, often combined.

## Strategy 1 — Fixed seed + consistent descriptors

Lock `--seed` and reuse an identical block of character descriptors across
prompts. The seed stabilises the latent; the descriptors stabilise identity.

```bash
# Establish the canonical descriptor block + seed
xflux image "Mira, a young cartographer with copper curls, green eyes,
  a freckled face, a worn leather satchel and a teal scarf,
  standing at a harbour, detailed illustration" \
  --model qwen --steps 4 --guidance 4.0 --seed 1234

# Reuse the SAME descriptor block + SAME seed, new scene
xflux image "Mira, a young cartographer with copper curls, green eyes,
  a freckled face, a worn leather satchel and a teal scarf,
  reading a map in a candlelit study, detailed illustration" \
  --model qwen --steps 4 --guidance 4.0 --seed 1234
```

Keep the identity clause verbatim — paraphrasing drifts the character.

## Strategy 2 — Redux style ref for visual consistency

Use a strong reference render of the character as a `--style-ref` so new images
inherit its look. This locks rendering style and palette more than identity.

```bash
xflux image "the same cartographer character climbing a cliff trail" \
  --model dev \
  --style-ref mira-canonical.png \
  --redux-strength 0.75 \
  --steps 20 --guidance 3.5 --seed 1234
```

See `style-transfer-redux` for full redux-strength calibration. Combine with
Strategy 1's descriptor block for the strongest lock.

## Strategy 3 — qwen-edit reference loop

Use the canonical character image as the `--image` base and edit it into new
poses or scenes. Because the source *is* the character, identity carries over.

```bash
# Re-pose the established character from its canonical render
xflux image "show this character sitting at a campfire at night,
  warm firelight on her face" \
  --model qwen-edit \
  --image mira-canonical.png \
  --steps 4 --guidance 4.0 --seed 1234
```

For `qwen-edit`, edit degree comes from the prompt instruction and `--guidance`
— not from `--strength` (which is silently discarded for edit models). Keep
the prompt specific for conservative re-poses; raise `--guidance` (e.g.
`--guidance 5.0`) for more directive changes. For the img2img strength ladder
on t2i models only, see `img2img-iteration`.

## Combining strategies

The most robust recipe stacks all three: a verbatim descriptor block, a fixed
seed, and either a Redux ref or a qwen-edit base derived from one approved
canonical render. Approve one "hero" image first, then derive everything else
from it.

## When to graduate to the project pipeline

For multi-shot sequences — storyboards, comics, narrative sets with many
panels — ad-hoc consistency gets fragile. Graduate to the `xgen project`
pipeline, which models characters as first-class entities with formal
character approval gates, so an approved character reference flows into every
shot. Use the CLI techniques above for one-offs and small sets; use the
project pipeline when you need character continuity enforced across a whole
sequence.

## Source-verified commands

- `--model qwen` — `src/xgen/model_registry.py` line 135
- `--model qwen-edit` — `src/xgen/model_registry.py` line 156
- `--model dev` (supports_redux) — `src/xgen/model_registry.py` line 105
- `--style-ref` / `--redux-strength` — `src/xgen/cli.py` (image command)
- `--image` — `src/xgen/cli.py` (image command; `--strength` is t2i-only and silently discarded for qwen-edit)
- `--seed` — `src/xgen/cli.py` (image command, `seed` parameter)
