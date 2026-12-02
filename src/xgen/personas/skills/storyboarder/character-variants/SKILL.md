---
name: Character Variants
description: >
  The full character-variant lifecycle: declare or generate variants, review
  candidates, and approve the chosen one into a versioned ref. Covers the exact
  variant subcommand tree, the @variant shot syntax, and derived_from lineage.
---

# Character Variants

## When to use

A single character often appears in multiple costumes, ages, moods, or lighting
states. Variants let a shot reference `char@variant` shorthand so the right
description delta and refs apply automatically. This skill covers the complete
`xgen project character variant` subcommand tree and the approve workflow.

## The variant subcommand tree

`variant` is nested under `character`. All four take the **character id as a
positional argument**:

```bash
xgen project character variant add <char_id>    --id <variant_id> [...]
xgen project character variant list <char_id>
xgen project character variant show <char_id> <variant_id>
xgen project character variant approve <char_id> --as <variant_id> (--index N | --candidate PATH)
```

## Lifecycle 1 — declare a variant up front

Use `variant add` when you already know the costume/mood and (optionally) have
refs. The variant id is the `--id` option (not positional):

```bash
xgen project character variant add ada \
  --id winter_coat \
  --kind wardrobe \
  --description-delta "wearing a heavy charcoal winter coat, scarf up" \
  --ref refs/ada__winter_coat__base.png \
  --seed 200
```

Flags: `--id` (required), `--kind` (wardrobe|age|mood|injury|lighting|other,
default `other`), `--description-delta`, `--ref` (repeatable, overrides base
refs), `--ref-strength`, `--derived-from <variant_id>`, `--seed`, `--instruction`,
`--force`. Deriving a variant from itself raises `E_VARIANT_CYCLE`; deriving from
an unknown variant raises `E_VARIANT_UNKNOWN`.

## Lifecycle 2 — generate candidates → review → approve

The discovery workflow: generate edit candidates from a base ref or an existing
variant, review them, then approve the best one.

```bash
# 1. Generate 3 candidate edits via qwen-edit (seeds: seed + i*100)
xgen project character adjust ada \
  --instruction "add a heavy winter coat and scarf" \
  --count 3 --seed 100

# Candidates land in output/character/ada/candidates/ with a candidates.json
# sidecar mapping each index → {path, seed}.

# 2. Approve candidate index 1 as a new versioned variant
xgen project character variant approve ada \
  --as winter_coat \
  --index 1

# OR approve a specific image by path (--candidate, not --index)
xgen project character variant approve ada \
  --as winter_coat \
  --candidate output/character/ada/candidates/cand1_200.png
```

### approve — exact argument shape

```
xgen project character variant approve <char_id>     # positional, required
  --as <variant_id>          # required option: variant id to create/update
  --index <N>                # select candidate N from candidates.json
  --candidate <path>         # OR approve this image file directly
  --instruction <note>       # optional lineage note
  --derived-from <id>        # optional lineage parent ('base' or a variant id)
  --project <path>
  --json
```

Rules (verified):
- `char_id` is **positional**; `--as` is a **required option**.
- You must pass **exactly one** of `--index` or `--candidate`. Passing neither, or
  both, fails with `E_NOT_FOUND` (exit 4).
- approve copies the image to `refs/{char_id}__{variant_id}__v{N}.png`, where N is
  `1` for a new variant or `previous + 1` on re-approve (version auto-bumps).
- It records lineage: `derived_from`, `derived_via="qwen-edit"`, `approved_at`,
  and (from the sidecar with `--index`) the candidate `seed`.
- A missing candidate file or missing `candidates.json` raises
  `E_CANDIDATE_NOT_FOUND` (exit 4); an unknown character raises
  `E_CHARACTER_UNKNOWN` (exit 3).

## Iterate from a variant (lineage chain)

Adjust from an existing variant instead of the base ref using `--from`:

```bash
xgen project character adjust ada \
  --instruction "add a faint cyberpunk glow to the eyes" \
  --from winter_coat --count 3 --seed 300

xgen project character variant approve ada \
  --as winter_coat_glow \
  --index 0 \
  --derived-from winter_coat
```

`derived_from` records the lineage chain. Note the **compound-drift risk**:
each generative hop accumulates identity drift, so keep chains short and re-anchor
to a clean base when fidelity slips.

## Reference a variant in a shot

```bash
xgen project storyboard add --id s02_001 --scene s02 \
  --character ada@winter_coat \
  --action "Ada crosses the frozen square"
```

`ada@winter_coat` is parsed into `(ada, winter_coat)`; the variant's
description_delta and refs are applied on top of the base character.

## Inspect

```bash
xgen project character variant list ada --json
xgen project character variant show ada winter_coat --json
```

## Source-verified commands

- `variant approve <char_id> --as <id> --index N | --candidate PATH` — `src/xgen/project/cli.py` lines 880–960
- `--candidate` and `--index` are mutually exclusive, one required — `src/xgen/project/cli.py` lines 941–960
- approve copies to `refs/{char_id}__{variant_id}__v{N}.png`, version auto-bumps — `src/xgen/project/cli.py` lines 1054–1068
- `variant add <char_id> --id ... --kind ...` — `src/xgen/project/cli.py` lines 545–610
- `E_VARIANT_CYCLE` / `E_VARIANT_UNKNOWN` checks on derived_from — `src/xgen/project/cli.py` lines 656–678
- `variant list <char_id>` / `variant show <char_id> <variant_id>` — `src/xgen/project/cli.py` lines 723, 800–809
- `character adjust <char_id> --instruction --from --count --seed` — `src/xgen/project/cli.py` lines 1139–1168
- `char@variant` parsing — `src/xgen/project/schema.py` `parse_char_ref` lines 700–714
