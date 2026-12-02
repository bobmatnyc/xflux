---
name: Reference Management
description: >
  Manage character and variant reference images: the refs/ directory, how
  refs attach to characters and variants, the candidate → approval gate, the
  versioned ref naming scheme, and how refs are content-fingerprinted for caching.
---

# Reference Management

## When to use

Consistent characters depend on clean, well-managed reference images. This skill
covers where refs live, how they attach to characters and variants, the approval
gate that promotes candidates to refs, and how the cache fingerprints them.

## The refs/ directory

`project init` creates a `refs/` directory at the project root for approved
reference images. The starter `.gitignore` excludes `output/` (renders) but keeps
`refs/` — approved refs are small, text-adjacent project state worth tracking.

## How refs attach to a character

A `Character` carries a `refs` list (paths) plus `ref_strength`:

- `refs: list[Path]` — `refs[0]` is the **primary identity anchor**; later refs
  are supplemental views.
- `ref_strength: float` — identity-preservation strength `0.0..1.0` (default
  `0.75`; 0 = free, 1 = locked).

```bash
xgen project character add \
  --id ada --name "Ada Chen" \
  --description "30s, short black hair with undercut" \
  --ref refs/ada-base.png \
  --ref-strength 0.8 \
  --seed 777
```

`--ref` is repeatable (first is primary). `--ref-strength` sets identity fidelity.

## How refs attach to a variant

A `CharacterVariant` has its own `refs` (which override the base character's refs
for that variant) and an optional `ref_strength`. Variant refs are normally
created by the approval gate, not hand-listed.

## The candidate → approval gate

Generated edits are **candidates**, not refs, until approved. This gate is what
keeps `refs/` curated.

```bash
# 1. Generate candidates (NOT refs yet) → output/character/ada/candidates/
xgen project character adjust ada \
  --instruction "refine the eyes, clean up the hair" \
  --count 3 --seed 100

# 2. Approve the chosen candidate → copies into refs/ as a versioned variant ref
xgen project character variant approve ada --as v1 --index 1
```

Candidates live under `output/character/{char_id}/candidates/` with a
`candidates.json` sidecar mapping each index to its path and seed. Only after
`variant approve` does an image become a tracked ref.

## Versioned ref naming

`variant approve` copies the candidate to a deterministic versioned path:

```
refs/{char_id}__{variant_id}__v{N}.png
```

e.g. `refs/ada__winter_coat__v1.png`. Re-approving the same variant bumps the
version (`v2`, `v3`, …) and the manifest records the new ref, `derived_from`,
`derived_via`, `approved_at`, and the candidate seed. This makes every variant
ref reproducible and auditable.

## Why approval matters for shots

Shots reference characters and `char@variant`. A shot only renders consistently
once its character/variant has an approved ref in `refs/`. A missing ref surfaces
as `E_REF_MISSING` (exit 4) from `validate`, and `character adjust` on a variant
with no refs raises `E_REF_MISSING` too. Approve a candidate first.

## Reference fingerprinting (cache impact)

The build cache fingerprints refs by **content**, not filename or mtime. For each
ref file, `hash_resolved_shot` hashes the ref's path plus a SHA-256 of the file's
**bytes** (or a `MISSING` marker if absent). Consequences:

- Editing or replacing a ref image (same filename) changes the shot hash → the
  shot goes **stale** and re-renders.
- An absent ref hashes differently from a present one (`MISSING` marker), so
  adding the file later also invalidates correctly.
- Approving a new variant version (new ref path + content) changes the hash.

Use `xgen project status --json` to see which shots went stale after a ref change.

## Naming and hygiene tips

- Keep `refs/` to **approved** anchors only; leave exploration in `output/`.
- Let `variant approve` own the versioned naming — don't hand-rename refs, or you
  break the manifest's recorded ref paths.
- `refs[0]` is the anchor; order supplemental refs deliberately.

## Source-verified facts

- `Character.refs` (first is primary) and `ref_strength` (default 0.75) — `src/xgen/project/schema.py` lines 494–502
- `CharacterVariant.refs` / `ref_strength` override base — `src/xgen/project/schema.py` lines 333–336
- `character add --ref --ref-strength` — `src/xgen/project/cli.py` lines 339–349
- candidates dir `output/character/{id}/candidates/` + `candidates.json` sidecar — `src/xgen/project/cli.py` lines 1263–1331
- approve copies to `refs/{char_id}__{variant_id}__v{N}.png`, version bumps — `src/xgen/project/cli.py` lines 1054–1068
- ref content fingerprint = SHA-256 of file bytes (or `MISSING`) — `src/xgen/project/hashing.py` lines 146–157
