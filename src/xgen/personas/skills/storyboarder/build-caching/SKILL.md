---
name: Build Caching
description: >
  Understand the content-hash incremental build cache: what goes into a shot's
  SHA-256 hash, how the lockfile records freshness, what marks a shot stale,
  and how to force a rebuild. Skip-if-fresh keeps re-renders cheap.
---

# Build Caching

## When to use

The pipeline is idempotent: re-running `render` only regenerates shots whose
inputs changed. This skill explains the hash + lockfile machinery so you can
predict what will rebuild and force a rebuild when you need one.

## The lockfile

`xgen-project.lock.json` (at the project root) is the machine-owned record of what
has been planned and produced. Each shot has a `ShotLockEntry` with:

- `planned_hash` — the content hash recorded at plan/render time
- `planned_seed` — the resolved seed
- `status` — one of `planned`, `stills-ready`, `video-ready`, `stale`, `error`
- `still` / `clip` / `end_still` — artifact records (path + hash) once rendered
- `rendered_at` — UTC timestamp

`project plan` writes `planned_hash` for every shot; `render` updates the
artifact records and flips status to `stills-ready` then `video-ready`.

## What goes into a shot's content hash

`hash_resolved_shot` computes a SHA-256 (returned as `sha256:<hex>`) over the
shot's fully resolved inputs, with a null separator between fields:

- `shot_id`, `model`, `edit_model`, `width`, `height`, `seed`, `ref_strength`
- `video_backend`, `video_frames`, `video_fps`
- `prompt` (template-expanded), `continuity_from`, `style_tokens`
- `character_variants` mapping (sorted) and `character_variant_versions` mapping
- the `camera` spec (canonical JSON, sorted keys)
- `motion_method`
- `keyframes` (canonical JSON)
- for **each ref file**: its path plus a content SHA-256 of the file's **bytes**
  (or a `MISSING` marker if the file is absent — absent ≠ present)

Because refs are fingerprinted by content, replacing or editing a ref image
changes the hash even if the filename is unchanged. The 8-char `hash_short`
(first 8 hex chars) appears in output filenames and `status` / `plan` output.

Video clips have a separate `hash_clip` (still hash + backend + frames + fps +
tiling + no_compile + filtergraph, plus the end-still hash for interpolate).
The assembled film has `hash_film` over the ordered clip hashes + fps.

## What marks a shot stale

`classify_shot` compares the current resolved hash to the lockfile entry:

| Condition | Status |
|---|---|
| No lockfile entry | `planned` |
| `planned_hash` differs from current hash | `stale` |
| Hash matches, still file absent | `planned` |
| Hash matches, still present, clip absent | `stills-ready` |
| Hash matches, still + clip both present | `video-ready` |

So a shot goes **stale** whenever any hashed input changes: edit the prompt,
swap a ref image, bump a variant version, change the camera spec, motion method,
seed, dimensions, model — any of these invalidate it.

## Skip-if-fresh and forcing a rebuild

```bash
# Default render: only planned/stale shots (fresh shots are skipped)
xgen project render --stills-only

# See exactly why each shot is fresh/stale before rendering
xgen project status --json    # read shots[*].status and shots[*].reason

# Force a full rebuild (ignore the cache)
xgen project render --force

# Force one shot only
xgen project render --shot s01_001 --force

# Render every shot regardless of status (also bypasses skip-if-fresh)
xgen project render --all
```

With no `--shot`, no `--all`, and no `--force`, render selects only shots whose
hash-derived status is `planned` or `stale`. `classify_shot` never returns
`"error"` — it derives status solely from hash comparison and artifact existence.
A shot whose previous render failed (lockfile records `status: "error"`) will be
reclassified as `planned` on the next run (hash matches, still absent) and IS
selected. The render code's filter includes `"error"` as dead code, but the
effective filter is `planned` or `stale`. Both `--all` and `--force` select every
shot. The tween and render-video passes honour the same caching via `hash_clip`;
use `--force` on `tween` too.

## Source-verified facts

- Hash inputs (params + ref content fingerprints) — `src/xgen/project/hashing.py` lines 91–159
- Ref fingerprint = SHA-256 of file bytes (or `MISSING`) — `src/xgen/project/hashing.py` lines 146–157
- `hash_short` = first 8 hex chars — `src/xgen/project/hashing.py` lines 162–173
- `classify_shot` fresh/stale/ready logic — `src/xgen/project/lockfile.py` lines 139–179
- Lockfile filename `xgen-project.lock.json` — `src/xgen/project/lockfile.py` line 29
- `ShotStatus` values — `src/xgen/project/lockfile.py` line 32
- `render` default selects planned/stale/error; `--all`/`--force` select all — `src/xgen/project/cli.py` lines 2350–2362
- `--force` / `--stills-only` flags — `src/xgen/project/cli.py` lines 2254–2283
