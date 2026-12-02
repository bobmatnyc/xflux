# xgen Narrative Pipeline

The `xgen project` sub-command group turns a versioned YAML manifest into
consistent stills and per-shot video clips, then assembles them into a finished
film — entirely local, offline-safe, agentic-first.

## Concepts

| Term | Meaning |
|---|---|
| **Manifest** | `xgen-project.yaml` — single source of truth for the whole project |
| **Character** | A named actor with reference images, style tokens, a seed |
| **Scene** | A location / mood block that multiple shots share |
| **Shot** | One camera cut: references a scene and N characters; has action, camera, overrides |
| **ResolvedShot** | Flat record with every inherited field already merged |
| **Plan** | Resolve all shots, hash their inputs, write `xgen-project.lock.json` — no rendering |
| **Status** | Read-only audit of per-shot state (planned / stills-ready / video-ready / stale) |
| **Lock file** | `xgen-project.lock.json` — tracks planned hash, seed, and artifact paths per shot |

## Inheritance chain (highest → lowest priority)

```
shot.overrides → character-level defaults → scene → project.defaults → built-in
```

Seed derivation is deterministic:
```
effective_seed = project.defaults.seed_base + shot_index * project.defaults.seed_step
```
A per-shot `overrides.seed` pins that shot to a fixed value regardless of position.

## Quick start

```bash
# 1. Create a project (positional path argument)
uv run xgen project init my-film --name "my-film"
cd my-film

# 2. Add a character
uv run xgen project character add \
  --id hero \
  --name "Ada" \
  --description "30s scientist with short dark hair" \
  --ref refs/ada-01.jpg

# 3. Add a scene
uv run xgen project scene add \
  --id lab \
  --setting "underground laboratory, concrete walls" \
  --lighting "cold blue fluorescent overhead" \
  --style "cinematic, high contrast"

# 4. Add a shot
uv run xgen project storyboard add \
  --id s01 \
  --scene lab \
  --character hero \
  --action "Ada examines a glowing specimen" \
  --camera "low angle, slow push in"

# 5. Validate (instant, no model needed)
uv run xgen project validate

# 6. Plan (resolves seeds + hashes; writes lock file — still no rendering)
uv run xgen project plan --json

# 7. Check status
uv run xgen project status --json

# 8. Render stills (and optionally video clips)
uv run xgen project render --json
# uv run xgen project render --video --json   # render + clips
# uv run xgen project assemble --json         # assemble clips into film
```

## Command reference

All commands support `--json` for machine-readable output and stable exit codes.

### `project init`

```
uv run xgen project init <path> [--name <name>] [--force] [--dry-run] [--json]
```

Scaffolds:
- `xgen-project.yaml` — manifest with sensible defaults
- `refs/` — directory for character reference images
- `renders/` — output directory for stills and clips

### `project validate`

```
uv run xgen project validate [--json]
```

Runs full semantic validation offline:
- Duplicate IDs (characters, scenes, shots)
- Every shot's scene and character IDs exist
- Reference files exist on disk
- Frames valid for backend (wan: 4n+1; mflux: ≥1)
- Dimensions are even (libx264 requirement)

Exit 0 = valid. Exit 3 = validation errors.

### `project character add|list|show`

```
uv run xgen project character add --id <id> --name <name> [options]
uv run xgen project character list [--json]
uv run xgen project character show <id> [--json]
```

`character add` options: `--description`, `--ref` (repeatable), `--ref-strength`,
`--model`, `--seed`, `--style`, `--prompt-template`, `--force`.

### `project scene add|list|show`

```
uv run xgen project scene add --id <id> [options]
uv run xgen project scene list [--json]
uv run xgen project scene show <id> [--json]
```

`scene add` options: `--setting`, `--lighting`, `--composition`, `--style`,
`--style-ref`, `--force`.

### `project storyboard add|list|show`

```
uv run xgen project storyboard add --id <id> --scene <scene_id> [options]
uv run xgen project storyboard list [--json]
uv run xgen project storyboard show <id> [--json]
```

`storyboard add` options: `--character` (repeatable), `--action`, `--camera`,
`--pose`, `--frames`, `--duration`, `--backend`, `--model`, `--width`, `--height`,
`--seed`, `--continuity-from`, `--after`, `--force`.

### `project plan`

```
uv run xgen project plan [--shot <id>] [--all] [--json]
```

Resolves every shot (or named shots), computes input hashes, writes the lock file.
Outputs a per-shot table with: seed, model, dimensions, video config, hash,
estimated render time. Does NOT call any model.

### `project status`

```
uv run xgen project status [--shot <id>] [--json]
```

Read-only. Compares current resolved hash against lock file entries and checks
artifact paths on disk. Each shot reports one of:

| Status | Meaning |
|---|---|
| `planned` | In lock file but no artifacts on disk |
| `stills-ready` | Still image rendered, video not yet |
| `video-ready` | Both still and video present |
| `stale` | Inputs changed since last plan/render |
| `error` | Lock entry present but hash comparison failed |

### `project render`

```
uv run xgen project render [--shot <id>] [--all] [--video] [--stills-only]
                            [--force] [--dry-run] [--motion <method>] [--json]
```

Renders stills for planned/stale shots (content-hash skip-if-fresh). Acquires
the machine-global render lock before loading any model.

- `--video` / `--no-video`: also render video clips per shot after stills
- `--stills-only`: render only stills even when `--video` is set
- `--shot <id>`: render specific shots; repeatable
- `--force`: re-render even if the shot is already fresh

### `project assemble`

```
uv run xgen project assemble [--dry-run] [--json]
```

Concatenates all video clips in storyboard order into a single film file using
ffmpeg. Runs after `render --video`. Exits with `E_CLIP_MISSING` (exit 5) if
any clip is absent.

## Output directory layout

```
<project-dir>/
  xgen-project.yaml          # manifest (source of truth)
  xgen-project.lock.json     # planned hashes and artifact paths
  refs/                      # character reference images
  renders/
    <shot-id>/
      still.<hash_short>.png # rendered still
      video.<hash_short>.mp4 # assembled video clip
```

## Error codes

| Code | Exit | Meaning |
|---|---|---|
| `E_NO_PROJECT` | 2 | No xgen-project.yaml found in directory tree |
| `E_MANIFEST_NOT_FOUND` | 2 | Manifest file path does not exist |
| `E_MANIFEST_INVALID` | 3 | YAML parse or schema validation error |
| `E_SCHEMA_VERSION` | 3 | Unsupported manifest `version` field |
| `E_DUPLICATE_ID` | 3 | Two characters / scenes / shots share an id |
| `E_SHOT_UNKNOWN` | 3 | Shot references an id not in storyboard |
| `E_SCENE_UNKNOWN` | 3 | Shot references a scene id not in `scenes:` |
| `E_CHARACTER_UNKNOWN` | 3 | Shot references a character id not in `characters:` |
| `E_FRAMES_INVALID` | 3 | Frame count violates backend constraint (wan: must be 4n+1) |
| `E_DIM_INVALID` | 3 | Width or height is odd (libx264 requires even) |
| `E_VARIANT_UNKNOWN` | 3 | Shot references a variant id that does not exist on its character |
| `E_VARIANT_EXISTS` | 3 | Variant id already exists and `--force` not set |
| `E_VARIANT_CYCLE` | 3 | Variant `derived_from` chain forms a cycle |
| `E_MOVE_INVALID` | 3 | CameraMove field value is invalid |
| `E_REF_MISSING` | 4 | A `refs:` path for a character does not exist on disk |
| `E_NOT_FOUND` | 4 | Named character / scene / shot not found |
| `E_CANDIDATE_NOT_FOUND` | 4 | `character approve` candidate index out of range |
| `E_BACKEND_UNAVAILABLE` | 5 | Required model backend is not available |
| `E_STILL_MISSING` | 5 | Still required for motion/continuity but not rendered yet |
| `E_FFMPEG_MISSING` | 5 | ffmpeg not found on PATH (required for clip assembly) |
| `E_CLIP_MISSING` | 5 | Clip file absent when `assemble` is called |
| `E_INTERP_BACKEND_UNAVAILABLE` | 5 | Interpolation backend prerequisites missing |
| `E_RENDER_FAILED` | 6 | Generator raised an error during rendering |
| `E_RSS_EXCEEDED` | 6 | MemoryGuard killed the render process (RSS exceeded limit) |
| — (MemoryGuard) | 137 | Hard RSS kill via `os._exit(137)` — raise `--max-rss` or reduce model |

See `docs/agentic-usage.md` for agent error-recovery recipes.
