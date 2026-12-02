# Agentic Usage Guide

Every `xgen project` command is designed for agent use:

- `--json` on every command → machine-readable, parseable output
- Stable numeric exit codes → branch without string matching
- Stable `ErrorCode` strings in JSON → precise error routing
- `--force` on all mutating commands → idempotent re-runs
- `--dry-run` semantics on `plan` and `status` → safe to call repeatedly

## Top-level command JSON output

Pass `--json` to any top-level command to get machine-readable output on
stdout (plain JSON, no Rich markup). All shapes are stable across releases.

### `image --json` — object

Emits a single JSON object on success.

```json
{
  "path": "/path/to/output/2026-07-01/images/a-red-fox-in-snow_zimage-turbo_42_20260701T142335.png",
  "prompt": "a red fox in snow",
  "seed": 42,
  "model": "zimage-turbo",
  "steps": 4,
  "guidance": null,
  "width": 512,
  "height": 512,
  "anatomy_guard": null
}
```

Field notes:
- `path` — absolute path to the generated PNG.
- `guidance` — `null` for guidance-free models (`zimage-turbo`, `schnell`).
- `anatomy_guard` — `null` when the guard is disabled or the Ollama detector is
  unavailable; otherwise a dict: `{"verdict": "clean"|"flagged"|"skipped-no-detector", "retries_used": 0}`.

### `video --json` — object

Emits a single JSON object on success. Shape is identical for both backends.

```json
{
  "video_path": "/path/to/output/2026-07-01/videos/video_zimage-turbo_42_20260701T142335.mp4",
  "prompt": "a fox running through snow, cinematic",
  "seed": 42,
  "model": "zimage-turbo",
  "backend": "mflux",
  "frames": 16,
  "fps": 12,
  "width": 480,
  "height": 272,
  "frame_paths": [
    "/path/to/output/2026-07-01/videos/frames/f1.png",
    "/path/to/output/2026-07-01/videos/frames/f2.png"
  ]
}
```

Field notes:
- `video_path` — absolute path to the assembled MP4.
- `seed` — `null` when no `--seed` was passed (backend used a random seed).
- `frames` — the frame count that was requested (not necessarily what the Wan
  subprocess produced; Wan may truncate).
- `fps` — the `--fps` value for the mflux backend; always `16` for Wan
  (read from model `config.json`).
- `frame_paths` — list of individual keyframe PNG paths (mflux backend only);
  always `[]` for `--backend wan`, which produces a single MP4 directly.

### `batch --json` — array

Emits a JSON **array** of per-prompt objects, one entry per prompt in the input file.

```json
[
  {
    "prompt": "a red fox in snow",
    "path": "/path/to/output/2026-07-01/batch/a-red-fox-in-snow_zimage-turbo_42_20260701T142335.png",
    "seed": 42,
    "model": "zimage-turbo"
  },
  {
    "prompt": "a mountain at dawn",
    "path": "/path/to/output/2026-07-01/batch/a-mountain-at-dawn_zimage-turbo_99_20260701T142401.png",
    "seed": 99,
    "model": "zimage-turbo"
  }
]
```

Field notes:
- Array length equals the number of non-blank prompts successfully generated.
- `path` — absolute path to the generated PNG.
- No error object is emitted per-item; the process exits non-zero if any generation
  fails, but successfully generated items are still included in the array.

### `run --json` — array

Emits a JSON **array** of per-line result objects. See [docs/run.md](run.md) for
the complete field reference, status values, and examples.

```json
[
  {
    "line_no": 1,
    "raw": "xflux image \"a red fox\" --model zimage-turbo",
    "normalised_args": ["image", "a red fox", "--model", "zimage-turbo"],
    "status": "ok",
    "output_paths": ["/path/to/output/2026-07-01/images/a-red-fox_zimage-turbo_42_20260701T142335.png"],
    "error": null,
    "elapsed_s": 43.2
  }
]
```

Field notes:
- `status` — one of `"ok"`, `"failed"`, `"skipped"`, `"dry-run"`.
- `elapsed_s` — wall-clock seconds; `0.0` for `skipped`/`dry-run` lines.
- `output_paths` — best-effort extraction from captured stdout; may be empty even
  on success if the command wrote output elsewhere.

### `doctor --json` — object

`xflux doctor --json` is a bash launcher subcommand (not Python). Emits an
environment-health snapshot.

```json
{
  "project_root": "/path/to/xflux",
  "uv_version": "0.5.4",
  "main_venv_exists": true,
  "python_version": "3.13.0",
  "hf_home": "/path/to/huggingface",
  "hf_home_exists": true,
  "ffmpeg_available": true,
  "wan_venv_path": "/path/to/xflux/.venv-wan/bin/python",
  "wan_venv_exists": true,
  "wan_model_dir": "/path/to/huggingface/wan-t2v-1.3b",
  "wan_model_exists": true,
  "disk_free": "128.4 GB",
  "personas": {
    "bundled_agents": 3,
    "bundled_skills": 0,
    "agents": [
      {"name": "xflux-photographer", "installed": true},
      {"name": "xflux-illustrator", "installed": false},
      {"name": "xflux-storyboarder", "installed": false}
    ],
    "skills": [
      {"persona": "photographer", "installed": false, "count": 0},
      {"persona": "illustrator", "installed": false, "count": 0},
      {"persona": "storyboarder", "installed": false, "count": 0}
    ]
  }
}
```

Field notes:
- All boolean fields are JSON booleans (not strings).
- `disk_free` — free space as a human-readable string (e.g. `"128.4 GB"`), or `""`
  when the models volume is not found.
- `personas.bundled_skills` — count of `SKILL.md` files found in the package source tree.
- `personas.agents[].installed` — `true` if the agent `.md` file is present in either
  `~/.claude/agents/` (global) or `./.claude/agents/` (local).
- `personas.skills[].count` — number of skill sub-directories currently installed for
  that persona (0 when not installed).

### `personas list --json` — array

Emits a JSON **array**, one object per available persona. See [docs/personas.md](personas.md).

```json
[
  {
    "name": "xflux-photographer",
    "description": "Photographic generation specialist ...",
    "skill_count": 0,
    "installed": true
  },
  {
    "name": "xflux-illustrator",
    "description": "Illustration and digital-art specialist ...",
    "skill_count": 0,
    "installed": false
  },
  {
    "name": "xflux-storyboarder",
    "description": "Storyboard and narrative-pipeline specialist ...",
    "skill_count": 0,
    "installed": false
  }
]
```

### `personas install --json` — object

Emits a single JSON object after install completes.

```json
{
  "installed": [
    "~/.claude/agents/xflux-photographer.md",
    "~/.claude/agents/xflux-illustrator.md",
    "~/.claude/agents/xflux-storyboarder.md"
  ],
  "skipped": [],
  "location": "~/.claude"
}
```

Field notes:
- `installed` — absolute paths of files that were written in this run.
- `skipped` — absolute paths of files that already existed and were left untouched
  (because `--force` was not passed).
- `location` — the `.claude/` root that was targeted (`--global` → `~/.claude`,
  `--local` (default) → `./.claude/` in the current working directory).

### `personas install --dry-run --json` — preview object

Emits a JSON preview object and writes **no files**. Use this for machine-readable
pre-flight checks before a real install. The `dry_run` key (always `true`) lets
parsers distinguish a preview from a real install response.

```json
{
  "dry_run": true,
  "installed": [],
  "skipped": [],
  "would_install": [
    "/path/to/myproject/.claude/agents/xflux-photographer.md",
    "/path/to/myproject/.claude/agents/xflux-illustrator.md",
    "/path/to/myproject/.claude/agents/xflux-storyboarder.md"
  ],
  "would_skip": [],
  "location": "/path/to/myproject/.claude"
}
```

Field notes:
- `dry_run` — always `true`; use this to distinguish a preview from a real install.
- `installed` / `skipped` — always `[]`; no files are written during dry-run.
- `would_install` — paths that would be created or overwritten in a real run.
- `would_skip` — paths that would be skipped because they already exist (no `--force`).
- `location` — the `.claude/` root that would be targeted.

---

## Canonical agent loop

```
init → add characters → add scenes → add shots → validate → plan → status → render → assemble
```

All steps up to and including `status` are instant and offline (no model calls).
`render` and `assemble` call the GPU and may take minutes per shot.

## Checking exit codes

```bash
uv run xgen project validate --json
echo "exit: $?"
# 0 = valid, 3 = validation errors, 2 = no manifest found
```

## Error envelope shape

Every `--json` error response follows this envelope:

```json
{
  "ok": false,
  "code": "E_MANIFEST_INVALID",
  "message": "Manifest validation failed: ...",
  "issues": [
    {
      "code": "E_DUPLICATE_ID",
      "message": "character 'hero' appears twice",
      "path": "characters[1].id",
      "details": {"id": "hero"}
    }
  ]
}
```

`issues` is present only when there are multiple sub-errors (e.g. `validate`).
`details` is present only when structured context is available.

## Success envelope shape

```json
{
  "ok": true,
  "command": "character add",
  "character": { "id": "hero", "name": "Ada", ... }
}
```

## Exit code table

| Exit | ErrorCode(s) | When to recover |
|---|---|---|
| 0 | — | Success, continue |
| 2 | `E_NO_PROJECT`, `E_MANIFEST_NOT_FOUND` | Run `project init <path>` first |
| 3 | `E_MANIFEST_INVALID`, `E_SCHEMA_VERSION`, `E_DUPLICATE_ID`, `E_SHOT_UNKNOWN`, `E_SCENE_UNKNOWN`, `E_CHARACTER_UNKNOWN`, `E_FRAMES_INVALID`, `E_DIM_INVALID`, `E_VARIANT_UNKNOWN`, `E_VARIANT_EXISTS`, `E_VARIANT_CYCLE`, `E_MOVE_INVALID` | Fix manifest then retry |
| 4 | `E_REF_MISSING`, `E_NOT_FOUND`, `E_CANDIDATE_NOT_FOUND` | Add missing file or id |
| 5 | `E_BACKEND_UNAVAILABLE`, `E_STILL_MISSING`, `E_FFMPEG_MISSING`, `E_CLIP_MISSING`, `E_INTERP_BACKEND_UNAVAILABLE` | Check backend / prerequisite availability |
| 6 | `E_RENDER_FAILED`, `E_RSS_EXCEEDED` | Check model, memory limits, or reduce resolution |
| 10 | `E_NOT_IMPLEMENTED` | Reserved / not raised in current release |
| 137 | — (MemoryGuard `os._exit`) | RSS watchdog hard-killed process; raise `--max-rss` or reduce model size |

## Idempotency patterns

### Idempotent character upsert

```bash
uv run xgen project character add \
  --id hero \
  --name "Ada" \
  --description "30s scientist" \
  --force        # safe to re-run; overwrites if exists
```

### Idempotent shot add

```bash
uv run xgen project storyboard add \
  --id s01 \
  --scene lab \
  --character hero \
  --action "Ada examines a glowing specimen" \
  --force
```

### Idempotent plan

`project plan` is always safe to re-call. It updates the lock file in place
without erasing previous artifact paths.

## JSON parsing recipes

### Python

```python
import subprocess, json

result = subprocess.run(
    ["uv", "run", "xgen", "project", "validate", "--json"],
    capture_output=True, text=True
)
data = json.loads(result.stdout)
if not data["ok"]:
    for issue in data.get("issues", []):
        print(f"{issue['code']}: {issue['message']} at {issue['path']}")
    raise SystemExit(result.returncode)
```

### Shell (jq)

```bash
OUT=$(uv run xgen project plan --json)
echo "$OUT" | jq -r '.shots[] | "\(.id) seed=\(.seed) hash=\(.hash_short)"'
```

## Full agentic workflow example

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT="my-film"
DIR="/tmp/$PROJECT"

# --- init ---
uv run xgen project init "$DIR" --name "$PROJECT"
cd "$DIR"

# --- character ---
uv run xgen project character add \
  --id hero --name "Ada" \
  --description "30s scientist with short dark hair" \
  --force

# --- scene ---
uv run xgen project scene add \
  --id lab \
  --setting "underground laboratory" \
  --lighting "cold blue fluorescent" \
  --style "cinematic, high contrast" \
  --force

# --- shots ---
uv run xgen project storyboard add \
  --id s01 --scene lab --character hero \
  --action "Ada examines a glowing specimen" \
  --camera "low angle, slow push in" --force

uv run xgen project storyboard add \
  --id s02 --scene lab --character hero \
  --action "Ada drops the specimen and steps back" \
  --camera "handheld, urgent zoom out" --after s01 --force

# --- validate ---
VALIDATE=$(uv run xgen project validate --json)
if [ "$(echo "$VALIDATE" | jq -r '.valid')" != "true" ]; then
  echo "Validation failed:" >&2
  echo "$VALIDATE" | jq '.issues[]' >&2
  exit 3
fi

# --- plan ---
PLAN=$(uv run xgen project plan --json)
echo "$PLAN" | jq -r '.shots[] | "  \(.id): seed=\(.seed) model=\(.model) ~\(.estimated_min)min"'

# --- status ---
uv run xgen project status --json | jq '.shots[] | {id, status}'

# --- render stills ---
uv run xgen project render --json

# --- render stills + video clips ---
# uv run xgen project render --video --json

# --- assemble clips into film ---
# uv run xgen project assemble --json
```

## Error recovery patterns

### E_NO_PROJECT → init

```python
if data["code"] == "E_NO_PROJECT":
    subprocess.run(["uv", "run", "xgen", "project", "init",
                    project_dir, "--name", project_name], check=True)
    # retry original command
```

### E_DUPLICATE_ID without --force

```python
if data["code"] == "E_DUPLICATE_ID":
    # Re-run with --force to overwrite
    cmd.append("--force")
    subprocess.run(cmd, check=True)
```

### E_REF_MISSING → copy file then retry

```python
if data["code"] == "E_REF_MISSING":
    for issue in data.get("issues", []):
        if issue["code"] == "E_REF_MISSING":
            missing_path = Path(issue["details"]["path"])
            # ... provide the file, then re-run validate
```

### E_SHOT_UNKNOWN in plan → check shot IDs

```python
if data["code"] == "E_SHOT_UNKNOWN":
    # List current storyboard to see valid IDs
    shots = json.loads(subprocess.check_output([
        "uv", "run", "xgen", "project", "storyboard", "list", "--json"
    ]))["shots"]
    valid_ids = [s["id"] for s in shots]
    # Correct the shot id and retry
```

## Checking mflux is not imported

The `xgen.project` package must never pull in MLX or mflux. You can verify:

```bash
python -c "
import xgen.project.cli
import sys
assert 'mflux' not in sys.modules, 'mflux leaked into project imports!'
assert 'mlx' not in sys.modules, 'mlx leaked into project imports!'
print('OK: no MLX/mflux in project imports')
"
```

All `validate`, `plan`, and `status` commands run in milliseconds with zero
model load time.
