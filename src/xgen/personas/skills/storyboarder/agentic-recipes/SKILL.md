---
name: Agentic Recipes
description: >
  Drive the xgen project pipeline from scripts: the full exit-code table, the
  --json success/error envelope shapes, and subprocess patterns for branching
  on stable ErrorCode strings instead of parsing prose.
---

# Agentic Recipes

## When to use

Any time the pipeline is driven programmatically. Every `xgen project` command
supports `--json` (machine-readable) and returns a stable numeric exit code, so
an agent loop can branch precisely without string-matching human output.

## Exit code table (verified, complete)

Exit codes come from `EXIT_CODES` in `errors.py`. Unmapped codes default to `1`.

| Exit | ErrorCodes mapped to it |
|---|---|
| 0 | success |
| 1 | fallback / generic CLI error (e.g. preset not found) |
| 2 | `E_NO_PROJECT`, `E_MANIFEST_NOT_FOUND` |
| 3 | `E_MANIFEST_INVALID`, `E_SCHEMA_VERSION`, `E_DUPLICATE_ID`, `E_SHOT_UNKNOWN`, `E_SCENE_UNKNOWN`, `E_CHARACTER_UNKNOWN`, `E_FRAMES_INVALID`, `E_DIM_INVALID`, `E_VARIANT_UNKNOWN`, `E_VARIANT_EXISTS`, `E_VARIANT_CYCLE`, `E_MOVE_INVALID` |
| 4 | `E_REF_MISSING`, `E_NOT_FOUND`, `E_CANDIDATE_NOT_FOUND` |
| 5 | `E_BACKEND_UNAVAILABLE`, `E_STILL_MISSING`, `E_FFMPEG_MISSING`, `E_CLIP_MISSING`, `E_INTERP_BACKEND_UNAVAILABLE` |
| 6 | `E_RENDER_FAILED`, `E_RSS_EXCEEDED` |
| 10 | `E_NOT_IMPLEMENTED` |

`validate` exits 3 when the manifest has semantic issues. `render` and `tween`
exit 6 if any shot errors; `assemble` exits 5 on a missing clip.

## Error envelope shape

Every `--json` error follows this envelope:

```json
{
  "ok": false,
  "code": "E_MANIFEST_INVALID",
  "message": "Manifest validation failed: ...",
  "command": "validate",
  "issues": [
    {"code": "E_DUPLICATE_ID", "message": "character 'hero' appears twice",
     "path": "characters[1].id", "details": {"id": "hero"}}
  ]
}
```

`issues` appears only for multi-error commands (e.g. `validate`); `details` only
when structured context is available. The `command` key is always present —
`_handle_project_error` always emits `{**err.to_dict(), "command": command}`.

## Success envelope shape

```json
{ "ok": true, "command": "character add", "character": { "id": "hero", "...": "..." } }
```

`status` returns `{"ok": true, "command": "status", "project": "...", "shots": [...]}`
where each shot carries `id`, `status`, `reason`, `seed`, `model`, `motion_method`,
`character_variants`, `input_hash`, `hash_short`, `planned_hash`, `still`, `clip`,
`resolved_still_path`, `resolved_clip_path`, `resolved_still_preview_path`. `plan` returns `shots` + a `summary`
with `total_shots`, `wan_clips`, `wan_motion_shots`, `estimated_total_min`.

## Subprocess recipe (Python)

```python
import subprocess, json

def run_json(*args: str) -> tuple[dict, int]:
    p = subprocess.run(["xgen", "project", *args], capture_output=True, text=True)
    return json.loads(p.stdout), p.returncode

data, rc = run_json("validate", "--json")
if not data["ok"]:
    for issue in data.get("issues", []):
        print(f"{issue['code']}: {issue['message']} at {issue['path']}")
    raise SystemExit(rc)

# Find stale shots and re-render only those
status, _ = run_json("status", "--json")
stale = [s["id"] for s in status["shots"] if s["status"] == "stale"]
for sid in stale:
    run_json("render", "--stills-only", "--shot", sid, "--json")
```

## Error-recovery branching

```python
data, rc = run_json("status", "--json")
if data.get("code") == "E_NO_PROJECT":          # exit 2
    run_json("init", ".", "--name", "film", "--json")
elif data.get("code") == "E_DUPLICATE_ID":      # exit 3
    cmd_args.append("--force")                   # re-run with --force
elif data.get("code") == "E_REF_MISSING":       # exit 4
    ...                                          # provide the file, retry
```

## Idempotency

All mutating commands take `--force` for safe re-runs (`character add`,
`scene add`, `storyboard add`, `variant add`). `plan` and `status` are read-mostly
and safe to call repeatedly. `render`/`tween` skip fresh shots unless `--force`.

## Source-verified facts

- `EXIT_CODES` map — `src/xgen/project/errors.py` lines 64–90
- `E_NO_PROJECT` → 2 — `src/xgen/project/errors.py` line 65
- `E_REF_MISSING` → 4 — `src/xgen/project/errors.py` line 73
- `E_RENDER_FAILED` / `E_RSS_EXCEEDED` → 6 — `src/xgen/project/errors.py` lines 79–80
- exit_code defaults to 1 when unmapped — `src/xgen/project/errors.py` line 162
- error `to_dict` envelope (`ok`/`code`/`message`/`issues`) — `src/xgen/project/errors.py` lines 164–180
- `status` JSON shape — `src/xgen/project/cli.py` lines 2165–2194
- `plan` summary keys — `src/xgen/project/cli.py` lines 2049–2067
- agentic conventions — `docs/agentic-usage.md`
