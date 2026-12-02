---
name: Project Init
description: >
  Scaffold a new xgen narrative project: create xgen-project.yaml, the
  refs/ directory, and .gitignore. Covers the init → validate → status
  loop that establishes a clean project baseline before any rendering.
---

# Project Init

## When to use

Every multi-shot sequence starts with `project init`. Run this once per
project to create the manifest file and directory structure. Everything
else in the pipeline depends on a valid project being present.

The pipeline requires a project root with `xgen-project.yaml`. Without
it, commands exit with code 2 (E_NO_PROJECT).

## Step 1 — Scaffold the project

```bash
# Create a project directory and scaffold (path is required positional arg)
xgen project init ./my-short-film --name my-short-film

# Or init in the current directory
mkdir my-project && cd my-project
xgen project init . --name my-project

# --dry-run to preview what would be created (no files written)
xgen project init ./my-film --name my-film --dry-run

# JSON output (useful for agents)
xgen project init ./my-film --name my-film --json
```

This creates:
- `./my-short-film/xgen-project.yaml` — starter manifest
- `./my-short-film/refs/` — directory for approved reference images
- `./my-short-film/.gitignore` — excludes `output/`

## Step 2 — Edit the manifest

Open `xgen-project.yaml` and fill in the project metadata block:

```yaml
project:
  name: my-short-film          # slug-safe; used in output paths
  defaults:
    model: dev
    width: 1920
    height: 816               # 2.35:1 anamorphic storyboard
    video:
      backend: mflux
```

Key manifest rules:
- `project.name` (not `title`) — must be slug-safe (no spaces)
- `defaults.model` sets the fallback for all shots (overridable per shot)
- `defaults.width` / `defaults.height` must be even numbers

## Step 3 — Validate

Always validate after editing the manifest. Exit 0 = clean.

```bash
xgen project validate
# Or with JSON output for agent consumption:
xgen project validate --json
```

Exit codes from validate:
- `0` — manifest is valid
- `3` — schema/semantic error (duplicate ids, missing scene reference, etc.)
- `2` — no project found (run `xgen project init` first; E_NO_PROJECT)
- `4` — ref file missing (E_REF_MISSING)

## Step 4 — Check status

After adding characters and shots, `status` shows per-shot render state:

```bash
xgen project status
xgen project status --json   # machine-readable; agents parse this
```

## Init → validate → status loop

```bash
# Full initialisation sequence (agent-safe)
xgen project init ./film --name film --json
xgen project validate --json
xgen project status --json
```

If validate exits non-zero, read the `errors` array in JSON output and fix
the manifest before proceeding to character and shot definition.

## Source-verified commands

- `xgen project init <path> --name <name>` — `src/xgen/project/cli.py` line 162
- `xgen project validate` — `src/xgen/project/cli.py` line 253
- `xgen project status` — `src/xgen/project/cli.py` line 2103
- Exit code 2 (E_NO_PROJECT) — `src/xgen/project/errors.py` (ErrorCode.E_NO_PROJECT)
- Exit code 3 (E_MANIFEST_INVALID) — `src/xgen/project/errors.py` (ErrorCode.E_MANIFEST_INVALID)
- Exit code 4 (E_REF_MISSING) — `src/xgen/project/errors.py` (ErrorCode.E_REF_MISSING)
- `project.name` manifest field — `src/xgen/project/schema.py` (ProjectConfig.name)
