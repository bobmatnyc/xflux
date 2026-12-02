# Personas

## Overview

Personas are named bundles of Claude Code skills that teach AI agents how to
drive xflux for specific creative workflows. Each persona ships as a set of
`.claude/agents/` skill configuration files. When installed, these files are
copied into your local Claude Code setup, where they act as prompt-engineering
helpers that guide an agent (Claude, Cursor, or any Claude Code compatible tool)
to use xflux in a role-appropriate way.

Instead of teaching an agent from scratch how to pick models, structure prompts,
and chain commands for a given task, you install the matching persona and the
agent inherits that expertise. A photographer persona knows how to reason about
lenses, lighting, and photographic model settings; an illustrator persona knows
about digital-art styles and rendering controls; a storyboarder persona knows
the narrative pipeline. Personas make xflux approachable to agents by giving
them role-appropriate defaults and conventions.

## Available personas

Three personas are bundled with xflux:

| Name | Purpose |
|---|---|
| `xflux-photographer` | Photographic generation specialist. Guides an agent toward realistic photography workflows — camera, lens, lighting, and photographic model selection. |
| `xflux-illustrator` | Illustration and digital-art specialist. Guides an agent through stylized, illustrative, and digital-art generation workflows. |
| `xflux-storyboarder` | Storyboard and narrative-pipeline specialist. Guides an agent through multi-shot, scene-based storyboard and narrative generation. |

## Commands

List available personas and their install status:

```bash
xflux personas list
xflux personas list --json
```

Install all bundled personas (copies every bundled agent to `.claude/agents/` in the
current directory):

```bash
xflux personas install
```

Install globally (to `~/.claude/agents/`, available in every project):

```bash
xflux personas install --global
```

Reinstall (overwrite existing files):

```bash
xflux personas install --force
xflux personas install --global --force
```

Preview what would be installed without writing any files:

```bash
xflux personas install --dry-run
```

Machine-readable output (reports installed paths and skipped paths):

```bash
xflux personas install --json
```

Machine-readable preview — see what would be installed without writing any files:

```bash
xflux personas install --dry-run --json
```

Installation is idempotent. Installing a persona that is already present is a
no-op unless you pass `--force`, which overwrites the existing files.

## JSON output shape

### `personas list --json` — array

`xflux personas list --json` prints an array of persona objects, one per
available persona:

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

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Persona identifier (matches the agent `.md` filename stem). |
| `description` | string | Short summary of the persona's role (from frontmatter). |
| `skill_count` | integer | Number of bundled skill sub-directories for this persona. |
| `installed` | boolean | `true` if the agent file is present in `~/.claude/agents/` or `./.claude/agents/`. |

### `personas install --json` — object

`xflux personas install --json` prints a single JSON object after installation
completes.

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

| Field | Type | Meaning |
|---|---|---|
| `installed` | list of strings | Absolute paths of files written in this run. |
| `skipped` | list of strings | Absolute paths of files that already existed and were left untouched (no `--force` was passed). |
| `location` | string | The `.claude/` root directory targeted (`--global` → `~/.claude`, `--local` → `./.claude/` in cwd). |

### `personas install --dry-run --json` — preview object

`xflux personas install --dry-run --json` prints a preview JSON object and writes
**no files**. The shape extends the install shape with `dry_run: true` and
`would_install`/`would_skip` lists. Both `installed` and `skipped` are always empty
lists (nothing was written).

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

| Field | Type | Meaning |
|---|---|---|
| `dry_run` | boolean | Always `true` in a dry-run response — use to distinguish from a real install. |
| `installed` | list of strings | Always `[]` — no files were written. |
| `skipped` | list of strings | Always `[]` — no files were written. |
| `would_install` | list of strings | Absolute paths of files that **would** be created or overwritten. |
| `would_skip` | list of strings | Absolute paths of files that **would** be skipped because they already exist (and `--force` was not passed). |
| `location` | string | The `.claude/` root directory that would be targeted. |

This shape is machine-parseable by the same code that handles the real install output.
Agents can inspect `would_install` and `would_skip` to decide whether to proceed or
add `--force`.

## What gets installed

Installing a persona copies its skill configuration files into your Claude Code
setup under `.claude/agents/`. These skill files are prompt-engineering helpers:
they do not run generation themselves — they teach Claude Code how to invoke
xflux (which models to use, how to structure prompts, which flags to reach for)
for the persona's creative domain.

Persona content ships inside the xgen wheel — no external filesystem search
occurs. The `install` command copies bundled agents from the package to:

- `.claude/agents/` in the current directory (local install, default — `--local`)
- `~/.claude/agents/` (global install — `--global`)

## Agentic workflow

Personas are designed for agent-driven discovery and installation. A typical
agent flow is:

1. Discover what is available and what is already installed:

   ```bash
   xflux personas list --json
   ```

   The agent parses the JSON array, reads each object's `name` and `installed`
   fields, and decides which persona matches the task at hand.

2. Install all bundled personas if the required one is not already present:

   ```bash
   xflux personas install
   ```

   If `installed` was already `true` for all personas and the agent wants a clean
   copy, it adds `--force` to overwrite.

3. Proceed with the workflow. Once installed, the persona's skill files are
   available to Claude Code, so subsequent xflux calls benefit from the
   role-appropriate guidance the persona provides.

For a broader look at agent recipes — exit codes, JSON shapes, and error
recovery — see `docs/agentic-usage.md`.
