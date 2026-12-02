# xflux — stable on-PATH launcher

`xflux` is a thin bash wrapper around `uv run xgen` that handles venv
bootstrapping and lives permanently on your `PATH`.  After `make install-cli`
you can run `xflux image "..."` from any directory without typing the full
`uv run --directory /path/to/xflux xgen ...` incantation.

---

## Install

```bash
# From the xgen project root:
make install-cli
```

This creates `~/.local/bin/xflux` as a symlink to `bin/xflux` in the repo.
If `~/.local/bin` is not already on your `PATH`, add it:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

Remove the symlink with:

```bash
make uninstall-cli
```

---

## Subcommands

### `xflux setup`

Run `uv sync` in the project root.  Creates or updates the main Python 3.13
venv.  Run this once after cloning, or whenever `pyproject.toml` changes.

```bash
xflux setup
```

### `xflux doctor [--json]`

Print an environment health report: uv version, whether the main `.venv`
exists, Python version, `HF_HOME` and whether it exists on disk, ffmpeg
availability, Wan venv and model directories, free disk space on the
models volume, and persona agent/skill installation status.

```bash
xflux doctor          # human-readable text
xflux doctor --json   # machine-readable JSON (for agents / scripts)
```

The human-readable output includes a **Personas** section that shows whether each
persona agent and its skill tree are installed in `~/.claude/`:

```
Personas (35 skills bundled):
  xflux-photographer  agent: installed    skills: missing
  xflux-illustrator   agent: installed    skills: missing
  xflux-storyboarder  agent: missing      skills: missing
  Install: xflux personas install --global
```

Example JSON output (includes `personas` key):

```json
{
  "project_root": "/path/to/xflux",
  "uv_version": "0.7.6",
  "main_venv_exists": true,
  "python_version": "3.13.3",
  "hf_home": "/path/to/huggingface",
  "hf_home_exists": true,
  "ffmpeg_available": true,
  "wan_venv_path": "/path/to/xflux/.venv-wan/bin/python",
  "wan_venv_exists": true,
  "wan_model_dir": "/path/to/huggingface/wan-t2v-1.3b",
  "wan_model_exists": true,
  "disk_free": "142.3 GB",
  "personas": {
    "bundled_agents": 3,
    "bundled_skills": 35,
    "agents": [
      {"name": "xflux-photographer", "installed": true},
      {"name": "xflux-illustrator", "installed": true},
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

### `xflux setup-wan`

Bootstrap the Wan backend venv (Python 3.12 + mlx-video).  Safe to re-run —
no-ops if the venv already exists.  Does **not** download model weights (they
are multi-GB; see `docs/video.md` for download steps).

```bash
xflux setup-wan
```

After this completes, follow the model-download instructions printed by the
command (or see `docs/video.md`).

### `xflux personas`

Install and manage xflux Claude persona agents (`xflux-photographer`,
`xflux-illustrator`, `xflux-storyboarder`) into your Claude Code config directory.
Persona content ships inside the `xgen` wheel as package data; this command copies
it to `.claude/` without needing to know the wheel's install path.

```bash
# List available personas (agents and skill trees) from the package
xflux personas list

# Install to .claude/ in the current project (project-local, default)
xflux personas install --local

# Install to ~/.claude/ so agents are available in all projects (global)
xflux personas install --global

# Preview what would be installed without writing files
xflux personas install --dry-run

# Overwrite already-installed files (e.g. after xgen upgrade)
xflux personas install --global --force
```

After installation, persona agents and skill trees appear in Claude Code as selectable
sub-agents and invocable skills.  Files are installed to:
- Agents: `~/.claude/agents/xflux-photographer.md` (and `xflux-illustrator`, `xflux-storyboarder`)
- Skills: `~/.claude/skills/xflux-photographer/` (and `xflux-illustrator/`, `xflux-storyboarder/`)

Photographer ships 11 skills; illustrator ships 12; storyboarder ships 12 (35 total):

| Persona | Skills |
|---|---|
| `xflux-photographer` | `style-ref-transfer`, `controlnet-composition`, `detail-upscale`, `portrait-workflow`, `natural-light`, `studio-lighting`, `dof-and-lens`, `exposure-tones`, `targeted-retouch`, `batch-exploration`, `preset-authoring` |
| `xflux-illustrator` | `long-prompt-architecture`, `text-and-layout`, `kontext-editing`, `fill-inpaint`, `style-library`, `style-transfer-redux`, `img2img-iteration`, `controlnet-sketch`, `commercial-safe`, `color-palette`, `character-consistency`, `preset-authoring` |
| `xflux-storyboarder` | `project-init`, `character-development`, `shot-composition`, `tween-motion-preview`, `camera-language`, `wan-i2v-budgeting`, `build-caching`, `agentic-recipes`, `character-variants`, `assembly-workflow`, `preset-theme-integration`, `reference-management` |

Skills are invoked in Claude Code via `/xflux-<persona>:<skill-name>`.  See
`docs/design/phase-b-personas-and-presets.md` Part A and Part D (P-5/P-6) for the
full skill design specification.

### `xflux help` / `xflux --xflux-help`

Show the launcher's own help (the subcommands above).

```bash
xflux help
```

---

## `xflux serve` — REST API + Lightbox UI

Start the REST API server.  By default the Lightbox image-review SPA is also
served at `/` from the same process (rooted at `XGEN_OUTPUT_DIR`):

```bash
# Start combined REST + Lightbox server (default)
xflux serve

# REST API only (no UI)
xflux serve --no-lightbox

# Browse a different directory in the UI (REST output_dir unchanged)
xflux serve --lightbox-root ~/xflux/renders

# Override bind address / port
xflux serve --host 0.0.0.0 --port 9000
```

With the server running:

| URL | What |
|---|---|
| `http://host:port/` | Lightbox SPA (image browse/review) |
| `http://host:port/settings` | Settings page (warm-up, quality, **Output location**) |
| `http://host:port/v1/` | REST API base |
| `http://host:port/v1/models` | List available models |
| `http://host:port/v1/generate` | Submit a generation job |
| `http://host:port/v1/health` | Liveness probe |

### Settings — Output location

The Settings page (`/settings`, also reachable from the desktop app) has an
**Output location** control that sets a persistent root directory for saved
images and videos. It **creates** the folder if it doesn't exist yet and
verifies it is writable; an un-creatable/unwritable path is rejected and the
current location is kept. In a browser you type a path and click **Set**; in
the desktop app you get a native **Choose folder…** picker. Once set, this
`output_root` overrides `XGEN_OUTPUT_DIR` everywhere (server jobs and the CLI —
see `docs/configuration.md`). Leave it unset to use `XGEN_OUTPUT_DIR`.

### Settings — Private vault (macOS)

Below **Output location** is a discreet **Private vault** control. Enter a
per-session passphrase to unlock an AES-256 encrypted disk image; while it is
open, all output and the gallery are redirected inside it. The passphrase is
never persisted and the vault relocks on restart.

Toggle and root env vars:

| Env var | Default | Effect |
|---|---|---|
| `XGEN_API_SERVE_LIGHTBOX` | `1` | Set to `0` to disable the UI mount |
| `XGEN_API_LIGHTBOX_ROOT` | (uses `XGEN_OUTPUT_DIR`) | Override the browse root |
| `XGEN_VAULT_IMAGE_PATH` | `<support-dir>/vault/xflux-private.sparsebundle` | Private-vault encrypted-image location (macOS only) |

---

## Passthrough to xgen

Any subcommand not listed above is forwarded verbatim to xgen via
`uv run --directory ROOT xgen`:

```bash
# Image generation
xflux image "a dramatic cinematic portrait" --model zimage-turbo --width 512 --height 512

# Video generation (mflux keyframes)
xflux video "a red fox in snow" --model zimage-turbo --frames 4 --fps 8

# Video generation (Wan2.1 backend)
xflux video "a fox running through snow, cinematic" --backend wan --max-rss 70

# Batch generation
xflux batch prompts.txt --model zimage-turbo

# xgen's own help
xflux --help
```

`uv run` syncs the venv automatically on first invocation if it does not exist,
so `xflux setup` is optional (though faster for the first run).

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `XGEN_HOME` | derived from script path | Override the project root directory |
| `HF_HOME` | `~/.cache/huggingface` | HuggingFace model cache; set by xflux if not already in env |

Any `XGEN_*` variable (model defaults, output dir, memory limits, etc.) passes
through to xgen unchanged — see `docs/configuration.md`.

---

## Agent usage

Agents can call xflux exactly like a user would.  The most useful patterns:

```bash
# Check environment before attempting generation
xflux doctor --json | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['main_venv_exists'])"

# Generate without knowing the project root
xflux image "a mountain lake at dusk" --model zimage-turbo --seed 42

# Cap RSS for a memory-sensitive agent session
xflux video "ocean waves" --backend wan --tiling --max-rss 70

# Bootstrap everything on a new machine
xflux setup
xflux setup-wan   # then download model weights per docs/video.md
```

---

## How xflux resolves the project root

1. `XGEN_HOME` environment variable (if set).
2. The script's own real path (follows symlinks), then goes up two directories:
   `~/.local/bin/xflux` → `bin/xflux` (symlink target) → `bin/` → repo root.
3. Otherwise xflux exits with an error asking you to set `XGEN_HOME`.

This means the symlink installed by `make install-cli` resolves correctly
without needing `XGEN_HOME`.
