# Configuration Reference

xgen is configured entirely via `XGEN_*` environment variables or a `.env` file
in the project root. No config files, no JSON, no YAML.

All settings are validated by `AppConfig` in `src/xgen/config.py`
(a `pydantic-settings BaseSettings` class with prefix `XGEN_`).

One exception: `XGEN_SUPPORT_DIR` (below) is read directly via `os.environ`
in `src/xgen/paths.py`, not through `AppConfig` — it governs the macOS
Application Support base directory used by the presets/themes/styles loaders
before any `AppConfig` instance is necessarily constructed.

---

## Complete XGEN_* Environment Variable Reference

### Generation Defaults

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_DEFAULT_MODEL` | str | `dev` | Default model when `--model` is omitted |
| `XGEN_DEFAULT_STEPS` | int | `30` | Default inference steps (overridden by model registry per-model defaults) |
| `XGEN_DEFAULT_GUIDANCE` | float | `3.5` | Default guidance scale (used as fallback for guidance-free model slots) |
| `XGEN_DEFAULT_WIDTH` | int | `1152` | Default output width in pixels |
| `XGEN_DEFAULT_HEIGHT` | int | `1536` | Default output height in pixels |
| `XGEN_DEFAULT_QUANTIZE` | int | `8` | Default quantisation bits (4 or 8; `null` = no quantisation) |

### Output Organisation

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_OUTPUT_DIR` | path | `~/xflux/output` | Root directory for all generated outputs (fallback default; see the persisted `output_root` note below) |
| `XGEN_ORGANIZE_BY_DATE` | bool | `true` | When true, outputs go to `output/YYYY-MM-DD/{sub}/` |

**Persisted output root (Settings page).** The Settings page exposes an
**Output location** control that persists an `output_root` in
`settings.json` (under Application Support — see `XGEN_SETTINGS_PATH`). When
set, `output_root` **takes precedence over `XGEN_OUTPUT_DIR`** as the base
directory for every output (image `/v1/generate`, develop, style, infographic,
cloud providers, and the CLI's `image`/`video`/`batch` defaults — each CLI run
is a fresh process that reads the store on startup). Date-nesting
(`XGEN_ORGANIZE_BY_DATE`) still applies under it. Precedence, highest to
lowest: persisted `output_root` → `XGEN_OUTPUT_DIR` → the built-in default.
The Settings control **creates** the folder if it doesn't exist (an
un-creatable or unwritable path is rejected without changing the current
setting); set it in the browser by typing a path, or in the desktop app via a
native folder chooser. Leave it unset to use `XGEN_OUTPUT_DIR`.

### Private Vault (macOS)

| Variable | Type | Default | Description |
|---|---|---|---|
| `XGEN_VAULT_IMAGE_PATH` | path | `<support-dir>/vault/xflux-private.sparsebundle` | Location of the AES-256 encrypted disk image backing the private vault |

When the private vault is **unlocked** (a per-session passphrase entered on the
Settings page), it **takes precedence over everything above** — `output_root`,
`XGEN_OUTPUT_DIR`, and the built-in default — redirecting all output and the
Lightbox browse root into the encrypted volume. The passphrase is never
persisted, and the unlocked state is process-memory only (a restart returns to
locked). The vault is
configured with `XGEN_VAULT_IMAGE_PATH`.

### Image system prompt (Settings-only — no `XGEN_*` env)

Three fields persisted in `settings.json` (under Application Support — see
`XGEN_SETTINGS_PATH`), edited on the **Settings** page and overridable
per-generation from the **Generate** page's Advanced section. Like `output_root`
above, these have **no `XGEN_*` environment variable** — they live only in the
settings store.

| Field | Type | Default | Description |
|---|---|---|---|
| `image_system_prompt` | str | `anatomically correct, natural hand and finger positioning, correct number of fingers and limbs, proportionally accurate body` | POSITIVE directive appended to every image prompt, for **all** models |
| `image_negative_prompt` | str | the anatomy-guard negative list (`extra limbs, extra fingers, …, anatomically incorrect`) | NEGATIVE list merged into the negative prompt, **only** for models that use classifier-free guidance |
| `image_system_prompt_enabled` | bool | `true` | Master switch that disables both persisted directives at once |

Injected at the single GENERATE choke point (`build_image_request` — see
[docs/prompt-formatting.md](prompt-formatting.md)); **develop's internal
generative stages (removal / AI-enhance) are out of scope** and never receive
these. The negative is **gated**: it is sent only when the model both accepts a
`negative_prompt` and runs guidance (`default_guidance` is not `None`), so it is
skipped for guidance-free models (`schnell`, `zimage-turbo`) and models without
a negative prompt (`ideogram`, Fill/Kontext/ControlNet, Klein) where it would be
a silent no-op. `image_negative_prompt` reuses the same curated list as the
anatomy guard (`xgen.anatomy_guard.ANATOMY_NEGATIVE_PROMPTS`) — one source of
truth. Per-request precedence (highest to lowest): an explicit override (a
non-empty string, or `""` to disable for that run) → the persisted default (when
enabled) → nothing.

### Memory Management

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_MAX_MEMORY_GB` | float | None | Hard cap on total MLX memory usage (GB) |
| `XGEN_MLX_CACHE_LIMIT_GB` | float | None | MLX buffer-cache limit (GB) |
| `XGEN_MAX_RSS_GB` | float | None | Hard cap on process RSS (GB); watchdog kills process with exit 137 |
| `XGEN_LOW_RAM` | bool | `false` | Evict model cache after each generation |

### Video Settings

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_VIDEO_FPS` | int | `12` | Default frames per second for assembled MP4 |
| `XGEN_VIDEO_NUM_FRAMES` | int | `16` | Default number of keyframes for mflux video backend |

### HuggingFace & Model Paths

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_HF_HOME` | path | `~/.cache/huggingface` | HuggingFace cache directory (model weights + auth token) |
| `XGEN_WAN_MODEL_DIR` | path | `~/.cache/huggingface/wan-t2v-1.3b` | Wan2.1 T2V MLX weights directory (wan backend, T2V) |
| `XGEN_WAN_I2V_MODEL_DIR` | path | `~/.cache/huggingface/wan-i2v-14b` | Wan2.1 I2V model directory (wan backend + `--image`) |
| `XGEN_WAN_PYTHON_VENV` | str | `<project>/.venv-wan/bin/python` | Python interpreter path for mlx-video (wan backend) |

### LoRA (Optional)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_DEFAULT_LORA_PATHS` | list[str] | `[]` | Default LoRA weight paths (JSON array in env) |
| `XGEN_DEFAULT_LORA_SCALES` | list[float] | `[]` | Default LoRA scale values (JSON array in env) |

### REST API Server (`xflux serve`)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_API_HOST` | str | `127.0.0.1` | Bind host for `xflux serve` (loopback by default) |
| `XGEN_API_PORT` | int | `8000` | Bind port for `xflux serve` |
| `XGEN_API_JOB_HISTORY` | int | `100` | Max jobs retained in the in-memory job store |
| `XGEN_API_SERVE_LIGHTBOX` | bool | `true` | Also mount Lightbox UI at `/` when serving (toggle: `--no-lightbox`) |
| `XGEN_API_LIGHTBOX_ROOT` | path | None | Browse root for inline Lightbox; defaults to `XGEN_OUTPUT_DIR` when unset |
| `XGEN_API_ALLOW_LOCAL_PATHS` | bool | `false` | Enables server-local-path mode (`spec.source_path`/`spec.remove_mask`) on `POST /v1/develop` |
| `XGEN_API_MAX_UPLOAD_MB` | int | `512` | Maximum accepted request-body size in MiB on every body-accepting `/v1/*` route — multipart (`POST /v1/develop`, `/v1/generate`, `/v1/style/apply`, `/v1/video/extend`) and JSON (`POST /v1/infographic`, `/v1/video/generate`, `/v1/vault/unlock`, `/v1/style/templates`, `PUT /v1/settings`, `/v1/style/templates/{name}`); larger bodies get `413`. Applies to every body shape (JSON as well as multipart), with or without a declared `Content-Length` |

### Lightbox Server (`xflux lightbox` / `xflux serve`)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_LIGHTBOX_ROOT` | path | `~/xflux/output` | Browse root for standalone `xflux lightbox` |
| `XGEN_LIGHTBOX_HOST` | str | `0.0.0.0` | Bind host (all interfaces — reachable from other devices on your network) |
| `XGEN_LIGHTBOX_PORT` | int | `8080` | Bind port for standalone `xflux lightbox` |

### User Content Paths (macOS Application Support)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_SUPPORT_DIR` | path | `~/Library/Application Support/xflux` | Base directory for global-tier presets/themes/style-templates. Read directly by `xgen.paths`, not via `AppConfig`. |

### Render Lock (machine-global single-render guard)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_RENDER_LOCK_PATH` | path | `~/.xgen/render.lock` | Advisory flock file; machine-global across all projects. Deliberately NOT under `XGEN_SUPPORT_DIR` — see note below. |
| `XGEN_RENDER_LOCK_ENABLED` | bool | `true` | Set `false` to bypass the lock (safety valve; use only under a serialising supervisor) |

### Anatomy / Quality Guard

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_ANATOMY_GUARD` | bool | `true` | Enable anatomy guard (Layer 1: negative prompts; Layer 2: VLM detector + auto-retry) |
| `XGEN_ANATOMY_RETRIES` | int | `3` | Max additional generation attempts when a defect is detected |
| `XGEN_ANATOMY_DETECTOR` | str | `ollama` | Detector backend for Layer 2 (only `ollama` supported; any other value disables Layer 2) |
| `XGEN_ANATOMY_DETECTOR_MODEL` | str | `moondream` | Vision-language model for Ollama detector (`ollama pull moondream` before first use) |
| `XGEN_ANATOMY_DETECTOR_TIMEOUT` | float | `5.0` | Connect/probe timeout (seconds) for the Ollama detector backend; if the backend is down or unreachable the probe fast-fails within this window and the guard skips (fail-safe) instead of hanging. Raise it only if a legitimate backend needs longer to cold-start |
| `XGEN_ANATOMY_NEGATIVES_EXTRA` | list[str] | `[]` | Extra negative-prompt tokens appended to built-in anatomy negatives (JSON array in env) |

### Local Vision Model (`xflux tag`)

| Env var | Type | Default | Description |
|---|---|---|---|
| `XGEN_LEMONADE_BASE_URL` | str | `http://localhost:13305/api/v1` | Lemonade OpenAI-compatible API base URL. The host must be loopback, private, link-local, `localhost`/`*.localhost` or `*.local` unless `XGEN_LEMONADE_ALLOW_REMOTE` is set; DNS is not resolved for this check. A malformed URL is always refused |
| `XGEN_LEMONADE_ALLOW_REMOTE` | bool | `false` | Allow any other base URL host (public IP or other hostname); photos are sent there. Same as `xflux tag --allow-remote` |
| `XGEN_LEMONADE_MODEL` | str | `Qwen3-VL-4B-Instruct-GGUF` | Vision model name |
| `XGEN_LEMONADE_TIMEOUT_S` | float | `180` | Per-request timeout in seconds (> 0) |
| `XGEN_LEMONADE_MAX_EDGE` | int | `1024` | Long edge (px) of the in-memory copy sent |
| `XGEN_LEMONADE_MAX_TAGS` | int | `12` | Maximum tags kept per image |

See `docs/vision.md`.

### Cloud Image Providers (Generate page)

Optional cloud text-to-image backends for the Generate page (`provider=`
selector). Each is off unless its API key is set. Keys are read from the process
environment **or** from a git-ignored project-root `.env.local`, are never
logged, and are never written to any tracked file. See `docs/generate.md` for the
full provider guide, retention disclosures, and status notes.

| Env var | Type | Default | Description |
|---|---|---|---|
| `ATLASCLOUD_API_KEY` / `XGEN_ATLASCLOUD_API_KEY` | str | None | AtlasCloud cloud API key (`apikey-…`, raw Bearer). Unset = AtlasCloud provider off. **Retention: up to 7 days on non-enterprise plans (not ZDR).** |
| `XGEN_ATLASCLOUD_MODEL` | str | `black-forest-labs/flux-schnell` | Default AtlasCloud model surfaced to the UI (also `black-forest-labs/flux-dev`). |
| `TOGETHER_API_KEY` / `XGEN_TOGETHER_API_KEY` | str | None | Together.ai cloud API key. Unset = Together provider off. |
| `XGEN_TOGETHER_MODEL` | str | `black-forest-labs/FLUX.1-schnell` | Default Together model surfaced to the UI (also `.../FLUX.1-dev`). |
| `FIREWORKS_API_KEY` / `XGEN_FIREWORKS_API_KEY` | str | None | Fireworks.ai cloud API key. Unset = Fireworks provider off. **Status: unverified / possibly deprecated — see `docs/generate.md`.** |
| `XGEN_FIREWORKS_MODEL` | str | `flux-1-schnell-fp8` | Default Fireworks model surfaced to the UI (also `flux-1-dev`). |
| `XGEN_DISABLE_MODERATION` | bool | `true` | Provider-side safety-filter toggle for ALL cloud providers (off by default). Controls the provider filter only — never exempts you from the provider's Terms of Service. |

---

## Application Support Directory (presets, themes, style templates)

Global-tier user content — presets, themes, and style templates (the search
tier between project-local and package built-ins) — lives under the
macOS-standard Application Support directory:

```
~/Library/Application Support/xflux/
├── presets/
├── themes/
└── style-templates/
```

Override the base directory:

```bash
export XGEN_SUPPORT_DIR=/path/to/custom/support/dir
```

Style-template CRUD (`xgen style template` create/edit/delete, and the
`POST`/`PUT`/`DELETE /v1/style/templates` API routes) always write to this
location — never to a project-local or package builtin template.

**Migration from `~/.xgen`:** earlier versions stored this content under
`~/.xgen/{presets,themes,style-templates}`. The first time any command
resolves the global tier, each of those three sub-directories is
auto-migrated into the new location if the new location is absent and the
legacy one exists (`shutil.move`, one-time, idempotent). If the new location
already has content, the legacy directory is left untouched — nothing is ever
clobbered or merged. `~/.xgen/render.lock` is untouched by this migration; see
the Render Lock section above and `docs/deployment.md` for the full rationale.

---

## HuggingFace Cache

xgen sets `HF_HOME` automatically from `XGEN_HF_HOME`:

```
XGEN_HF_HOME=~/.cache/huggingface
```

This path is exported as `HF_HOME` at startup via `apply_model_env()`. Both
the model weights cache (`HF_HOME/hub/`) and the auth token
(`HF_HOME/token`) are covered by this single path — the same cache used by
`mgen` and other HuggingFace-based tools on the same machine.

**No re-downloads**: if a model is already in the shared cache (e.g. downloaded
by another tool), xgen uses it directly.

---

## Output Directory Structure

```
output/                          ← XGEN_OUTPUT_DIR
└── YYYY-MM-DD/                  ← date nesting (when XGEN_ORGANIZE_BY_DATE=true)
    ├── images/                  ← xgen image output
    ├── videos/                  ← xgen video output
    │   └── frames/              ← per-keyframe images + frames.txt
    └── batch/                   ← xgen batch output
```

Override the root:
```bash
export XGEN_OUTPUT_DIR=/Volumes/External/my-outputs
```

Disable date nesting (flat structure):
```bash
export XGEN_ORGANIZE_BY_DATE=false
```

---

## Output Filename Scheme

### Images

```
{prompt_slug}_{model_slug}_{seed}_{timestamp}.png
```

Example: `a-red-fox-in-snow_qwen_42_20260626T142335.png`

- `prompt_slug`: `slugify(prompt)[:48]` (URL-safe, max 48 chars; "img" if empty)
- `model_slug`: `slugify(model)` (e.g. `qwen`, `zimage-turbo`)
- `seed`: the RNG seed used (random if not specified)
- `timestamp`: `YYYYmmddTHHMMSS` (local time, 15 chars)

A `.json` sidecar with the same stem is written alongside each image:
```json
{
  "prompt": "a red fox in snow",
  "seed": 42,
  "model": "qwen",
  "steps": 4,
  "guidance": 4.0,
  "width": 512,
  "height": 512,
  "quantize": 8,
  "loras": []
}
```

### Videos (mflux keyframe backend)

```
video_{model_slug}_{base_seed}_{timestamp}.mp4
```

Example: `video_zimage-turbo_12345_20260626T142400.mp4`

### Videos (Wan backend)

```
wan_{prompt_hash}_{timestamp}.mp4
```

Where `prompt_hash` = first 12 hex chars of `sha256(prompt)`.

---

## .env File

Place a `.env` in the project root to set persistent defaults:

```dotenv
# .env — project root
XGEN_DEFAULT_MODEL=zimage-turbo
XGEN_DEFAULT_WIDTH=512
XGEN_DEFAULT_HEIGHT=512
XGEN_OUTPUT_DIR=/Volumes/External/outputs
XGEN_MAX_MEMORY_GB=20
XGEN_MLX_CACHE_LIMIT_GB=4
```

The `.env` file is loaded automatically by `pydantic-settings` at import time.
CLI flags and shell env vars always take precedence over `.env`.

---

## Priority Order

1. **CLI flag** (highest): `--max-memory 12`
2. **Shell env var**: `XGEN_MAX_MEMORY_GB=12`
3. **`.env` file**: `XGEN_MAX_MEMORY_GB=12`
4. **Field default** (lowest): `None`
