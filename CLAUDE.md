# xgen — Claude Project Instructions

## What this is

`xgen` is a fast, local image and video generation CLI optimised for Apple Silicon
(M-series chips). It uses MFLUX (MLX Flux) for text-to-image and either MFLUX
keyframes + ffmpeg or Wan2.1 1.3B via mlx-video for video. Image and video generation run locally on Apple Silicon (MLX). Model weights
download from Hugging Face. Four optional providers — OpenRouter, Fireworks,
Together and AtlasCloud — are called only when their API key is set and you use
the feature that needs them. No telemetry.

---

## Priority guide

### Must-know before touching any file

1. **Recommended entry point:** `xflux <subcommand>` (after `make install-cli`). Underlying mechanism is `uv run --directory /path/to/xflux xgen` — never `python -m`.  Both `xflux` and `uv run xgen` are valid; prefer `xflux` from an agent or bare shell.
2. **One way to install:** `make install` (wraps `uv sync`). No pip, no conda, no poetry.
3. **One way to check quality:** `make check` (runs ruff → mypy --strict → pytest).
4. **No model downloads in tests:** unit/smoke tests MUST pass without network.
   Integration tests that need models are marked `@pytest.mark.integration`
   and are SKIPPED by default (`addopts = "-m 'not integration'"`).
5. **Stack is fixed:** Python 3.13 + uv + MFLUX + Typer + Rich + pydantic-settings.
   Do NOT add new frameworks or replace stack components without discussion.
6. **src/ layout:** the package lives at `src/xgen/`. Import as `import xgen`.

---

### Key conventions

- **mflux imports are lazy** (inside `generate()`, not at module top-level).
  This keeps `xgen --help` fast and ensures smoke tests pass even without mflux installed.
- **Config via env vars:** all knobs are in `AppConfig` (pydantic-settings, prefix `XGEN_`).
  Override at runtime: `XGEN_DEFAULT_STEPS=20 uv run xgen image "..."`
- **Output organised by date** under `~/xflux/output/YYYY-MM-DD/` by default.
  Override: `XGEN_OUTPUT_DIR=/path/to/dir`
- **Output filenames** follow `{prompt-slug}_{model}_{seed}_{timestamp}.png` (e.g.
  `a-red-fox-in-snow_qwen_42_20260626T142335.png`). Model name and timestamp prevent
  collisions across models and successive runs. JSON sidecar shares the same stem.
- **mypy --strict is enforced.** All functions need return types. No `Any`. No bare `except`.
- **ruff** with `select = ["E","F","W","I","UP"]` — auto-fix with `make format`.
- **Docstrings** follow Why/What/Test format (see existing code for examples).

---

### Key modules

| Module | Role |
|---|---|
| `src/xgen/cli.py` | Typer app: image, video, batch sub-commands. Epilog points to docs/. |
| `src/xgen/config.py` | AppConfig (pydantic-settings, XGEN_* prefix); memory limit enforcement |
| `src/xgen/paths.py` | macOS Application Support base dir (`XGEN_SUPPORT_DIR`) + one-time `~/.xgen` → Application Support migration for presets/themes/style-templates |
| `src/xgen/model_registry.py` | MODEL_REGISTRY dict: ModelSpec per model (class, defaults, kind, prompt_style) |
| `src/xgen/prompt_formatter.py` | Per-model prompt formatting: passthrough vs ideogram JSON |
| `src/xgen/memory_guard.py` | MemoryGuard daemon thread: RSS watchdog, os._exit(137) on exceed |
| `src/xgen/models.py` | Pydantic models: GenerationRequest, ImageResult, VideoResult |
| `src/xgen/generators/base.py` | BaseGenerator[T] — abstract ABC |
| `src/xgen/generators/image.py` | MFluxImageGenerator — lazy mflux import, in-process model cache |
| `src/xgen/generators/video.py` | SimpleFrameVideoGenerator (keyframes+ffmpeg), WanVideoGenerator (subprocess) |
| `src/xgen/_mlx_shim.py` | MLX shim: no-op gracefully when MLX absent (for CI/tests) |
| `src/xgen/project/schema.py` | Pydantic models: ProjectManifest, Character, Scene, Shot, ShotOverrides |
| `src/xgen/project/errors.py` | ErrorCode (StrEnum), ValidationIssue, ProjectError, EXIT_CODES |
| `src/xgen/project/loader.py` | YAML load/save, project root discovery, semantic validation |
| `src/xgen/project/resolve.py` | Inheritance-chain resolver → ResolvedShot flat records |
| `src/xgen/project/hashing.py` | SHA-256 content hash over resolved params + ref file fingerprints |
| `src/xgen/project/lockfile.py` | Lock file read/write; shot status classification |
| `src/xgen/project/cli.py` | `xgen project …` Typer sub-app (no MLX imports; offline-safe) |
| `src/xgen/develop/raw.py` | RAW detection/decode: `is_raw_path`, `decode_raw` (lazy `rawpy` import) |
| `src/xgen/develop/ops.py` | Deterministic photo ops: `crop`, `crop_to_aspect`, `white_balance`, `dehaze`, `unsharp_mask` |
| `src/xgen/develop/removal.py` | `apply_removal` — generative object removal bridge to FLUX Fill/Kontext |
| `src/xgen/develop/pipeline.py` | `DevelopSpec`, `DevelopResult`, `run_develop()` — the RAW-develop pipeline orchestrator |
| `src/xgen/develop/cli.py` | `xgen photo develop` Typer sub-app (no rawpy/MLX imports at `--help` time) |
| `src/xgen/infographic/client.py` | Minimal OpenRouter chat-completions client (httpx); typed errors; never logs the key |
| `src/xgen/infographic/generate.py` | Prompt→content per format: fence-stripping, SVG XML validation + `<script>` strip |
| `src/xgen/infographic/render.py` | Local rendering: `render_markdown` (shared w/ lightbox) + `rasterize_svg` (resvg-py, lazy) |
| `src/xgen/infographic/pipeline.py` | `InfographicSpec`, `InfographicResult`, `run_infographic()` — the orchestrator |
| `src/xgen/infographic/cli.py` | `xgen infographic` Typer sub-app (no httpx/resvg imports at `--help` time) |
| `src/xgen/vision/lemonade.py` | `classify_image()` — tags + caption from a Lemonade vision model at the configured base URL (default localhost; host not checked; OpenAI-compatible `/chat/completions`); in-memory downscale, strict-JSON reply, one retry, typed errors |
| `src/xgen/vision/cli.py` | `xflux tag` — one JSON line per image, sequential, exit 1 on any failure |
| `src/xgen/providers/base.py` | `ImageProvider` ABC — the uniform generate seam (`name`, `supports_img2img`, `generate`) |
| `src/xgen/providers/mlx.py` | `MlxProvider` — forwards into the existing `generate_image()`/`_dispatch_image` chain (default, img2img-capable) |
| `src/xgen/providers/fireworks.py` | `FireworksProvider` — Fireworks.ai cloud t2i (httpx). **Unverified/possibly deprecated** (live test → HTTP 401); fails cleanly. Never logs the key |
| `src/xgen/providers/registry.py` | `PROVIDERS` dict + `resolve_provider()` — add a provider = one class + one entry |
| `src/xgen/lightbox/static/generate.{html,js}` | Generate page: provider toggle, model list from `/v1/models`, local img2img, moderation toggle |
| `src/xgen/desktop/launcher.py` | `xflux app` / `xflux.app` entry point: in-process uvicorn + pywebview native window (`desktop` extra) |

---

### Supported models

| CLI name | Kind | Default steps | Notes |
|---|---|---|---|
| `dev` | t2i | 20 | High-quality Flux.1-dev, ~20 GB peak |
| `schnell` | t2i | 4 | Guidance-free distilled (not in local cache) |
| `zimage-turbo` | t2i | 4 | Fastest, guidance-free, ~10.5 GB peak |
| `qwen` | t2i | 4 | Long-prompt capable, ~38 GB peak, 101 GB weights |
| `ideogram` | t2i | 28 | Text/layout quality, ideogram prompt style, ~29 GB peak |
| `qwen-edit` | edit | 4 | Image editing (requires `--image`), ~39 GB peak |
| `flux2-klein-4b` | t2i | 20 | FLUX.2 Klein 4B (Apache-2.0), ~16 GB peak; no user-side negative prompt |
| `flux2-klein-9b` | t2i | 20 | FLUX.2 Klein 9B (Apache-2.0), ~32 GB peak; no user-side negative prompt |
| `ernie-image` | t2i | 20 | Baidu ERNIE-Image (Apache-2.0), ~32 GB peak; returns PIL directly |
| `ernie-image-turbo` | t2i | 8 | ERNIE-Image-Turbo, ~32 GB peak; ~8-step distilled, guidance=1.0 (no CFG) |
| `dev-controlnet-canny` | t2i | 20 | Flux1Controlnet (Canny edge), dev base; requires `--control-image`; no negative prompt |
| `schnell-controlnet-canny` | t2i | 4 | Flux1Controlnet (Canny edge), schnell distilled base, guidance-free; requires `--control-image`; no negative prompt |
| `dev-controlnet-upscaler` | t2i | 20 | Flux1Controlnet (upscaler), dev base; requires `--control-image`; no negative prompt |
| `dev-fill` | edit | 50 | Flux1Fill inpainting; requires `--image` + `--mask` (white=regenerate, black=preserve); ~34 GB |
| `dev-kontext` | edit | 28 | Flux1Kontext instruction-edit; requires `--image` (no mask needed); ~34 GB |
| `qwen-2512` | t2i | 4 | Qwen-Image-2512, same arch as qwen, ~39 GB peak; downloads mlx-community/Qwen-Image-2512-8bit. **Disabled by default** (`requires_opt_in`): observed to natively crash MLX and take down the whole in-process desktop app; set `XGEN_ENABLE_UNVERIFIED_MODELS=1` to attempt. Refused up front as a clear FAILED job otherwise. |

Adding a new model: one entry in `MODEL_REGISTRY` in `model_registry.py`. Nothing else changes.

---

### Memory flags (all have XGEN_* env var equivalents)

| Flag | Env var | Effect |
|---|---|---|
| `--mlx-cache-limit GB` | `XGEN_MLX_CACHE_LIMIT_GB` | `mlx.core.set_cache_limit(bytes)` |
| `--max-memory GB` | `XGEN_MAX_MEMORY_GB` | `mlx.core.set_memory_limit(bytes)` (soft) |
| `--max-rss GB` | `XGEN_MAX_RSS_GB` | RSS watchdog → `os._exit(137)` if exceeded (hard) |
| `--low-ram` | `XGEN_LOW_RAM` | Evict model + clear cache after each generation |
| `--mem-report` | — | Print MLX active/peak/cache after generation |

---

### Video flags

| Flag | Default | Notes |
|---|---|---|
| `--backend` | `mflux` | `mflux` (keyframes) or `wan` (Wan2.1 via mlx-video subprocess) |
| `--frames` | 16 | Number of keyframes (mflux backend); must be 4n+1 for Wan |
| `--fps` | 12 | Output MP4 frame rate (mflux backend; Wan uses 16fps natively) |
| `--seed` | None | Base seed; per-frame seeds derived as `base + i*11` (mflux) |
| `--width/--height` | 1152/1536 | Rounded down to even; Wan defaults to 480×272 |
| `--tiling/--no-tiling` | off | Wan: VAE spatial tiling (`--tiling spatial`). Recommended for ≥832×480. Confirmed: ~3 min, ~3.3 GB peak at 832×480. |
| `--no-compile/--compile` | compile on | Wan: disable `mx.compile`. WARNING: ~100 GB OOM at 832×480. Avoid at high resolution; `--tiling` (compile ON) is the correct recipe. |
| `--image/-i` | None | Wan only: source image for image-to-video (I2V). Auto-selects I2V model (`XGEN_WAN_I2V_MODEL_DIR`). Pre-flight guard raises a clear error if I2V dir is missing or is a T2V model. |

### Wan model auto-selection

`--backend wan` automatically selects the model directory based on `--image`:

- **No `--image`** → T2V model (`XGEN_WAN_MODEL_DIR`, default `~/.cache/huggingface/wan-t2v-1.3b`)
- **`--image <path>`** → I2V model (`XGEN_WAN_I2V_MODEL_DIR`, default `~/.cache/huggingface/wan-i2v-14b`)

A pre-flight guard runs before the subprocess — clear RuntimeError if the I2V dir is missing
or its `config.json` has `model_type: t2v`. No cryptic GPU crash.

---

### Nice-to-know

- **Two video backends:**
  - `--backend mflux` (default): generates N keyframes via MFLUX image model,
    assembles with ffmpeg. Works right out of the box after `uv sync`.
  - `--backend wan`: calls Wan2.1 T2V-1.3B or I2V-14B via mlx-video in a separate
    Python 3.12 venv. Auto-selects T2V or I2V model based on `--image`. Already
    set up on this machine — see docs/video.md for paths and recipes.
  - **Wan T2V high-res recipe (confirmed):** `--backend wan --width 832 --height 480 --tiling`
    (~3 min, ~3.3 GB peak RSS). `--no-compile` is NOT recommended (caused ~100 GB OOM).
- **Prompt formatting:** passthrough (identity) for all models except `ideogram`,
  which gets wrapped in a structured JSON caption. See docs/prompt-formatting.md.
- **LoRA support:** pass `--lora-paths` / `--lora-scales` (or set in config).
- **Stack rationale:** Python + MLX + mflux is the fastest path to Flux on Apple
  Silicon because MLX stays in-process on the Metal GPU, avoids subprocess overhead,
  and exploits the unified memory architecture of M-series chips.

---

## Single-path commands

```bash
# Install (venv + on-PATH launcher)
make install
make install-cli      # symlinks bin/xflux to ~/.local/bin/xflux

# Check environment (useful for agents on a new machine)
xflux doctor          # human-readable
xflux doctor --json   # machine-readable JSON

# Generate an image (xflux is the recommended entry point)
xflux image "your prompt" --model zimage-turbo

# Generate video (keyframes)
xflux video "your prompt" --model zimage-turbo --frames 4 --fps 8

# Generate video (Wan T2V — safe 480x272 default)
xflux video "your prompt" --backend wan --max-rss 70

# Generate video (Wan I2V — animates a source image; auto-uses I2V model)
xflux video "scene comes to life" --backend wan --image /path/to/photo.jpg

# Generate video (Wan T2V high-res, confirmed ~3 min ~3.3 GB peak)
xflux video "your prompt" --backend wan --width 832 --height 480 --tiling

# Batch from file
xflux batch prompts.txt

# Develop a RAW/standard photo: crop, white balance, dehaze, sharpen, generative removal
xflux photo develop photo.CR2 --wb-auto --dehaze 0.3 --json

# Generate an infographic (markdown/mermaid/svg/png). Uses a network provider:
# content via OpenRouter (set OPENROUTER_API_KEY in .env.local); rendering local.
# See docs/infographic.md.
xflux infographic "history of the internet" --format svg --json

# Web Generate page (xflux serve -> /generate): image-provider adapters —
# Local MLX (default, on-device) + Fireworks.ai cloud t2i. Fireworks is an
# optional network provider (set FIREWORKS_API_KEY in
# .env.local); it is UNVERIFIED/possibly deprecated (live test -> HTTP 401) and
# fails cleanly — Local MLX is the verified path. Adding a provider = one class
# in src/xgen/providers/ + one registry entry. See docs/generate.md.

# Launch the native desktop app (requires: uv sync --extra desktop)
xflux app

# Build and install the double-clickable xflux.app into /Applications, ad-hoc signed (see docs/desktop.md)
# override install dir: make app APP_INSTALL_DIR=~/Applications
make app

# Quality gate (lint + types + tests)
make check

# Format code
make format

# Build wheel
make build

# Underlying mechanism (equivalent to xflux, requires knowing project dir):
uv run xgen image "your prompt" --model zimage-turbo
```

---

## Full documentation

See `docs/` for the full documentation set:
- `docs/README.md` — index and quickstart
- `docs/usage.md` — full CLI reference
- `docs/models.md` — model registry
- `docs/prompt-formatting.md` — prompt formatting
- `docs/memory.md` — memory management
- `docs/video.md` — video backends
- `docs/develop.md` — photo develop & retouch: RAW decode, deterministic ops, generative removal, `/v1/develop` API
- `docs/infographic.md` — infographic generator (`xflux infographic`): prompt → markdown/mermaid/svg/png. Uses a network provider — content via OpenRouter (`OPENROUTER_API_KEY` in `.env.local`), rendering local. CLI, `/v1/infographic`, MCP `render_infographic`, web UI
- `docs/configuration.md` — all XGEN_* env vars
- `docs/vision.md` — `xflux tag`: photo tags and captions from a Lemonade vision model; photos go only to the configured base URL (default localhost)
- `docs/troubleshooting.md` — common issues
- `docs/xflux.md` — xflux launcher (install, subcommands, agent usage); `xflux serve` now co-serves the Lightbox UI at `/` by default (toggle: `--no-lightbox`, override root: `--lightbox-root`)
- `docs/pipeline.md` — narrative pipeline overview and command reference
- `docs/manifest-reference.md` — full xgen-project.yaml field reference
- `docs/agentic-usage.md` — agent recipes: exit codes, JSON shapes, error recovery
- `docs/mcp.md` — MCP server: `xflux mcp`, generate_image + list_models tools, client config
- `docs/desktop.md` — native macOS desktop app: `xflux app`, `make app` → builds + installs ad-hoc-signed `/Applications/xflux.app` (override with `APP_INSTALL_DIR`), `desktop` extra
- `docs/deployment.md` — deployment & local build guide: prereqs, install/build flows, install locations (incl. `~/Library/Application Support/xflux/`), updating, uninstalling, Gatekeeper/codesign

---

## Adding a new generator

See DEVELOPER.md — the short version is: subclass `BaseGenerator[ResultT]`,
implement `generate(req: GenerationRequest) -> ResultT`, register in `cli.py`.
