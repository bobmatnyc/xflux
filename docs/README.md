# xgen Documentation

xgen is a fast image and video generation CLI for Apple Silicon Macs.
Image and video generation run locally on Apple Silicon (MLX). Model weights
download from Hugging Face. Four optional providers — OpenRouter, Fireworks,
Together and AtlasCloud — are called only when their API key is set and you use
the feature that needs them. No telemetry.

## Stack

| Layer | Component | Role |
|---|---|---|
| Runtime | Python 3.13 + uv | Fast CPython, dependency management |
| Tensor compute | MLX + Metal | In-process GPU tensors on Apple Silicon |
| Image backend | MFLUX | Flux.1 / ZImage / Qwen / Ideogram on MLX |
| Video backend | MFLUX keyframes + ffmpeg | Frame assembly (built-in, no extra weights) |
| Video backend (alt) | Wan2.1 via mlx-video | High-quality T2V/I2V (separate setup) |
| CLI | Typer + Rich | Beautiful one-liner interface |
| Config | pydantic-settings | Zero-boilerplate XGEN_* env-var overrides |

## Quickstart

```bash
# Install (Python 3.13 + all deps via uv)
git clone https://github.com/bobmatnyc/xflux.git
cd xflux
make install

# Generate an image with the fast zimage-turbo model (pre-cached, ~43s at 512x512)
uv run xgen image "a red fox sitting in fresh snow, cinematic lighting" \
  --model zimage-turbo --width 512 --height 512

# Generate a video (16 keyframes @ 12 fps via zimage-turbo + ffmpeg, ~49s at 512x512)
uv run xgen video "a red fox sitting in snow, subtle camera drift" \
  --model zimage-turbo --width 512 --height 512 --frames 4 --fps 8

# Batch-generate from a file of prompts (one per line)
uv run xgen batch prompts.txt --model zimage-turbo

# Check all help
uv run xgen --help
uv run xgen image --help
uv run xgen video --help
uv run xgen batch --help
```

Outputs go to `~/xflux/output/YYYY-MM-DD/images/` by default.
Override: `XGEN_OUTPUT_DIR=/path/to/dir`.

## Table of Contents

| Document | Contents |
|---|---|
| [llm-reference.md](llm-reference.md) | **LLM reference** — feed to an LLM to generate valid command files and project manifests |
| [deployment.md](deployment.md) | Deployment & local build guide: prereqs, `make install`/`install-cli`/`app`/`build`, install locations, updating, uninstalling, Gatekeeper/codesign |
| [usage.md](usage.md) | Full CLI reference for image, video, batch — every flag, example commands |
| [models.md](models.md) | Model registry reference: CLI names, defaults, measured speed and memory |
| [prompt-formatting.md](prompt-formatting.md) | Per-model prompt formatting (passthrough vs ideogram JSON) |
| [memory.md](memory.md) | Memory management flags and env vars for Apple Silicon |
| [video.md](video.md) | Video generation: mflux keyframes, ffmpeg, Wan2.1 backend setup |
| [develop.md](develop.md) | Photo develop & retouch: RAW decode, crop/white-balance/dehaze/sharpen, generative removal (FLUX Fill/Kontext), `/v1/develop` API |
| [infographic.md](infographic.md) | Infographic generator: prompt → markdown/mermaid/svg/png. Content via OpenRouter (needs `OPENROUTER_API_KEY`); rendering local. CLI, `/v1/infographic`, MCP, web UI |
| [generate.md](generate.md) | Generate page + image-provider adapters: Local MLX (default) and Fireworks.ai cloud (unverified/possibly deprecated). Provider registry, unified `/v1/models`, `/v1/generate` img2img, moderation toggle |
| [vision.md](vision.md) | `xflux tag`: photo tags and captions from a Lemonade vision model; photos go only to the base URL you set (default localhost), originals never modified, JSONL output |
| [configuration.md](configuration.md) | All XGEN_* env vars, output directory, filename scheme |
| [troubleshooting.md](troubleshooting.md) | Common issues and fixes |
| [pipeline.md](pipeline.md) | Narrative pipeline: characters, scenes, shots, plan, status, render, assemble |
| [manifest-reference.md](manifest-reference.md) | Full xgen-project.yaml field reference |
| [agentic-usage.md](agentic-usage.md) | Agent recipes: exit codes, JSON shapes, error recovery |
| [controls.md](controls.md) | Structured visual controls: all CLI flags, Python API `controls=` usage, REST `controls` JSON shape |
| [run.md](run.md) | `xflux run` command file format, flags, JSON output, best practices |
| [themes.md](themes.md) | Themes: reusable style bundles (style_prompt_fragment, LoRAs, Redux refs) |
| [presets.md](presets.md) | Presets: complete generation bundles with model, dimensions, persona tag |
| [personas.md](personas.md) | Personas: `xflux personas list/install`, three bundled agents |
| [anatomy-guard.md](anatomy-guard.md) | Anatomy guard: 2-layer defect detection, Ollama/moondream, XGEN_ANATOMY_* vars |
| [rest-api.md](rest-api.md) | Local REST API: `xgen serve`, endpoints, async job queue, `api` extra |
| [mcp.md](mcp.md) | MCP server: `xflux mcp`, generate_image + list_models tools, client config |
| [desktop.md](desktop.md) | Native macOS desktop app: `xflux app`, `make app` → builds + installs ad-hoc-signed `/Applications/xflux.app` (override with `APP_INSTALL_DIR`), `desktop` extra |
| [lightbox.md](lightbox.md) | Lightbox SPA: `xgen lightbox`, browse + review images from other devices on your network |
| [prompting-with-grok.md](prompting-with-grok.md) | LLM prompt-authoring guide + Grok system prompt for generating xflux command files |

## Performance Reference

Measured on **Apple M4 Max**, **512x512** resolution (approximate; first-run includes model load):

| Model | Kind | Typical time | Peak memory |
|---|---|---|---|
| zimage-turbo | image (4 steps) | ~43 s | ~10.5 GB |
| zimage-turbo | video (4f @ 8fps) | ~49 s | ~10.5 GB |
| dev | image (4 steps) | ~73 s | ~20 GB |
| qwen | image (4 steps) | ~2m 35s (incl. ~143s first load) | ~38 GB |
| ideogram | image (28 steps) | ~3m 37s | ~29 GB |
| qwen-edit | image edit (4 steps) | ~2m 22s | ~39 GB |

All models load once and are cached in-process across a run; subsequent
generations are faster (no reload).
