# xgen

Fast, efficient local image & video generation on Apple Silicon via MFLUX / MLX.

Image and video generation run locally on Apple Silicon (MLX). Model weights
download from Hugging Face. Four optional providers — OpenRouter, Fireworks,
Together and AtlasCloud — are called only when their API key is set and you use
the feature that needs them. No telemetry.

Model weights are not bundled with this repository; each model carries its
upstream license. Bundled third-party libraries are credited in [NOTICE](NOTICE).

## Requirements

- Apple Silicon Mac (M1 or later)
- [uv](https://docs.astral.sh/uv/) — `brew install uv`
- Python 3.13 (uv installs it automatically)
- ffmpeg (for video assembly) — `brew install ffmpeg`

## Install

```bash
git clone https://github.com/bobmatnyc/xflux.git
cd xflux
make install          # uv sync — installs all deps into .venv
make install-cli      # symlink bin/xflux into ~/.local/bin (recommended)
```

After `make install-cli`, `xflux` is on your PATH from any directory.
See `docs/xflux.md` for full launcher documentation.

## Quickstart

```bash
# Recommended: use xflux (handles venv automatically, works from any directory)
xflux image "a dramatic cinematic portrait, golden hour lighting" \
  --model zimage-turbo --width 512 --height 512

xflux image "a dramatic cinematic portrait, golden hour" \
  --model dev --steps 20 --guidance 3.5

xflux video "the same scene, subtle camera drift" \
  --model zimage-turbo --width 512 --height 512 --frames 4 --fps 8

xflux video "a fox running through snow, cinematic" --backend wan --max-rss 70

xflux batch prompts.txt --model zimage-turbo

# Underlying mechanism (equivalent, requires knowing the project dir):
uv run xgen image "a dramatic cinematic portrait" --model zimage-turbo
```

Outputs are saved to `~/xflux/output/YYYY-MM-DD/images/` by default.

Each image is named `{prompt-slug}_{model}_{seed}_{timestamp}.png` — for example,
`a-red-fox-in-snow_qwen_42_20260626T142335.png`. The model name and timestamp
ensure outputs from different models or successive runs never silently overwrite
each other. A JSON sidecar with the same stem (`.json`) is written alongside
each image by default.

## Supported Models

| CLI name | Kind | Default steps | Notes |
|---|---|---|---|
| `zimage-turbo` | t2i | 4 | Fastest, guidance-free, ~10.5 GB peak |
| `dev` | t2i | 20 | High-quality Flux.1-dev, ~20 GB peak |
| `schnell` | t2i | 4 | Fast guidance-free (not in local cache) |
| `qwen` | t2i | 4 | Long-prompt capable, ~38 GB peak, 101 GB weights |
| `ideogram` | t2i | 28 | Best for text/layout, ideogram prompt style, ~29 GB peak |
| `qwen-edit` | edit | 4 | Image editing (requires `--image`), ~39 GB peak |

All measured on Apple M4 Max, 512x512 resolution.

## Key Options

### Image

```
uv run xgen image [OPTIONS] PROMPT

  --model / -m     Model name (default: dev)
  --steps / -s     Inference steps (default: model-specific)
  --guidance / -g  Guidance scale (default: model-specific)
  --width          Output width in pixels (default: 1152)
  --height         Output height in pixels (default: 1536)
  --quantize / -q  Quantisation bits: 4 or 8 (default: model-specific)
  --seed           RNG seed (omit for random)
  --image / -i     Input image path (required for qwen-edit)
  --output / -o    Output directory
  --max-memory     Hard cap on MLX memory (GB)
  --max-rss        Hard RSS cap (GB); aborts with exit 137 if exceeded
  --mlx-cache-limit MLX buffer-cache limit (GB)
  --low-ram        Evict model after each generation
  --mem-report     Print MLX peak/active/cache memory after generation
  --raw-prompt     Bypass per-model prompt formatting (send verbatim)
```

### Video

```
uv run xgen video [OPTIONS] PROMPT

  --backend / -b   mflux (keyframes) or wan (Wan2.1) (default: mflux)
  --model / -m     Image model for keyframes (default: zimage-turbo)
  --frames         Number of keyframes (default: 16)
  --fps            Frames per second for output MP4 (default: 12)
  --width          Keyframe width in pixels (default: 1152)
  --height         Keyframe height in pixels (default: 1536)
  --seed           Base seed for keyframe sequence (omit for random)
  --steps / -s     Inference steps per keyframe (default: model-specific)
  --image          Source image for I2V (wan backend)
  --output / -o    Output directory
  --max-memory     Hard cap on MLX memory (GB)
  --max-rss        Hard RSS cap (GB)
  --mlx-cache-limit MLX buffer-cache limit (GB)
  --low-ram        Evict model after video is assembled
  --mem-report     Print MLX memory after generation
  --raw-prompt     Bypass per-model prompt formatting for keyframes
```

### Batch

```
uv run xgen batch [OPTIONS] PROMPTS_FILE

  --model / -m       Model for all prompts (default: dev)
  --output / -o      Output directory
  --max-memory       Hard cap on MLX memory (GB)
  --max-rss          Hard RSS cap (GB)
  --mlx-cache-limit  MLX buffer-cache limit (GB)
  --low-ram          Evict model after each generation
  --mem-report       Print MLX memory after batch
```

## Memory Management

xgen provides layered memory controls for Apple Silicon's unified memory:

| Flag | Description |
|---|---|
| `--mlx-cache-limit GB` | MLX buffer-cache limit (freed tensors retained for reuse) |
| `--max-memory GB` | MLX soft cap: raises before any allocation that would exceed this |
| `--max-rss GB` | Hard RSS watchdog: polls real RSS and kills process (exit 137) if exceeded |
| `--low-ram` | Evict model cache + clear MLX cache after each generation |
| `--mem-report` | Print MLX active/peak/cache memory after generation |

All flags have `XGEN_*` env var equivalents: see `docs/memory.md`.

## Prompt Formatting

Ideogram 4 was trained on structured JSON captions. xgen wraps plain prompts
automatically for the `ideogram` model. All other models receive prompts verbatim
("passthrough"). Use `--raw-prompt` to bypass the transformation. See `docs/prompt-formatting.md`.

## Configuration

Override any default via `XGEN_*` environment variables or a `.env` file:

```dotenv
XGEN_DEFAULT_MODEL=zimage-turbo
XGEN_DEFAULT_WIDTH=512
XGEN_DEFAULT_HEIGHT=512
XGEN_OUTPUT_DIR=/Volumes/External/outputs
XGEN_MAX_MEMORY_GB=20
XGEN_MLX_CACHE_LIMIT_GB=4
```

Full reference: see `docs/configuration.md`.

## Photo Tagging (Lemonade vision model)

`xflux tag <photos...>` tags and captions photos with a vision model served by a
Lemonade server you run yourself (default `http://localhost:13305/api/v1`). It sends
a downscaled in-memory copy of each photo to the base URL you set, and to no other
host; xgen does not check that this host is local. It never modifies the original,
uses no API key, and prints one JSON line per image. See `docs/vision.md`.

## Documentation

Detailed documentation lives in `docs/`:

| File | Contents |
|---|---|
| `docs/README.md` | Documentation index and quickstart |
| `docs/usage.md` | Full CLI reference with examples |
| `docs/models.md` | Model registry: defaults, performance, memory |
| `docs/prompt-formatting.md` | Per-model prompt formatting |
| `docs/memory.md` | Memory management guide |
| `docs/video.md` | Video generation and Wan2.1 setup |
| `docs/configuration.md` | All XGEN_* env vars and output layout |
| `docs/vision.md` | `xflux tag`: photo tags and captions from a Lemonade vision model (default localhost) |
| `docs/troubleshooting.md` | Common issues and fixes |

## Why this stack?

- **MLX** keeps tensors on the Apple Silicon GPU (Metal) without data copies.
- **mflux** provides production-ready Flux.1 / ZImage / Qwen / Ideogram on MLX.
- **Python 3.13** offers the fastest CPython to date (+42% over 3.10).
- **pydantic-settings** gives zero-boilerplate env-var configuration with full type safety.
- **Typer + Rich** deliver a clean, beautiful CLI with minimal code.

There is no comparable CUDA-based alternative on macOS — this is the fastest path to
local Flux generation on Apple Silicon.

## Development

See `DEVELOPER.md` for setup, the dev workflow, and how to add a new generator backend.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for a full history of changes per release.
