# CLI Usage Reference

Full reference for all xgen sub-commands. Run any command with `--help` for
the same information inline.

All commands are invoked via `uv run xgen <subcommand>` from the project root.
`uv run xgen --version` prints the installed version and exits.

---

## xgen image

Generate a single image from a text prompt.

```
uv run xgen image [OPTIONS] PROMPT
```

### Arguments

| Argument | Description |
|---|---|
| `PROMPT` | Text prompt (required, min 3 characters) |

### Options

| Option | Short | Type | Default | Description |
|---|---|---|---|---|
| `--model` | `-m` | TEXT | `dev` | Model name. Supported: `dev`, `ideogram`, `qwen`, `qwen-edit`, `schnell`, `zimage-turbo` |
| `--image` | `-i` | TEXT | — | Input image path. Required for `qwen-edit`; rejected for text-to-image models |
| `--steps` | `-s` | INT | model-specific | Diffusion inference steps. More = higher quality but slower |
| `--guidance` | `-g` | FLOAT | model-specific | Guidance scale. Higher = more prompt-faithful but less creative |
| `--width` | | INT | 1152 px | Output width in pixels |
| `--height` | | INT | 1536 px | Output height in pixels |
| `--quantize` | `-q` | INT | model-specific | Quantisation bits (4 or 8) |
| `--seed` | | INT | random | RNG seed for reproducibility |
| `--output` | `-o` | PATH | `output/YYYY-MM-DD/images/` | Output directory |
| `--max-memory` | | FLOAT | — | Hard cap on total MLX memory (GB) |
| `--mlx-cache-limit` | | FLOAT | — | MLX buffer-cache limit (GB) |
| `--low-ram` / `--no-low-ram` | | FLAG | off | Evict model after each generation |
| `--max-rss` | | FLOAT | — | Hard RSS cap (GB); aborts with exit 137 if exceeded |
| `--mem-report` | | FLAG | off | Print MLX peak/active/cache memory after generation |
| `--raw-prompt` / `--no-raw-prompt` | | FLAG | off | Bypass per-model prompt formatting (send verbatim) |
| `--style-ref` | | TEXT | — | Style-reference image path for FLUX Redux conditioning (repeat for multiple). Requires `--model dev`. |
| `--redux-strength` | | FLOAT | — | Redux embedding strength (0.0–1.0). Only valid with `--style-ref`. |
| `--control-image` | | TEXT | — | Control image for ControlNet edge / upscaler conditioning. Requires a ControlNet model. |
| `--controlnet-strength` | | FLOAT | — | ControlNet conditioning strength (0.0–1.0; default 1.0). Only valid with `--control-image`. |
| `--mask` | | PATH | — | Mask image for Fill inpainting. White=regenerate, black=preserve. Requires `--model dev-fill` and `--image`. |
| `--theme` | | TEXT | — | Apply a named style theme (prompt fragment, LoRAs, Redux refs, model override). See `xgen theme list`. |
| `--preset` | | TEXT | — | Apply a named generation preset (model, steps, dims, style, optional embedded theme). Beats `--theme` for numeric params. See `xgen preset list`. |
| `--system-prompt` | | TEXT | persisted | Per-request POSITIVE system-prompt override, appended to the prompt for any model. Omit to use the persisted Settings default (when enabled); pass `""` to disable for this run. |
| `--system-negative-prompt` | | TEXT | persisted | Per-request NEGATIVE system-prompt override, merged into the negative prompt for guidance models only. Omit to use the persisted default; pass `""` to disable for this run. |
| `--help` | | | | Show help and exit |

#### Image system prompt

A persisted, editable **positive directive** (appended to every prompt, all
models) plus a **negative list** (merged into the negative prompt for guidance
models only) is injected at generation time. Defaults nudge every render toward
correct anatomy/proportions; edit them on the **Settings** page, or override
per-run with the two flags above. See
[docs/prompt-formatting.md](prompt-formatting.md#image-system-prompt-positive-append--gated-negative)
for the injection point and the ideogram duplication caveat.

**Precedence (per field, highest to lowest):**

| Precedence | Positive (`--system-prompt`) | Negative (`--system-negative-prompt`) |
|---|---|---|
| 1. Per-request override (non-empty) | appended verbatim | merged (guidance models only) |
| 2. Per-request disable (`""`) | nothing appended | nothing merged |
| 3. Persisted default (when `image_system_prompt_enabled`) | `Settings.image_system_prompt` appended | `Settings.image_negative_prompt` merged (guidance models only) |
| 4. Master switch off / persisted empty | nothing | nothing |

The negative is additionally **gated** on the model: it is sent only when the
model accepts a negative prompt *and* runs guidance (`default_guidance` is not
`None`). It is therefore skipped for guidance-free models (`schnell`,
`zimage-turbo`) and for models without a negative prompt (`ideogram`,
Fill/Kontext/ControlNet, Klein). The positive append also applies under
`--raw-prompt`; pass `--system-prompt ""` for a truly verbatim prompt. Develop's
internal generative stages (removal, AI-enhance) are out of scope.

### Generation modes

The `image` command supports six mutually exclusive generation modes:

| Mode | Flags required | Model constraint | Notes |
|---|---|---|---|
| **Text-to-image** | (none) | Any t2i model | Default mode |
| **Img2img** | `--image` + `--strength` | t2i models only | Partial denoising |
| **Redux** | `--style-ref` | `dev` only | SigLIP style conditioning |
| **ControlNet** | `--control-image` | `dev-controlnet-canny`, `schnell-controlnet-canny`, `dev-controlnet-upscaler` | Canny edge / upscaler |
| **Fill** | `--image` + `--mask` | `dev-fill` only | Inpainting (white mask = regenerate) |
| **Kontext** | `--image` | `dev-kontext` only | Instruction-edit (no mask needed) |

`--style-ref`, `--control-image`, and `--mask` are mutually exclusive with each other.

### Fill (Inpainting)

Fill mode uses `dev-fill` (FLUX.1-Fill-dev) to regenerate masked regions of an image while
preserving the unmasked areas.  Both `--image` (source) and `--mask` (mask) are required.

**Mask convention:** white pixels (1.0) are regenerated by the model; black pixels (0.0)
are preserved exactly.

```bash
# Inpaint a region: replace the carpet with hardwood floor
xflux image "polished hardwood floor, natural wood grain" \
  --model dev-fill \
  --image room.png \
  --mask carpet_mask.png

# Tune how strongly unmasked regions are preserved
xflux image "polished hardwood floor" \
  --model dev-fill \
  --image room.png \
  --mask carpet_mask.png \
  --strength 0.85
```

**Notes:**
- Both `--image` and `--mask` are required; omitting either exits 1.
- Does **not** accept `--negative-prompt` (not in the Flux1Fill API).
- Mutually exclusive with `--style-ref`, `--control-image`.
- Default guidance=30.0 and steps=50 give the best boundary blending.

### Kontext (Instruction Edit)

Kontext mode uses `dev-kontext` (FLUX.1-Kontext-dev) for instruction-based image editing.
Unlike `qwen-edit`, Kontext requires no mask — the model identifies what to edit from the
instruction prompt alone.

```bash
# Change the sky colour
xflux image "make the sky purple and stormy" \
  --model dev-kontext \
  --image landscape.png

# Add an element without specifying where
xflux image "add a full moon to the sky" \
  --model dev-kontext \
  --image night_scene.png

# Control how closely the edit follows the source
xflux image "turn winter to summer" \
  --model dev-kontext \
  --image winter.png \
  --guidance 3.5
```

**Notes:**
- `--image` is required; omitting it exits 1.
- No mask required (contrast with `dev-fill`).
- Does **not** accept `--negative-prompt`.
- Default guidance=2.5; increase for stronger prompt adherence at the cost of
  more deviation from the source image.
- Mutually exclusive with `--style-ref`, `--control-image`, and `--mask`.
- Compare to `qwen-edit`: Kontext is trained for localised instruction-following;
  `qwen-edit` is a general image editing model that accepts a mask and negative prompt.

### ControlNet (Canny edge / upscaler)

ControlNet conditioning guides the diffusion process using the edge structure or detail of
a control image. Canny edge preprocessing is internal to mflux — no extra dependencies needed.

```bash
# Edge-structure conditioning with Canny (dev base, 20 steps)
uv run xgen image "a futuristic skyscraper" \
  --model dev-controlnet-canny \
  --control-image /path/to/edge_source.jpg

# Fast Canny conditioning (schnell base, 4 steps)
uv run xgen image "a futuristic skyscraper" \
  --model schnell-controlnet-canny \
  --control-image /path/to/edge_source.jpg

# Upscaler ControlNet (adds fine detail guided by the control image)
uv run xgen image "ultra-detailed architectural rendering" \
  --model dev-controlnet-upscaler \
  --control-image /path/to/low_res.jpg

# Adjust conditioning strength (0.0 = ignore edges, 1.0 = follow strictly)
uv run xgen image "a neon city" \
  --model dev-controlnet-canny \
  --control-image /path/to/photo.jpg \
  --controlnet-strength 0.7
```

**Notes:**
- Models download ~3.6 GB adapter weights on first use (cached in `XGEN_HF_HOME`).
- ControlNet models do **not** support `--style-ref` (mutually exclusive).
- ControlNet models do **not** accept `--negative-prompt` (not in the mflux API).
- `schnell-controlnet-canny` is guidance-free: `--guidance` is silently ignored.

### Examples

```bash
# Fast image with zimage-turbo (4 steps, ~43s at 512x512)
uv run xgen image "a red fox in fresh snow, cinematic" \
  --model zimage-turbo --width 512 --height 512

# High-quality image with dev model at full resolution
uv run xgen image "a dramatic mountain landscape, golden hour" \
  --model dev --steps 20 --guidance 3.5 --seed 42

# Ideogram (structured prompt style, 28 steps by default)
uv run xgen image "a minimalist logo of a mountain with the text XGEN" \
  --model ideogram

# Image editing with qwen-edit (requires --image)
uv run xgen image "change the sky to a dramatic sunset" \
  --model qwen-edit --image /path/to/photo.jpg

# Fill / inpainting with dev-fill (requires --image AND --mask)
xflux image "replace with polished hardwood floor" \
  --model dev-fill --image room.png --mask carpet_mask.png

# Instruction edit with dev-kontext (requires --image, no mask)
xflux image "make the sky purple and stormy" \
  --model dev-kontext --image landscape.png

# Low-memory run with hard RSS backstop
uv run xgen image "a forest at twilight" \
  --model zimage-turbo --max-memory 8 --max-rss 10

# Print memory usage after generation
uv run xgen image "a cyberpunk city" --model dev --mem-report

# Bypass ideogram JSON formatting (send plain text)
uv run xgen image "a cat on a roof" --model ideogram --raw-prompt

# Apply a named style theme (film noir aesthetic from themes/example-noir/)
xflux image "a detective at a rain-soaked window" --theme example-noir

# Apply a built-in preset (sets model, steps, dims, and style fragment in one flag)
xflux image "a woman in morning light" --preset photographer-golden-hour

# Combine preset with explicit --model override (explicit always wins)
xflux image "editorial portrait" --preset photographer-golden-hour --model zimage-turbo

# Preset with embedded theme (storyboard-noir auto-applies example-noir theme)
xflux image "a detective walking into a foggy alley" --preset storyboard-noir
```

Pass `--json` for machine-readable output — see [docs/agentic-usage.md](agentic-usage.md).

---

## xgen theme

Manage named style themes — reusable bundles of prompt fragments, LoRA paths, Redux
references, and model overrides. Themes live in `./themes/<name>/theme.yaml`
(project-local) or `~/.xgen/themes/<name>/theme.yaml` (global).

```
xgen theme <subcommand>
```

### xgen theme list

List all discovered themes across project-local and global search roots.

```bash
xgen theme list          # Rich table
xgen theme list --json   # JSON array
```

### xgen theme show

Show the resolved spec of a named theme (including absolute asset paths).

```bash
xgen theme show example-noir
xgen theme show example-noir --json
```

### xgen theme validate

Validate a theme — schema checks, asset file existence.

```bash
xgen theme validate example-noir   # exits 0 if valid
xgen theme validate mylorastyle    # exits 1 with errors if LoRA files missing
```

### Theme precedence

When `--theme <name>` is passed to `xgen image`:
- Numeric overrides (`model`, `steps`, `guidance`) from the theme apply **only** when the
  user did **not** explicitly pass that flag on the command line.
- `style_prompt_fragment` is **appended** to the user prompt.
- LoRA paths from the theme are added to the generation.
- Redux references: theme's `redux_reference_images` apply only when `--style-ref` is absent.

For presets (which supersede theme for numeric params), see `xgen preset` below.

---

## xgen preset

Manage named generation presets — persona-aware bundles that set model, sampling
parameters, output dimensions, style fragments, and an optional embedded theme reference.

**Search path (first match wins):**
1. `./presets/<name>/preset.yaml` — project-local
2. `~/.xgen/presets/<name>/preset.yaml` — global user
3. Package built-in presets (shipped with xgen wheel)

```
xgen preset <subcommand>
```

### xgen preset list

List all available presets across all three search roots.

```bash
xgen preset list          # Rich table
xgen preset list --json   # JSON array
```

### xgen preset show

Show full resolved spec of a named preset.

```bash
xgen preset show photographer-golden-hour
xgen preset show storyboard-noir --json
```

### xgen preset validate

Validate a preset — schema checks, asset file existence.

```bash
xgen preset validate photographer-golden-hour   # exits 0
```

### Preset precedence

When `--preset <name>` is passed to `xgen image`:
- Numeric overrides (`model`, `steps`, `guidance`, `width`, `height`) apply only when the
  user did **not** explicitly pass that flag.
- Preset beats `--theme` for numeric overrides (preset runs after theme in the resolution
  chain, so it naturally overwrites theme's numeric values).
- `style_prompt_fragment` from both theme and preset are **accumulated** (not replaced).
- LoRAs from theme and preset are **merged** (both applied).
- Embedded `theme:` field: when a preset declares `theme: example-noir`, that theme is
  auto-applied unless the user explicitly passes `--theme`.

| Parameter | Explicit flag | Preset | Theme | Winner |
|---|---|---|---|---|
| `--model` | `dev` | `qwen` | `schnell` | `dev` (explicit) |
| (no `--model`) | — | `qwen` | `schnell` | `qwen` (preset > theme) |
| `style_prompt_fragment` | — | `"anime style"` | `"noir"` | both appended |

### Built-in preset catalog

| Preset name | Persona | Model | Steps | Dims |
|---|---|---|---|---|
| `photographer-golden-hour` | photographer | `dev` | 25 | 1152×1536 |
| `photographer-studio-portrait` | photographer | `dev` | 20 | 1152×1536 |
| `photographer-street` | photographer | `zimage-turbo` | 4 | 1024×1024 |
| `photographer-product` | photographer | `dev` | 20 | 1536×1536 |
| `illustrator-anime` | illustrator | `qwen` | 4 | 1024×1024 |
| `illustrator-editorial` | illustrator | `ideogram` | 28 | 1152×1536 |
| `illustrator-watercolor` | illustrator | `dev` | 20 | 1152×1536 |
| `illustrator-concept-dark` | illustrator | `flux2-klein-9b` | 20 | 1152×1536 |
| `storyboard-rough` | storyboarder | `zimage-turbo` | 4 | 1280×720 |
| `storyboard-cinematic` | storyboarder | `dev` | 20 | 1920×816 |
| `storyboard-noir` | storyboarder | (none — uses embedded `theme: example-noir`) | — | 1920×816 |
| `storyboard-animation` | storyboarder | `qwen` | 4 | 1280×720 |

### Authoring a custom preset

Create `./presets/my-look/preset.yaml` in the project root:

```yaml
name: my-look
description: Warm editorial portrait with vintage film grain.
persona: photographer
model: dev
steps: 22
guidance: 3.5
width: 1152
height: 1536
style_prompt_fragment: >-
  vintage film photography, Kodak Portra 400, warm tones, subtle grain,
  editorial portrait quality
negative_prompt_fragment: >-
  digital artifact, oversaturated, HDR, clinical sharpness
```

Then use it:

```bash
xflux image "a portrait of a musician" --preset my-look
```

---

## xgen video

Generate video via keyframe assembly (mflux backend) or Wan2.1 (wan backend).

```
uv run xgen video [OPTIONS] PROMPT
```

### Arguments

| Argument | Description |
|---|---|
| `PROMPT` | Text prompt (required, min 3 characters) |

### Options

| Option | Short | Type | Default | Description |
|---|---|---|---|---|
| `--backend` | `-b` | TEXT | `mflux` | `mflux` (keyframe assembly) or `wan` (Wan2.1 model) |
| `--model` | `-m` | TEXT | `zimage-turbo` | Image model for keyframes (mflux backend). Supported: all image models |
| `--steps` | `-s` | INT | model-specific | Inference steps per keyframe (mflux backend) |
| `--frames` | | INT | 16 | Number of keyframes to generate (mflux backend) |
| `--fps` | | INT | 12 | Frames per second for the assembled MP4 |
| `--width` | | INT | 1152 px | Keyframe width in pixels (mflux backend) |
| `--height` | | INT | 1536 px | Keyframe height in pixels (mflux backend) |
| `--seed` | | INT | random | Base seed; per-keyframe seeds derived as `base + i*11` |
| `--output` | `-o` | PATH | `output/YYYY-MM-DD/videos/` | Output directory |
| `--image` | | TEXT | — | Source image for image-to-video (wan backend) |
| `--max-memory` | | FLOAT | — | Hard cap on total MLX memory (GB) |
| `--mlx-cache-limit` | | FLOAT | — | MLX buffer-cache limit (GB) |
| `--low-ram` / `--no-low-ram` | | FLAG | off | Evict model after video is assembled |
| `--max-rss` | | FLOAT | — | Hard RSS cap (GB); aborts with exit 137 if exceeded |
| `--mem-report` | | FLAG | off | Print MLX peak/active/cache memory after generation |
| `--raw-prompt` / `--no-raw-prompt` | | FLAG | off | Bypass per-model prompt formatting for keyframes |
| `--help` | | | | Show help and exit |

### Examples

```bash
# Fast video: 4 keyframes @ 8 fps (~49s at 512x512 with zimage-turbo)
uv run xgen video "a red fox in snow, subtle camera drift" \
  --model zimage-turbo --width 512 --height 512 --frames 4 --fps 8

# 16-frame cinematic sequence with dev model
uv run xgen video "a mountain at dawn, clouds rolling in slowly" \
  --model dev --steps 4 --frames 16 --fps 12 --seed 1234

# Reproducible keyframe video (explicit seed)
uv run xgen video "ocean waves crashing on rocks" \
  --model zimage-turbo --seed 42 --frames 8 --fps 8

# High-quality video via Wan2.1 (requires setup — see docs/video.md)
uv run xgen video "a peaceful forest stream" --backend wan

# Image-to-video via Wan2.1
uv run xgen video "the scene comes to life" \
  --backend wan --image /path/to/photo.jpg
```

### Notes

- **ffmpeg required** for mflux backend. Install: `brew install ffmpeg`
- **Even dimensions required**: odd `--width` / `--height` values are silently rounded down to keep libx264 happy.
- **Wan backend requires setup**: see [docs/video.md](video.md) for `.venv-wan` and weight instructions.
- Guidance and quantize are always taken from model defaults for video (not exposed as flags) to keep keyframe generation simple.
- Pass `--json` for machine-readable output — see [docs/agentic-usage.md](agentic-usage.md).

---

## xgen batch

Batch-generate images from a text file, one prompt per line.

```
uv run xgen batch [OPTIONS] PROMPTS_FILE
```

### Arguments

| Argument | Description |
|---|---|
| `PROMPTS_FILE` | Path to a text file with one prompt per line (required) |

### Options

| Option | Short | Type | Default | Description |
|---|---|---|---|---|
| `--model` | `-m` | TEXT | `dev` | Model to use for all prompts. Supported: all image models |
| `--output` | `-o` | PATH | `output/YYYY-MM-DD/batch/` | Output directory |
| `--max-memory` | | FLOAT | — | Hard cap on total MLX memory (GB) |
| `--mlx-cache-limit` | | FLOAT | — | MLX buffer-cache limit (GB) |
| `--low-ram` / `--no-low-ram` | | FLAG | off | Evict model after each generation |
| `--max-rss` | | FLOAT | — | Hard RSS cap (GB); aborts with exit 137 if exceeded |
| `--mem-report` | | FLAG | off | Print MLX peak/active/cache memory after batch |
| `--help` | | | | Show help and exit |

### Prompts file format

```
# Lines starting with # are not treated as prompts (they're not blank, so currently included)
a red fox in snow
a mountain at dawn
a cyberpunk city at night
```

Blank lines are skipped. Each non-blank line becomes one generation.

### Examples

```bash
# Batch with fast model
uv run xgen batch prompts.txt --model zimage-turbo

# Batch with memory guard
uv run xgen batch prompts.txt --model dev \
  --max-memory 16 --max-rss 18 --low-ram

# Custom output directory
uv run xgen batch prompts.txt --output /Volumes/External/generations
```

### Notes

- The model is loaded once and reused across all prompts (fast path).
- Use `--low-ram` to evict and reload per prompt when total memory is tight.
- Steps, guidance, and seed are always taken from model defaults (not exposed as
  per-prompt flags). For per-prompt control, use a shell loop over `xgen image`.
- Pass `--json` for machine-readable output — see [docs/agentic-usage.md](agentic-usage.md).

---

## xgen personas

Install and manage xflux Claude persona agents and skill trees.
Persona content ships inside the `xgen` wheel; this command copies it to
`.claude/` (local) or `~/.claude/` (global) so Claude Code can load the agents
by name. See `docs/xflux.md` for the full `xflux personas` reference.

```bash
# List what is available in the package
xgen personas list

# Install to the current project's .claude/agents/
xgen personas install --local

# Install globally to ~/.claude/agents/
xgen personas install --global

# Overwrite already-installed files
xgen personas install --global --force

# Preview without writing
xgen personas install --dry-run
```

Installed agents:
- `xflux-photographer` — still-image specialist (dev, Redux, ControlNet, Fill, Kontext)
- `xflux-illustrator` — concept/graphic artist (qwen, ideogram, flux2-klein, img2img)
- `xflux-storyboarder` — narrative production (full `xgen project` pipeline + Wan I2V)

---

## xgen infographic

Turn a prompt into an infographic: **markdown**, **mermaid**, **svg**, or
**png**. This feature uses the network — content is drafted via the
OpenRouter API (set `OPENROUTER_API_KEY` in a git-ignored `.env.local`); all
rendering stays local. See [infographic.md](infographic.md) for full detail.

```bash
# Structured Markdown infographic
xgen infographic "history of the internet" --format markdown

# A Mermaid diagram (rendered client-side, offline, in the web UI)
xgen infographic "how a request flows through a CDN" --format mermaid

# A standalone SVG document, written to ./out
xgen infographic "the water cycle" --format svg -o ./out

# A rasterised PNG at a custom width, machine-readable JSON output
xgen infographic "AI milestones 2015-2026" --format png --width 1600 --json

# Swap the OpenRouter model for one run
xgen infographic "org chart" --format svg --model openai/gpt-4o
```

| Flag | Default | Notes |
|---|---|---|
| `--format`, `-f` | `markdown` | `markdown`, `mermaid`, `svg`, or `png` |
| `--width` / `--height` | 1200 / auto | Raster size in px — **png only** |
| `--model` | `XGEN_INFOGRAPHIC_MODEL` | OpenRouter model slug override (default `anthropic/claude-sonnet-4.5`) |
| `-o`, `--output` | dated output dir | Output directory |
| `--json` | off | Emit `{path, format, model, prompt}` JSON |

A missing key fails fast with an actionable message; `--width`/`--height` on a
non-png format exits 1.

## Generate page & cloud providers (web UI + REST)

The Lightbox **Generate** page (`/generate` when running `xflux serve`) drives
`POST /v1/generate` through a provider adapter layer: **Local MLX** (the default,
on-device) and **Fireworks.ai** cloud text-to-image. Pick a provider, a model
(the list comes from `GET /v1/models`, each entry carrying a `provider` field),
tune the controls, and optionally supply an img2img source (local only —
uploaded, or deep-linked from the gallery via **Open in Generate**).

Fireworks is an optional network provider, like OpenRouter for `infographic` —
set `FIREWORKS_API_KEY` in the environment or the git-ignored `.env.local` (never committed). It runs
only when a request selects `provider="fireworks"`.

> ⚠️ Fireworks image generation is **unverified / possibly deprecated** (a live
> test returned HTTP 401 and Fireworks has signalled image-gen deprecation). The
> adapter fails cleanly; **Local MLX is the verified-working path.**

See [generate.md](generate.md) for the provider adapter pattern, the moderation
toggle (provider-side filters only), and the full Fireworks status note.
