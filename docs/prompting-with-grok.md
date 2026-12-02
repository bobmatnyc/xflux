# Prompting with Grok (and other LLMs)

This guide explains how to use an external LLM — Grok, Claude, GPT-4, or any
other chat model — to generate **xflux command files** that you can run
sequentially with `xflux run`.

---

## The supported workflow today

```
1. Paste the system prompt below into Grok (or your LLM of choice).
2. Describe the images/videos you want.
3. Grok writes a command file — one xflux command per line.
4. Save the file (e.g. grok-commands.txt).
5. Run it:  xflux run grok-commands.txt
```

> **Note — `--prompt` markdown mode is UPCOMING (not yet shipped).**
> The command-file + `xflux run` flow described here is the supported path today.

---

## Running a command file

```bash
# Preview what will execute (no generation, no side effects)
xflux run grok-commands.txt --dry-run

# Preview and emit machine-readable JSON
xflux run grok-commands.txt --dry-run --json

# Execute sequentially (stop on first failure — the default)
xflux run grok-commands.txt

# Execute and keep going even if one command fails
xflux run grok-commands.txt --continue-on-error

# Machine-readable JSON results (paths, status, elapsed)
xflux run grok-commands.txt --json
```

### What `xflux run` does

- Reads the file line by line; **skips blank lines and `#` comments**.
- Each command line may be written as any of:
  - `xflux image "..." --model dev`
  - `xgen image "..."`
  - `uv run --directory /path/to/xflux xgen image "..."`
  - bare: `image "..." --model dev`
  
  All forms are normalised — the prefix is stripped automatically.
- For any `--backend wan` line that omits `--max-rss`, **`--max-rss 70` is
  auto-injected** and logged. This prevents a runaway Wan render from
  OOM-freezing the machine.
- Always **sequential** — never concurrent (memory safety).
- Exit code is non-zero if any command failed.

---

## Quick reference: shipped CLI surface

Use this section to check what flags actually exist before writing commands.

### Image generation

```
xflux image PROMPT [OPTIONS]

Options:
  --model / -m    zimage-turbo | dev | qwen | ideogram | qwen-edit
  --width         output width (default: 1152)
  --height        output height (default: 1536)
  --steps / -s    diffusion steps (model default if omitted)
  --guidance / -g classifier-free guidance (model default if omitted)
  --seed          RNG seed (random if omitted)
  --quantize / -q 4 or 8 (model default if omitted)
  --output / -o   output directory
  --mem-report    print MLX peak/active memory after generation
  --raw-prompt    bypass per-model prompt formatting (sends prompt verbatim)
  --max-rss       hard RSS cap in GB (watchdog; kills process if exceeded)
  --max-memory    total MLX memory cap in GB
  --mlx-cache-limit  MLX buffer-cache limit in GB
  --low-ram       evict model after each generation
```

### Video generation

```
xflux video PROMPT [OPTIONS]

Options:
  --backend       mflux (keyframes, default) | wan (Wan2.1 T2V/I2V)
  --model / -m    image model for keyframes (mflux backend; default: zimage-turbo)
  --frames        number of frames (mflux default: 16; Wan default: 81, must be 4n+1)
  --fps           output MP4 frame rate (mflux backend; default: 12)
  --width         frame width
  --height        frame height
  --seed          base seed (mflux: per-frame seeds derived as base + i*11)
  --image / -i    source image for I2V (wan backend only)
  --tiling        enable VAE tiling (wan; recommended at >=832x480)
  --no-compile    disable mx.compile (wan; NOT recommended at high res — caused ~100 GB OOM)
  --steps / -s    inference steps
  --max-rss       hard RSS cap in GB (ALWAYS include for wan commands)
  --output / -o   output directory
```

### Supported models

| CLI name | Kind | Default steps | Notes |
|---|---|---|---|
| `zimage-turbo` | image | 4 | Fastest; guidance-free; ~10.5 GB peak |
| `dev` | image | 20 | High-quality Flux.1-dev; ~20 GB peak |
| `qwen` | image | 4 | Long-prompt capable; ~38 GB peak |
| `ideogram` | image | 28 | Text/layout quality; ideogram prompt JSON wrapping |
| `qwen-edit` | edit | 4 | Image editing; requires `--image`; ~39 GB peak |

`schnell` is NOT installed on this machine. Do not generate commands for it.

### Video backends

| Scenario | Command pattern |
|---|---|
| Quick keyframe video | `xflux video "..." --model zimage-turbo --frames 8 --fps 12` |
| Wan T2V (safe res) | `xflux video "..." --backend wan --width 480 --height 272 --max-rss 70` |
| Wan T2V (high res) | `xflux video "..." --backend wan --width 832 --height 480 --tiling --max-rss 70` |
| Wan I2V | `xflux video "..." --backend wan --image src.png --frames 9 --max-rss 70` |

**Always include `--max-rss 70` on every wan command.** (`xflux run` auto-injects
it if you forget, but being explicit is safer.)

---

## Grok system prompt (copy-paste ready)

Paste the block below verbatim into Grok's "System prompt" or "Custom instructions"
field before your generation session.

```
You are a command-file generator for xflux, a local Apple Silicon image and
video generation tool.

RULES:
1. Output ONLY executable command lines — one per line. No prose. No markdown
   code fences. No explanations inside the command file.
2. Use comment lines (starting with #) only to label sections or group commands.
3. Every command must start with "xflux image" or "xflux video".
4. One creative idea per command — do not cram multiple concepts into one prompt.
5. Group commands by model (all zimage-turbo lines together, all dev lines
   together, etc.) to benefit from the in-process model cache.
6. For wan video, ALWAYS include --max-rss 70.
7. Do NOT use --model schnell — it is not installed.
8. Keep prompts concrete: subject, lighting, composition, lens/shot type.
   For ideogram: also include text to render and layout description.

MODELS YOU MAY USE:
- zimage-turbo  fastest image, guidance-free, 4 steps
- dev           high-quality image, ~20 steps
- qwen          long-prompt image, 4 steps, good for detailed descriptions
- ideogram      text/layout quality image, 28 steps; wrap prompts richly
- qwen-edit     image editing only; MUST include --image <path>

VIDEO BACKENDS:
- mflux (default): keyframes via zimage-turbo; use --frames and --fps
- wan: Wan2.1; always --max-rss 70; safe resolution 480x272; high-res 832x480 + --tiling (compile stays ON; do NOT add --no-compile at high res)

OUTPUT FORMAT:
Produce a plain text file. Example:

# --- zimage-turbo images ---
xflux image "a red fox curled in fresh snow, golden hour, telephoto 200mm" --model zimage-turbo --seed 42
xflux image "a red fox jumping over a frozen creek, motion blur, wide angle" --model zimage-turbo --seed 43

# --- dev images ---
xflux image "a red fox in a pine forest at dusk, cinematic, film grain, shallow DOF" --model dev --steps 20 --seed 100

# --- keyframe video ---
xflux video "a red fox walking through snow, gentle drift, wide shot" --model zimage-turbo --frames 8 --fps 12 --seed 200

# --- wan video (safe resolution) ---
xflux video "a red fox turns and looks at camera, ambient forest light" --backend wan --width 480 --height 272 --frames 17 --max-rss 70
```

---

## Example command files

### Example 1 — quick image exploration

```
# Character study — red fox, multiple lighting setups
# Generated 2026-06-26 by Grok

# --- zimage-turbo (fast iteration) ---
xflux image "a red fox sitting upright in fresh snow, soft winter light, eye-level, 85mm portrait lens" --model zimage-turbo --seed 10 --width 1024 --height 1024
xflux image "a red fox seen from above, snow angel shape beneath it, overhead shot, desaturated palette" --model zimage-turbo --seed 11 --width 1024 --height 1024
xflux image "close-up of red fox face, amber eyes, frost on whiskers, macro lens, f/2.8" --model zimage-turbo --seed 12

# --- dev (higher quality selects) ---
xflux image "a red fox in a snow-covered pine forest at blue hour, cinematic 2.39:1, fog, shallow depth of field" --model dev --steps 20 --seed 100
```

### Example 2 — mixed image + video session

```
# Forest scene — stills then video
# Run with: xflux run forest-session.txt

# --- stills (zimage-turbo) ---
xflux image "dense pine forest, shafts of morning light, no people, photorealistic" --model zimage-turbo --seed 1 --width 1152 --height 768
xflux image "same pine forest at dusk, warm orange glow, mist" --model zimage-turbo --seed 2 --width 1152 --height 768

# --- keyframe video clip ---
xflux video "slow camera push through morning pine forest, light rays, birds, 4K feel" --model zimage-turbo --frames 12 --fps 12 --seed 50

# --- wan video (safe res) ---
xflux video "a single pine tree branch swaying in breeze, sunlit, macro" --backend wan --width 480 --height 272 --frames 17 --max-rss 70
```

### Example 3 — ideogram text-in-image

```
# Text rendering with ideogram
# Note: ideogram wraps prompts in structured JSON automatically.

xflux image "a bold vintage poster reading 'GOLDEN HOUR', retro letterpress, warm amber tones, centered layout" --model ideogram --steps 28 --seed 300
xflux image "a neon sign spelling 'OPEN 24H', rain-slicked city street at night, cyberpunk, bokeh background" --model ideogram --steps 28 --seed 301
```

---

## Tips for good results

**Concrete prompts win.** "a red fox" + lighting + lens + shot type + mood
outperforms vague concepts every time.

**Group by model.** xflux caches the model in-process. If you mix `zimage-turbo`
and `dev` commands randomly, each model switch costs a reload (10–40 seconds).
Put all `zimage-turbo` lines together, then all `dev` lines together.

**Use `--dry-run` first.** Always preview before a long batch:

```bash
xflux run grok-commands.txt --dry-run
```

The dry-run shows exactly what will be executed (including any auto-injected
`--max-rss`) without consuming any GPU time.

**Iterate with seeds.** Fix a seed once you like a composition; then vary the
prompt slightly across a range of seeds (+1, +2, …) to explore the space.

**For wan video, keep resolution safe by default:**
- Safe: `--width 480 --height 272`
- High-res: `--width 832 --height 480 --tiling` (compile stays ON; `--no-compile` is NOT recommended — caused ~100 GB OOM)
