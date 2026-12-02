# Video Generation

xgen supports two video backends: a lightweight **keyframe assembly** path built
on the existing image models (requires only ffmpeg), and a higher-quality
**Wan2.1 1.3B** path (requires additional setup).

---

## mflux Keyframe Backend (default)

**How it works:**

1. Generate `--frames` images with slightly varied per-frame prompts
   (each frame appends `, frame N of motion sequence`) and incrementally
   shifted seeds (`base_seed + i * 11`).
2. Write an ffmpeg concat list with per-frame durations (`1 / fps` seconds each).
3. Assemble an MP4 with `libx264 + yuv420p` at `--fps` fps using `-frames:v`
   to hard-cap the output at exactly `--frames` frames.

**Requirements:** Only `ffmpeg` and the same models used for `xgen image`.

```bash
# Install ffmpeg (macOS)
brew install ffmpeg
```

### CLI usage

```bash
# Minimal: 16 keyframes @ 12 fps with zimage-turbo (fast default)
uv run xgen video "a mountain at dawn" \
  --model zimage-turbo --width 512 --height 512

# 4-frame short clip, 8 fps (fast, ~49s at 512x512 on M4 Max)
uv run xgen video "a red fox in snow, subtle camera drift" \
  --model zimage-turbo --width 512 --height 512 --frames 4 --fps 8

# Reproducible keyframe sequence
uv run xgen video "ocean waves" --model zimage-turbo --seed 42 --frames 8 --fps 8

# Higher quality with dev model (slower, ~73s per keyframe)
uv run xgen video "a dramatic forest" --model dev --steps 4 --frames 8 --fps 12

# Custom output directory
uv run xgen video "a city at night" --output /Volumes/External/videos
```

### Key flags for mflux backend

| Flag | Default | Description |
|---|---|---|
| `--model` | `zimage-turbo` | Image model for keyframes. All image models supported |
| `--frames` | 16 | Number of keyframes to generate |
| `--fps` | 12 | Frames per second for output MP4 |
| `--width` | 1152 px | Keyframe width (must be even; rounded down if odd) |
| `--height` | 1536 px | Keyframe height (must be even; rounded down if odd) |
| `--seed` | random | Base seed; per-frame seeds derived as `base + i*11` |
| `--steps` | model default | Inference steps per keyframe |

### Output files

```
output/YYYY-MM-DD/videos/
├── video_{model}_{seed}_{timestamp}.mp4   ← assembled video
└── frames/
    ├── f1.png ... f16.png                 ← individual keyframes
    └── frames.txt                         ← ffmpeg concat list
```

### --json output

Pass `--json` for machine-readable output. See [docs/agentic-usage.md](agentic-usage.md)
for the full field reference.

```json
{
  "video_path": "/path/to/video_zimage-turbo_42_20260701T142335.mp4",
  "prompt": "a mountain at dawn",
  "seed": 42,
  "model": "zimage-turbo",
  "backend": "mflux",
  "frames": 16,
  "fps": 12,
  "width": 512,
  "height": 512,
  "frame_paths": [
    "/path/to/frames/f1.png",
    "/path/to/frames/f2.png"
  ]
}
```

The same schema is used for both backends; `frame_paths` is always `[]` for
`--backend wan` (the Wan subprocess produces a single MP4, not individual frames).

### How frame seeds create motion

Each frame uses seed `base_seed + i * 11`. The offset of 11 (a prime) creates
maximum diversity between adjacent frames while keeping all frames grounded in
the same prompt. This produces a motion-illusion effect when played back at low FPS.

---

## Wan Backend (Wan2.1 1.3B)

The Wan backend produces true text-to-video using `mlx-video` with the
Phantom-Wan-1.3B model (a ByteDance fine-tune of Wan2.1-T2V-1.3B, fully
compatible with the mlx-video Wan2.1 substrate). Wan generation runs locally
and is Metal-accelerated.

**Output frame rate:** 16 fps (Wan2.1 1.3B native, from model `config.json`
`sample_fps`).

**Safe resolution:** 480×272 (default). Resolutions ≥832×480 can trigger a Metal
GPU command-buffer timeout (`kIOGPUCommandBufferCallbackErrorTimeout`) on M-series
chips — do not use 832×480 as a default or example.

**`--mem-report` does not apply to the Wan subprocess backend.** MLX memory
telemetry is only available for in-process generation; xgen prints a note when
`--mem-report` is passed with `--backend wan`.

### This machine is already set up

The model weights and venv are pre-installed. The config defaults point to the
correct paths. No additional setup is required — just run:

```bash
uv run xgen video "a fox running through snow, cinematic" --backend wan
```

The default resolution is 480×272 (safe). To specify a custom resolution:

```bash
uv run xgen video "a fox running through snow" --backend wan \
  --width 480 --height 272
```

### What's installed where

| Component | Path |
|-----------|------|
| mlx-video venv (Python 3.12.13) | `<project>/.venv-wan/` |
| T2V model weights | `~/.cache/huggingface/wan-t2v-1.3b/` |
| T5 encoder | `t5_encoder.safetensors` (11.4 GB, bf16) |
| Transformer (bf16) | `transformer-bf16.safetensors` (2.84 GB) → `model.safetensors` |
| Transformer (4-bit) | `transformer-4bit.safetensors` (0.98 GB, cosine 0.9963 vs bf16) |
| VAE decoder | `vae-decoder.safetensors` (155 MB) → `vae.safetensors` |
| T2V Config | `config.json` (WanModelConfig, wan21_t2v_1_3b preset, `sample_fps: 16`) |
| I2V model weights | `~/.cache/huggingface/wan-i2v-14b/` (Wan2.1-I2V-14B) |
| HF cache | `HF_HOME=~/.cache/huggingface` |

### Config defaults (already baked in)

```
XGEN_WAN_PYTHON_VENV=<project>/.venv-wan/bin/python
XGEN_WAN_MODEL_DIR=~/.cache/huggingface/wan-t2v-1.3b
XGEN_WAN_I2V_MODEL_DIR=~/.cache/huggingface/wan-i2v-14b
```

These are the `AppConfig` defaults — no env vars needed unless overriding.

### Key flags for Wan backend

| Flag | Default | Description |
|---|---|---|
| `--frames` | 81 | Frames to generate. **Must be 4n+1** (81, 41, 21, 17, 13, 9, 5). |
| `--steps` | model default (~50) | Diffusion denoising steps. Fewer steps = faster but lower quality. |
| `--width` | 480 | Video width. Avoid ≥832 with height ≥480 without `--tiling`. |
| `--height` | 272 | Video height. Avoid ≥480 with width ≥832 without `--tiling`. |
| `--seed` | random | RNG seed for reproducibility. |
| `--tiling` / `--no-tiling` | off | VAE spatial tiling (`--tiling spatial`). Reduces peak decode memory. **Recommended for ≥832×480.** |
| `--no-compile` / `--compile` | compile on | Disable `mx.compile` on denoiser models. **WARNING: dramatically increases memory at high resolution — a 832×480 render used ~100 GB RSS. Use only for debugging at safe (≤480×272) resolutions.** |
| `--image` / `-i` | none | Input image for **image-to-video (I2V)**. Automatically uses the I2V model (`XGEN_WAN_I2V_MODEL_DIR`). T2V mode (no image) uses `XGEN_WAN_MODEL_DIR`. |

### Automatic I2V / T2V model selection

xgen automatically selects the right model based on whether `--image` is provided:

- **No `--image`** → uses the T2V model (`XGEN_WAN_MODEL_DIR`, default
  `~/.cache/huggingface/wan-t2v-1.3b`). Produces video from text only.
- **`--image <path>`** → uses the I2V model (`XGEN_WAN_I2V_MODEL_DIR`, default
  `~/.cache/huggingface/wan-i2v-14b`). Animates the source image guided by
  the text prompt.

**Why separate models?** The T2V model has no VAE encoder — feeding it an image
causes a cryptic GPU-timeout or weight-reshape crash deep in mlx-video. The I2V
model includes both encoder and decoder paths required for image-conditioned generation.

**Pre-flight guard:** When `--image` is provided, xgen checks the I2V model dir
*before* launching the subprocess. If the directory is missing or if its
`config.json` reports `model_type: t2v`, you get a clear, actionable error
immediately instead of a confusing GPU crash minutes into generation:

```
# Missing I2V dir
RuntimeError: --backend wan --image requires an I2V model at
'/path/to/huggingface/wan-i2v-14b'.
That directory does not exist. Download Wan2.1-I2V-14B weights there,
or set XGEN_WAN_I2V_MODEL_DIR to an existing I2V model directory.

# Wrong model type in dir
RuntimeError: The model at '/path/to/huggingface/wan-i2v-14b' has
model_type='t2v' (text-to-video only) and cannot process --image (image-to-video).
For I2V generation, use a Wan2.1-I2V-14B model and set XGEN_WAN_I2V_MODEL_DIR.
```

**Override the I2V model path:**
```bash
export XGEN_WAN_I2V_MODEL_DIR=/path/to/your/wan-i2v-14b
uv run xgen video "scene comes to life" --backend wan --image /path/to/photo.jpg
```

### Wan CLI usage

```bash
# Default: safe 480x272 resolution, 81 frames, 16 fps
uv run xgen video "a fox running through snow, cinematic" --backend wan

# Fewer frames for faster generation (must be 4n+1)
uv run xgen video "a mountain at sunset" --backend wan --frames 41

# Fewer denoising steps (default ~50; fewer = faster, less quality)
uv run xgen video "ocean waves" --backend wan --steps 20

# Combine: fast test render
uv run xgen video "city lights at night" --backend wan --frames 21 --steps 20

# Image-to-video (I2V): animate a source image
uv run xgen video "the scene comes to life" \
  --backend wan --image /path/to/photo.jpg

# Image-to-video with short clip for speed
uv run xgen video "the scene comes to life" \
  --backend wan --image /path/to/photo.jpg --frames 9

# Custom output directory
uv run xgen video "a waterfall at sunset" --backend wan \
  --output /Volumes/External/videos

# Reproducible seed
uv run xgen video "ocean waves crashing" --backend wan --seed 42
```

### Higher-resolution Wan generation (≥832×480)

The safe default resolution for Wan is 480×272. Attempting 832×480 or larger
without mitigation triggers a Metal GPU command-buffer timeout
(`kIOGPUCommandBufferCallbackErrorTimeout`) during the denoising loop.

**Recommended recipe to avoid the Metal timeout at ≥832×480:**

```bash
# RECOMMENDED for 832×480 — use --tiling (compile stays ON).
# --tiling spatial: reduces peak memory during VAE decode.
# Compile remains ON for full speed; --no-compile is NOT recommended (see warning below).
# Confirmed working: ~3 min, ~3.3 GB peak RSS on M4 Max (T2V text prompt).
uv run xgen video "your prompt" \
  --backend wan --width 832 --height 480 --frames 9 \
  --tiling
```

**WARNING: Do NOT use `--no-compile` at high resolutions.**
`--no-compile` disables `mx.compile` on the denoiser models, which dramatically
increases memory usage. A real 832×480 render with `--no-compile` ballooned to
**~100 GB RSS** and nearly froze the machine. The Wan subprocess is now
memory-guarded (see below), but avoiding `--no-compile` at high resolutions is
still strongly preferred.

`--no-compile` is kept as a flag for debugging and low-resolution use only.

**Keep the frame count small (e.g. `--frames 9`) for initial tests** — generation
time scales with frame count and the VAE decode step is the primary timeout risk.

### Subprocess memory guard

The Wan render runs as a separate subprocess. xgen's main-process RSS watchdog
(`--max-rss`) does **not** cover it. A dedicated poll loop guards the Wan
subprocess: every ~1 s it sums the RSS of the subprocess plus all its descendants
(using psutil). If the combined RSS exceeds the configured cap the whole process
group is force-killed and a descriptive error is shown:

```
RuntimeError: Wan render aborted: subprocess RSS 98.3 GB exceeded limit 54.4 GB.
Try a smaller --width/--height or --frames, or set --max-rss.
```

**Default cap:** 85 % of total physical RAM (no explicit configuration needed).

**Override with `--max-rss`:**

```bash
# Cap the Wan subprocess at 40 GB
uv run xgen video "a cinematic scene" \
  --backend wan --tiling --max-rss 40
```

`--max-rss` applies to the Wan subprocess RSS (subprocess + all descendants)
when using `--backend wan`.

### Resolution safety

| Resolution | Status | Notes |
|---|---|---|
| 480×272 | **Safe (default)** | Verified on M4 Max. ~7m43s for 81 frames at 16fps. |
| 480×272 portrait | Safe | Try 272×480. |
| 832×480 | **Confirmed with `--tiling`** | Verified ~3 min, ~3.3 GB peak. Use `--tiling` (compile ON). |
| Larger | **Unsafe without mitigation** | Metal GPU timeout risk increases with resolution. |

> **Why 832×480 needs `--tiling`:** A real render at 832×480 hit
> `kIOGPUCommandBufferCallbackErrorTimeout` during the Metal GPU command.
> A separate render with `--no-compile` at the same resolution ballooned to
> ~100 GB RSS. The recommended workaround is `--tiling` (compile stays ON),
> confirmed at ~3 min and ~3.3 GB peak RSS on M4 Max. Peak RSS is dramatically
> lower than the un-tiled path. The subprocess is memory-guarded (force-killed
> at 85 % of RAM or the user-configured `--max-rss` limit).
>
> **`--no-compile` is NOT recommended:** disabling `mx.compile` caused a ~100 GB
> OOM at 832×480. Do not combine `--no-compile` with `--tiling` at high resolutions.

### Speed vs quality tradeoff

The model directory has both a bf16 (quality) and 4-bit (speed) transformer.
`model.safetensors` currently symlinks to the bf16 version.
To switch to 4-bit (~4× faster denoising):

```bash
# 1. Update config.json to declare quantization
python3 -c "
import json
path = '/path/to/huggingface/wan-t2v-1.3b/config.json'
cfg = json.load(open(path))
cfg['quantization'] = {'bits': 4, 'group_size': 64}
json.dump(cfg, open(path, 'w'), indent=2)
print('Updated config.json with quantization metadata')
"

# 2. Update model.safetensors symlink to 4-bit weights
ln -sf transformer-4bit.safetensors ~/.cache/huggingface/wan-t2v-1.3b/model.safetensors

# 3. Verify
ls -la ~/.cache/huggingface/wan-t2v-1.3b/model.safetensors
```

### Why a separate venv?

`mlx-video` has `librosa` and `numba` dependencies that conflict with Python 3.13.
xgen runs on Python 3.13; the Wan subprocess runs in the Python 3.12 venv via
`subprocess.check_call`, avoiding the conflict without requiring xgen to downgrade.

### Fast-fail behaviour

If the Wan venv is not found at the configured path, xgen fails immediately:

```
RuntimeError: --backend wan: the mlx-video venv Python was not found at
'/path/to/xflux/.venv-wan/bin/python'.
```

No subprocess is spawned — it fails before any IO.

### Performance reference (M4 Max, bf16 model, 480×272)

| Setting | Time |
|---------|------|
| T5 encode | ~6 s |
| 50 denoising steps at 480×272 | ~6–7 min |
| VAE decode (81 frames) | ~1–2 min |
| **Total (480×272, 81 frames, bf16)** | **~7–8 min** |
| Output fps | 16 |

Switch to the 4-bit model (see above) for ~4× faster denoising.

### Output file (Wan backend)

```
output/YYYY-MM-DD/videos/wan_{prompt_hash}_{timestamp}.mp4
```

`prompt_hash` is the first 12 characters of `sha256(prompt)` — deterministic
across runs for the same prompt, stable across Python versions (sha256, not `hash()`).
The timestamp ensures successive runs with the same prompt produce distinct files.

### Wan VideoResult contract

- `path`: the MP4 produced by the Wan subprocess
- `frame_paths`: always `[]` — the subprocess produces a single output MP4
- `fps`: 16 (read from model `config.json` `sample_fps`, else default 16)
- `num_frames`: the count **requested** from the subprocess (default 81); actual count
  in the MP4 may vary if Wan truncates output

### --json output (Wan backend)

Uses the same schema as the mflux backend. `frame_paths` is always `[]` and
`fps` is 16 (read from `config.json`).

```json
{
  "video_path": "/path/to/videos/wan_a1b2c3d4ef56_20260701T142335.mp4",
  "prompt": "a fox running through snow, cinematic",
  "seed": null,
  "model": "zimage-turbo",
  "backend": "wan",
  "frames": 81,
  "fps": 16,
  "width": 480,
  "height": 272,
  "frame_paths": []
}
```

### Setting up on a new machine

1. Create a Python 3.12 venv for mlx-video:
   ```bash
   uv venv /path/to/.venv-wan --python 3.12
   ```

2. Install mlx-video into the venv:
   ```bash
   /path/to/.venv-wan/bin/pip install git+https://github.com/Blaizzy/mlx-video.git
   ```

3. Download Phantom-Wan-1.3B (MLX safetensors) from HuggingFace:
   ```bash
   # mlx-community/Phantom-Wan-1.3B — ~14.4 GB total
   huggingface-cli download mlx-community/Phantom-Wan-1.3B \
     --local-dir /path/to/models/wan-t2v-1.3b
   ```

4. Configure xgen to use the new paths:
   ```bash
   export XGEN_WAN_PYTHON_VENV=/path/to/.venv-wan/bin/python
   export XGEN_WAN_MODEL_DIR=/path/to/models/wan-t2v-1.3b
   ```
   Or add to `.env` in the project root.

5. Verify:
   ```bash
   uv run xgen video "a simple test" --backend wan
   ```

---

## ffmpeg Notes

### Installing

```bash
# macOS (recommended)
brew install ffmpeg

# Verify
ffmpeg -version
```

### When ffmpeg is missing

```
RuntimeError: ffmpeg is not installed; cannot assemble video frames into an MP4.
Install ffmpeg (e.g. 'brew install ffmpeg' on macOS) and re-run,
or run the helper script manually: /path/to/frames/assemble_video.sh
```

xgen writes `frames/assemble_video.sh` so you can assemble manually after
installing ffmpeg, without regenerating frames.

### ffmpeg command used

```bash
ffmpeg -y -f concat -safe 0 -i frames.txt \
       -c:v libx264 -pix_fmt yuv420p -r 12 -vsync cfr -frames:v 16 \
       video_zimage-turbo_42_20260626T142335.mp4
```

Key flags:
- `-f concat`: uses concat demuxer (required for still-image assembly)
- `-c:v libx264 -pix_fmt yuv420p`: widely compatible H.264 video
- `-r {fps} -vsync cfr`: constant frame rate output
- `-frames:v {N}`: hard-cap at exactly N frames (prevents N+1 frame defect)

---

## P3 Narrative Pipeline — Per-Shot Clip Render and Film Assembly

The narrative pipeline (`xgen project`) extends the still-render pipeline (P2) with
per-shot video clip generation and final film assembly (P3).

### Motion methods

Each shot can specify a `motion_method` in the manifest. The three supported values are:

| Method | Backend | Description |
|---|---|---|
| `none` | `SimpleFrameVideoGenerator` | T2V keyframe assembly (mflux + ffmpeg). No reference image. |
| `kenburns` | ffmpeg zoompan only | Zoom/pan applied to the still image. No model needed. |
| `wan` | `WanVideoGenerator` I2V | Wan2.1 I2V animates the rendered still. Requires I2V model. |
| `interpolate` | *deferred* | Frame interpolation — **not yet implemented** (P3.5). Returns `E_NOT_IMPLEMENTED`. |

If a shot's camera spec has `requires_wan=True` (set by certain camera moves), the
`wan` strategy is used regardless of the shot's explicit `motion_method`.

### `project render --video` — render stills then clips

```bash
# Render stills + clips for all shots in the project
xflux project render --video

# Render stills + clips for specific shots
xflux project render --video --shot s01 --shot s02

# Override motion method for this run
xflux project render --video --motion none

# Enable Wan VAE tiling (required for ≥832px wide; auto-enabled at width ≥ 832)
xflux project render --video --tiling

# Dry run — show the plan without generating anything
xflux project render --video --dry-run

# JSON output (for agent consumption)
xflux project render --video --json
```

The `--video` flag adds clip generation after the still pass. Without `--video`, only
stills are rendered (backward-compatible default). With `--stills-only`, clip generation
is skipped even if `--video` is also given.

**JSON envelope (with `--json`):**
```json
{
  "ok": true,
  "shots": [
    {
      "shot_id": "s01",
      "status": "rendered",
      "cached": false,
      "still_path": "/path/to/output/stills/s01_ab12cd34.png",
      "clip_path": "/path/to/output/clips/s01_ef56gh78.mp4",
      "clip_status": "rendered",
      "elapsed_s": 12.3,
      "error": null
    }
  ]
}
```

### `project assemble` — concat clips into the final film

```bash
# Assemble all clips into the final film
xflux project assemble

# Dry run — show what would be assembled
xflux project assemble --dry-run

# JSON output
xflux project assemble --json
```

Requires all shots to have rendered clips in the lockfile (run `render --video` first).
Assembly is pure ffmpeg concat (`-c copy`) — no re-encoding.

**JSON output shape:**
```json
{
  "ok": true,
  "film_path": "/path/to/output/film/test-film.mp4",
  "num_clips": 4,
  "elapsed_s": 1.2
}
```

### Wan I2V recipe for narrative pipeline (~40–50 GB peak, 14B model)

The `wan` motion method in the project pipeline uses the I2V-14B model to animate
the rendered still. Peak RSS is higher than T2V-1.3B (~40–50 GB for the 14B model).

**Recommended flags:**

```bash
# Render with Wan I2V + tiling for shots with motion_method=wan
xflux project render --video --tiling --max-rss 50

# Or, for a specific shot
xflux project render --video --shot s01 --tiling --max-rss 50
```

- `--tiling` enables VAE spatial tiling; strongly recommended for ≥832px wide shots.
- `--max-rss 50` caps the Wan subprocess at 50 GB and force-kills it if exceeded.
- Auto-tiling: when the shot's width ≥ 832, tiling is enabled automatically even
  without the explicit flag (prevents the ~100 GB OOM seen at 832×480 without tiling).

### Clip caching

Clip renders are cached by content hash. The hash covers:
- The still's hash (captures all still-render inputs)
- `video_backend`, `video_frames`, `video_fps`
- `tiling` and `no_compile` flags
- Ken-Burns filtergraph string (empty for other strategies)

If inputs are unchanged and the clip file exists, `project render --video` skips the
clip (status: `cached`). Use `--force` to bypass the cache.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | `E_NO_PROJECT` — no `xgen-project.yaml` found |
| 5 | `E_CLIP_MISSING` / `E_STILL_MISSING` / `E_BACKEND_UNAVAILABLE` |
| 10 | `E_NOT_IMPLEMENTED` — `interpolate` motion method is P3.5 (deferred) |
