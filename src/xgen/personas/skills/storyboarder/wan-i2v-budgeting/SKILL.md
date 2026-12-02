---
name: Wan I2V Budgeting
description: >
  Decide when and how to promote a shot to the expensive Wan image-to-video
  (I2V) tier. Covers T2V vs I2V auto-selection, the I2V model directory, the
  --tiling high-res recipe, and memory/time budget guidance.
---

# Wan I2V Budgeting

## When to use

Wan I2V is the only GPU-expensive motion tier (~12 min/shot). Reach for it only
for hero shots that genuinely need real generative motion — after you have
previewed timing with the free `project tween` pass. Everything else should stay
on `none` / `kenburns` / `interpolate`.

## T2V vs I2V auto-selection

The `xflux video` command picks the Wan model directory automatically from whether
`--image` is present:

- **No `--image`** → text-to-video (T2V). Uses `XGEN_WAN_MODEL_DIR`
  (default `~/.cache/huggingface/wan-t2v-1.3b`).
- **`--image <path>`** → image-to-video (I2V). Uses `XGEN_WAN_I2V_MODEL_DIR`
  (default `~/.cache/huggingface/wan-i2v-14b`).

`--image` only works with `--backend wan`. With `--backend mflux` it exits with
code 1 — the keyframe backend has no I2V path.

A pre-flight guard runs before the subprocess launches. It raises a clear
`RuntimeError` if the I2V directory does not exist, or if its `config.json` has
`model_type: t2v` (you pointed at a T2V model by mistake). No cryptic GPU crash.

## One-off I2V (animate a still)

```bash
# Safe default resolution (480x272), I2V model auto-selected by --image
xflux video "Ada pushes through the rain, slow motion" \
  --backend wan \
  --image refs/ada__s01_001__v1.png \
  --max-rss 90

# Cinematic high-res — REQUIRED recipe: --tiling, compile ON
xflux video "Ada pushes through the rain, slow motion" \
  --backend wan \
  --image refs/ada__s01_001__v1.png \
  --width 832 --height 480 \
  --tiling \
  --max-rss 90
```

## I2V inside the project pipeline (preferred)

For storyboard shots, render through the pipeline so the manifest drives
consistency. A shot with `motion.method: wan` renders as Wan video:

```bash
# Render the still first, then the video clip for one hero shot
xgen project render --stills-only --shot s01_001
xgen project render --video --shot s01_001 --max-rss 90

# High-res Wan in the pipeline (tiling flag is on render)
xgen project render --video --shot s01_001 --tiling --max-rss 90
```

`render --video` accepts `--tiling/--no-tiling` and `--no-compile/--compile`
(default compile ON), mirroring the one-off video flags.

## Resolution, time, and memory budget

| Resolution | Recipe | Time | Peak RSS |
|---|---|---|---|
| 480×272 (default) | `--backend wan` | ~3 min | low |
| 832×480 (cinematic) | `--backend wan --width 832 --height 480 --tiling` | ~3 min | ~3.3 GB |

Rules:
- Wan width/height default to **480×272** when using `xflux video --backend wan`
  directly (source: `src/xgen/cli.py` lines 661–664). **In the project pipeline**
  (`xgen project render --video`), dimensions come from the manifest —
  `ProjectDefaults.width` / `height` default to **1152×1536**. Budget memory
  accordingly for project-pipeline shots; don't assume 480×272.
- Frame count defaults to **81** and must be **4n+1** for Wan.
- `--tiling` (VAE spatial tiling) is the correct recipe for ≥832×480.
- `--no-compile` is **NOT** recommended at high res — it caused ~100 GB OOM.
  Use `--tiling` with compile ON instead.
- Always set `--max-rss` (e.g. `--max-rss 90`) as a hard RSS watchdog ceiling;
  if exceeded the process is killed with `os._exit(137)`.

## Budget discipline

1. Render all stills: `xgen project render --stills-only`
2. Preview motion for free: `xgen project tween --all` (~2 s/shot)
3. Pick the 2–3 hero shots that truly need generative motion.
4. Promote only those to `motion.method: wan` and `render --video`.

A `project plan --json` shows `wan_motion_shots` and an `estimated_total_min`
cost summary so you can see the Wan budget before committing.

## Source-verified commands

- `--image` is wan-only; mflux + `--image` exits 1 — `src/xgen/cli.py` lines 736–742
- Wan default width 480 / height 272 — `src/xgen/cli.py` lines 660–665
- Wan default frames 81 (4n+1) — `src/xgen/cli.py` lines 670–672
- I2V pre-flight guard (missing dir or `model_type: t2v`) — `src/xgen/generators/video.py` lines 67–112
- `wan_model_dir` / `wan_i2v_model_dir` (XGEN_WAN_MODEL_DIR / XGEN_WAN_I2V_MODEL_DIR) — `src/xgen/config.py` lines 184, 190
- I2V dir selected from `--image` presence — `src/xgen/generators/video.py` lines 402–417
- `render --video --tiling --no-compile` flags — `src/xgen/project/cli.py` lines 2258–2279
