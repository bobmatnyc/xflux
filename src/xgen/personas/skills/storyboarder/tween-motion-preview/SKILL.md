---
name: Tween Motion Preview
description: >
  Generate cost-free kenburns or interpolate motion previews for all shots
  after still rendering, using xgen project tween --all. Use before
  committing any shots to the expensive Wan I2V video tier.
---

# Tween Motion Preview

## When to use

After rendering stills for all shots with `project render --stills-only`,
run `project tween --all` to generate cheap ffmpeg-based motion clips for
every shot. This lets you review timing, pacing, and visual rhythm before
spending ~12 minutes per shot on Wan I2V.

The two cheap tween methods:
- `kenburns` — slow zoom/pan across the still (Ken Burns effect)
- `interpolate` — ffmpeg minterpolate frame-blend (smoother but slightly
  distorted at high motion rates)

Both are CPU-only and take ~2 seconds per shot.

## Workflow

```bash
# Step 1: render all stills (no video yet)
xgen project render --stills-only

# Step 2: preview all shots with kenburns tween (~2s per shot, CPU-only)
xgen project tween --all

# Step 3: review the tween clips — identify which shots need full Wan video
# Step 4: promote hero shots to Wan I2V
xgen project render --video --shot <hero-shot-id> --max-rss 90
```

## Tween command flags

```bash
# Tween all shots (default method: kenburns)
xgen project tween --all

# Use interpolate method instead of kenburns
xgen project tween --all --method interpolate

# Tween only specific shots
xgen project tween --shot s01_001 --shot s01_003

# Preview without generating (dry-run)
xgen project tween --all --dry-run

# Force re-render even if tween is already fresh
xgen project tween --all --force

# JSON output for agent consumption
xgen project tween --all --json
```

## Motion method selection

| Method | `--motion-method` in manifest | Use for |
|---|---|---|
| `kenburns` | `kenburns` | Establishing shots, landscape, slow reveals |
| `interpolate` | `interpolate` | Action shots, smoother motion suggestion |
| Wan I2V | `wan` | Hero shots where actual motion is essential |

Shots with `motion.method: none` in the manifest are skipped by `tween --all`.

## Promoting shots to Wan I2V

After reviewing tween clips, identify the 2–3 hero shots that genuinely
need full video. Promote them in the manifest and render:

```bash
# Check current status (fresh/stale/missing per shot)
xgen project status --json

# Render full video only for the hero shot
# (requires XGEN_WAN_I2V_MODEL_DIR to point to the I2V model)
xgen project render --video --shot s01_003 --max-rss 90

# Full Wan render: safe 480×272 default, add --tiling for 832×480
xgen project render --video --all --max-rss 90
```

## Budget guidance

| Tier | Command | Time per shot | Notes |
|---|---|---|---|
| Still | `render --stills-only` | ~20s (dev model) | Single frame |
| Tween | `tween --all` | ~2s | ffmpeg only; no GPU |
| Wan I2V | `render --video` | ~12 min | I2V 14B; budget carefully |

Rule: always render stills → run tween → select hero shots → Wan video.
Do not skip the tween pass; it reveals timing problems cheaply.

## Checking status after tween

```bash
xgen project status
# Shows fresh/stale/missing for both stills and clips per shot

xgen project status --json
# Machine-readable; parse shots[*].status for agent loops
```

## Source-verified commands

- `xgen project tween --all` — `src/xgen/project/cli.py` line 2573
- `--method kenburns|interpolate` — `src/xgen/project/cli.py` line 2587
- `--shot <id>` (repeatable) — `src/xgen/project/cli.py` line 2579
- `xgen project render --stills-only` — `src/xgen/project/cli.py` line 2254
- `xgen project render --video --shot <id>` — `src/xgen/project/cli.py` line 2258
- `xgen project status` — `src/xgen/project/cli.py` line 2103
