---
name: Assembly Workflow
description: >
  Take rendered shots through the final stages: stills → tween preview →
  Wan video → assemble. Covers the real render/tween/assemble commands and
  flags (there is no "stills" or invented command), and the concat order.
---

# Assembly Workflow

## When to use

After characters and the storyboard are defined, this is the end-to-end render
sequence that turns shots into a finished MP4. The four real commands are
`render`, `tween`, `render --video`, and `assemble` — there is no separate
"stills" command and no command other than `assemble` that concatenates clips.

## The pipeline order

```bash
# 1. Stills for every planned/stale shot (no video)
xgen project render --stills-only

# 2. Free motion preview for all shots (kenburns/interpolate, ffmpeg-only)
xgen project tween --all

# 3. Generative video ONLY for hero shots (motion.method: wan)
xgen project render --video --shot s01_003 --max-rss 90

# 4. Concatenate all per-shot clips into the final film (storyboard order)
xgen project assemble
```

## Stage 1 — render stills

`render` with `--stills-only` produces one still per shot and records it in the
lockfile. By default it renders only `planned`/`stale`/`error` shots; `--all` or
`--force` renders everything; `--shot <id>` (repeatable) targets specific shots.

```bash
xgen project render --stills-only --json          # all due shots
xgen project render --stills-only --shot s01_001  # one shot
xgen project render --stills-only --preview       # fast low-res proofing pass
xgen project render --stills-only --dry-run       # resolve without loading models
```

## Stage 2 — tween preview (cheap)

`tween` forces a CPU-cheap motion method and assumes stills exist. Use it to
judge pacing before spending Wan budget. Method must be `kenburns` or
`interpolate` (Wan is rejected here — it belongs to `render --video`).

```bash
xgen project tween --all                       # default method kenburns
xgen project tween --all --method interpolate
xgen project tween --shot s01_001 --shot s01_002
xgen project tween --all --force               # ignore the clip cache
```

## Stage 3 — generative video (expensive)

`render --video` renders stills (if needed) then the video clip for each shot,
using the shot's `motion.method`. Promote only hero shots to `wan`.

```bash
xgen project render --video --shot s01_003 --max-rss 90
xgen project render --video --all --max-rss 90              # safe 480x272 default
xgen project render --video --shot s01_003 --tiling --max-rss 90  # high-res Wan
```

`render --video` accepts `--tiling/--no-tiling`, `--no-compile/--compile`
(default compile on), and `--motion <none|kenburns|interpolate|wan>` to override
the manifest motion method for the selected shots.

## Stage 4 — assemble

`assemble` collects every shot's clip in **storyboard order**, writes an ffmpeg
concat list, runs `ffmpeg -c copy`, and records the film artifact in the lockfile.
It is a pure concat — re-assembling after a single clip change is cheap and never
re-renders stills.

```bash
xgen project assemble              # produces the final MP4
xgen project assemble --dry-run    # plan the concat without running ffmpeg
xgen project assemble --json       # {film_path, num_clips, elapsed_s}
```

Every shot must have a rendered clip first. A missing clip raises `E_CLIP_MISSING`
(exit 5) — run `render --video` for the gap, then re-assemble.

## Gating checklist

```bash
xgen project status --json   # confirm shots are stills-ready / video-ready
```

1. All stills `stills-ready`? → run tween, review pacing.
2. Hero shots promoted to `wan` and rendered `video-ready`?
3. All shots have clips? → `assemble`.

## Source-verified commands

- `render --stills-only` / `--video/--no-video` — `src/xgen/project/cli.py` lines 2254–2261
- `render --shot` / `--all` / `--force` / `--preview` / `--dry-run` — `src/xgen/project/cli.py` lines 2244–2291
- `render --motion` override — `src/xgen/project/cli.py` lines 2262–2268
- `tween --all` / `--method kenburns|interpolate` (wan rejected) — `src/xgen/project/cli.py` lines 2587–2638
- `assemble` ffmpeg concat in storyboard order — `src/xgen/project/cli.py` lines 2705–2744
- `assemble --dry-run` / `--json` and `E_CLIP_MISSING` on missing clip — `src/xgen/project/cli.py` lines 2711–2763
