---
name: Preset and Theme Integration
description: >
  Clarifies that --preset and --theme are xgen image concepts and do NOT exist
  on the xgen project pipeline. Shows how to apply look settings in a project:
  via manifest ProjectDefaults and per-shot ShotOverrides fields.
---

# Preset and Theme Integration

## When to use

Read this before reaching for `--preset` or `--theme` inside the project
pipeline. They are not there. This skill explains the boundary and shows the
correct way to bake a look into a storyboard.

## The hard rule

`--preset` and `--theme` are flags on the one-off `xgen image` command. **The
`xgen project` pipeline has no `--preset` and no `--theme` flag on any command**,
including `render`. A grep of the entire project CLI returns zero matches for
either word. There is also no `preset` or `theme` field anywhere in the manifest
schema.

```bash
# Works — one-off image with a preset and theme:
xflux image "a neon alley" --preset storyboard-cinematic --theme example-noir

# Does NOT exist — these flags are silently absent on the project pipeline:
#   xgen project render --preset storyboard-cinematic   # NO SUCH FLAG
#   xgen project render --theme example-noir            # NO SUCH FLAG
```

## How looks ARE applied in the pipeline

The project pipeline gets its look from the **manifest**, via two layers of the
inheritance chain.

### Project-wide: `project.defaults` (ProjectDefaults)

These are the only fields the defaults block accepts:

`model`, `edit_model`, `width`, `height`, `seed_base`, `seed_step`, `video`,
`output`, `preview`.

```yaml
project:
  name: my-short-film
  defaults:
    model: dev          # t2i model for all stills
    edit_model: qwen-edit
    width: 1920
    height: 816         # 2.35:1 anamorphic
    seed_base: 1000
    seed_step: 100
    video:
      backend: mflux
      frames: 16
      fps: 12
```

### Per-shot: `overrides` (ShotOverrides)

A shot may deviate with these fields only:

`model`, `width`, `height`, `seed`, `video`.

```yaml
storyboard:
  - id: s01_003
    scene: s01
    overrides:
      model: zimage-turbo   # cheaper model for this draft shot
      width: 1280
      height: 720
      seed: 4242
```

Per-shot overrides win over project defaults (highest priority in the chain).

## Translating a preset into the manifest

To reuse the *intent* of an `xgen image` preset (e.g. `storyboard-cinematic`:
`dev`, 1920×816) inside a project, **copy its numeric values** into the manifest.
There is no automatic import:

```yaml
# "storyboard-cinematic" look, expressed as manifest defaults
project:
  defaults:
    model: dev
    width: 1920
    height: 816
```

Style that a theme would contribute (prompt fragments, scene mood) belongs in the
manifest's per-scene and per-character text fields — `scene.style`,
`scene.lighting`, `character.style_tokens`, and the shot `action` / camera
`notes` — not in a preset flag.

## Quick reference

| Concept | Where it lives | Applies to |
|---|---|---|
| `--preset` | `xgen image` flag | one-off images only |
| `--theme` | `xgen image` flag | one-off images only |
| `ProjectDefaults` | `project.defaults` in manifest | all shots |
| `ShotOverrides` | `shot.overrides` in manifest | one shot |
| style/mood text | `scene.*`, `character.style_tokens`, shot `action` | per scene/character/shot |

## Source-verified facts

- Zero `preset`/`theme` references in the project CLI — `grep -n "preset\|theme" src/xgen/project/cli.py` returns nothing
- `ProjectDefaults` fields (model, edit_model, width, height, seed_base, seed_step, video, output, preview) — `src/xgen/project/schema.py` lines 460–468
- `ShotOverrides` fields (model, width, height, seed, video) — `src/xgen/project/schema.py` lines 557–561
- `--preset` / `--theme` exist on `xgen image`, not the project pipeline — `src/xgen/cli.py` (image command)
