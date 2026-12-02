# Manifest Reference (`xgen-project.yaml`)

The manifest is a YAML file that is the single source of truth for a narrative
pipeline project. It is always named `xgen-project.yaml` and sits at the project
root. Every field except `version`, `project.name`, and `storyboard` is optional.

## Top-level structure

```yaml
version: 1                # required; only 1 is supported

project:
  name: "my-film"         # required; human label for the project
  description: ""         # optional
  defaults:
    model: "zimage-turbo"
    edit_model: "qwen-edit"
    width: 1152
    height: 1536
    seed_base: 1000
    seed_step: 100
    video:
      backend: "mflux"    # "mflux" or "wan"
      frames: 16
      fps: 12

characters:               # list; may be empty
  - id: hero              # required; unique across characters
    name: "Ada"
    description: "30s scientist with short dark hair"
    refs:                 # list of paths relative to project root
      - refs/ada-01.jpg
      - refs/ada-02.jpg
    ref_strength: 0.75    # 0.0–1.0; how strongly ref images anchor appearance
    model: null           # overrides project.defaults.model for this character
    seed: null            # pins the character's own seed
    style_tokens: ""      # extra tokens appended to every prompt
    prompt_template: null # str.format-style template (see Prompt templates below)

scenes:                   # list; may be empty
  - id: lab
    setting: "underground laboratory, concrete walls"
    lighting: "cold blue fluorescent overhead"
    composition: "medium shot, rule of thirds"
    style: "cinematic, high contrast, 35mm grain"
    style_ref: null       # path to a style-anchor image

storyboard:               # list of shots in order
  - id: s01               # required; unique across shots
    scene: lab            # required; must match a scene id
    characters:           # list of character ids
      - hero
    action: "Ada examines a glowing specimen"
    camera: "low angle, slow push in"
    pose: null            # optional character pose description
    frames: null          # overrides default video frames
    duration_s: null      # informational only (seconds)
    continuity_from: null # id of a prior shot whose still seeds this one
    overrides:
      model: null
      width: null
      height: null
      seed: null
      video:
        backend: null
        frames: null
        fps: null
```

## Fields in detail

### `version`

Only `1` is accepted. Future schema versions will require a migration tool.

### `project.defaults`

All defaults are optional; built-in fallbacks apply if absent.

| Field | Built-in default | Notes |
|---|---|---|
| `model` | `"zimage-turbo"` | Still image model CLI name |
| `edit_model` | `"qwen-edit"` | Edit model for continuity (`--continuity-from`) |
| `width` | `1152` | Must be even |
| `height` | `1536` | Must be even |
| `seed_base` | `1000` | Shot 0 seed = `seed_base + 0 * seed_step` |
| `seed_step` | `100` | Increment between consecutive shots |
| `video.backend` | `"mflux"` | `"mflux"` or `"wan"` |
| `video.frames` | `16` | Wan: must be `4n+1`; mflux: any positive int |
| `video.fps` | `12` | Output MP4 frame rate (mflux only; wan is fixed at 16 fps) |

### `character`

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Stable; used in shot `characters` lists and filenames |
| `name` | string | no | Human display name |
| `description` | string | no | Appearance description inserted in prompt |
| `refs` | list[path] | no | Relative paths; validated by `project validate` |
| `ref_strength` | float 0–1 | no | Passed to the edit model; default 0.75 |
| `model` | string | no | Overrides `project.defaults.model` for this character's shots |
| `seed` | int | no | Overrides computed seed |
| `style_tokens` | string | no | Appended to resolved prompt |
| `prompt_template` | string | no | str.format-style template; see Prompt templates below |

### `scene`

| Field | Type | Notes |
|---|---|---|
| `id` | string | Stable; referenced in shots |
| `setting` | string | Location / time description |
| `lighting` | string | Lighting setup |
| `composition` | string | Framing notes |
| `style` | string | Visual style tokens |
| `style_ref` | path | Optional style-anchor image |

### `shot`

| Field | Type | Notes |
|---|---|---|
| `id` | string | Stable; used in lockfile, output paths, `--after` ordering |
| `scene` | string | Must match a scene `id` |
| `characters` | list[string] | Each must match a character `id` |
| `action` | string | What happens in the shot (verb phrase) |
| `camera` | string | Camera move / angle |
| `pose` | string | Character pose notes |
| `frames` | int | Shot-level frame count (overrides via `overrides.video.frames`) |
| `duration_s` | float | Informational only |
| `continuity_from` | string | Shot id whose rendered still is used as img2img seed |
| `overrides` | object | Per-shot overrides (see below) |

### `shot.overrides`

Any field present in `overrides` wins over character / scene / project defaults.

```yaml
overrides:
  model: "ideogram"   # still model
  width: 1024
  height: 1024
  seed: 999
  video:
    backend: "wan"
    frames: 81        # must be 4n+1 for wan
    fps: 24           # informational for wan (wan outputs 16fps natively)
```

### `shot.motion`

Selects the per-shot motion-synthesis tier. Cost class is reported by
`xgen project plan` (`tween_cheap` vs `wan_expensive`).

```yaml
motion:
  method: interpolate   # none | kenburns | interpolate | wan
```

| `method` | Backend | Notes |
|---|---|---|
| `none` | — | Still only / T2V keyframes; no camera motion |
| `kenburns` | ffmpeg `zoompan` | 2.5-D push/pan over a single still, no model |
| `interpolate` | ffmpeg `minterpolate` (`mi_mode=mci`) | Tween between a start still and a second (end) still; no model, no GPU |
| `wan` | Wan I2V (generative) | Highest fidelity motion; GPU-expensive |

**`interpolate` details** — produces a tween clip between two stills:
`keyframes.start` is the base shot still, and `keyframes.end` describes a second
still that is rendered inline (with seed `+1`) and cached in the lockfile
(`end_still`). The two stills are motion-compensated by ffmpeg `minterpolate`.
Best for small A→B framing shifts; large changes produce ghosting/artefacts.
`keyframes.end` is **required** when `method: interpolate` (otherwise the clip
render fails with `E_STILL_MISSING`).

### `shot.keyframes`

Optional start/end development for a shot. Each keyframe is an override bag
(`pose`, `action`, `camera`) applied to that end of the shot.

```yaml
keyframes:
  start:
    pose: "standing, looking left"
  end:                       # required for motion.method: interpolate
    pose: "standing, looking right"
```

- `keyframes.start` — overrides for the opening frame.
- `keyframes.end` — overrides for the closing frame (required for `interpolate`).

### The `tween` command

`xgen project tween` is a focused entry-point for the cheap motion tiers. It
assumes stills are already rendered and forces `motion_method` to the chosen
tween method, then renders clips only (no still pass):

```bash
xgen project tween --all --method kenburns
xgen project tween --shot s01 --method interpolate
xgen project tween --all --method interpolate --dry-run --json
```

The same override is available inline on render via `--motion`:
`xgen project render --video --motion interpolate`.

## Prompt templates

When a character has a `prompt_template`, it replaces the built-in default
template for shots that include that character.  Templates use Python
`str.format`-style `{variable}` placeholders — NOT Jinja syntax.

Default template:
```
{scene_setting}, {scene_lighting}. {character_names}: {action}. {camera}, {pose}. {scene_style}, {style}
```

Available variables:

| Variable | Value |
|---|---|
| `{scene_setting}` | scene.setting |
| `{scene_lighting}` | scene.lighting |
| `{scene_composition}` | scene.composition |
| `{scene_style}` | scene.style |
| `{character_names}` | comma-joined character names |
| `{action}` | shot.action |
| `{camera}` | shot.camera |
| `{pose}` | shot.pose (or empty string) |
| `{style}` | character.style_tokens (first character's) |

Missing variables are replaced with an empty string (no error).

## Seed derivation

```
effective_seed(shot_index) = seed_base + shot_index * seed_step
```

`shot_index` is the zero-based position in the `storyboard` list.  
A shot with `overrides.seed` set uses that value directly.

Example with `seed_base: 1000, seed_step: 100`:
- Shot 0 → seed 1000
- Shot 1 → seed 1100
- Shot 2 → seed 1200
- Shot 3 with `overrides.seed: 999` → seed 999

## Minimal working manifest

```yaml
version: 1

project:
  name: "hello-world"
  defaults:
    model: zimage-turbo
    width: 512
    height: 512

characters: []
scenes:
  - id: ext-day
    setting: "sunlit meadow"

storyboard:
  - id: s01
    scene: ext-day
    action: "a lone traveller walks toward the horizon"
    camera: "wide shot, static"
```

Run `uv run xgen project validate` to confirm it parses cleanly, then
`uv run xgen project plan --json` to preview resolved seeds and hashes.
