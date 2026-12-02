---
name: Camera Language
description: >
  Specify a shot's camera with the structured CameraSpec — size, angle, lens,
  composition, and move — via storyboard add flags or the manifest camera:
  block. Lists every valid enum value and how to set focal_mm.
---

# Camera Language

## When to use

Whenever a shot needs deliberate framing. The structured `CameraSpec` replaces
free-text camera notes with typed, agent-friendly fields that map deterministically
to prompt fragments and motion transforms. Set it at `storyboard add` time with
`--camera-*` flags, or edit the `camera:` block in `xgen-project.yaml` directly.

## The CameraSpec fields

A shot's `camera:` is a `CameraSpec` object with these fields (all optional;
defaults shown):

| Field | Type | Default | Set via flag |
|---|---|---|---|
| `size` | CameraSize | `MS` | `--camera-size` |
| `angle` | CameraAngle | `eye_level` | `--camera-angle` |
| `composition` | CameraComposition | `rule_of_thirds` | `--camera-composition` |
| `lens` | CameraLens | (none) | `--camera-lens` |
| `move` | CameraMove | (none) | `--camera-move` |
| `notes` | str | `""` | `--camera-notes` |
| `dutch_deg` | float | `0.0` | manifest only |
| `headroom` | str | `"normal"` | manifest only |
| `lead_room` | str | `"none"` | manifest only |
| `focal_mm` | int | (none) | manifest only |
| `dof` | str | (none) | manifest only |
| `bokeh` | bool | `False` | manifest only |

Only `size`, `angle`, `composition`, `lens`, `move`, and `notes` have CLI flags.
The rest (`dutch_deg`, `headroom`, `lead_room`, `focal_mm`, `dof`, `bokeh`) are
manifest-only — edit the YAML to set them.

## Enum values (exact)

### `--camera-size` (CameraSize)

`EWS` `WS` `LS` `MLS` `MS` `MCU` `CU` `ECU`
(extreme wide → extreme close-up; default `MS`)

### `--camera-angle` (CameraAngle)

`eye_level` `low` `high` `dutch` `birds_eye` `worms_eye` `ots`
(default `eye_level`; for `dutch`, set roll magnitude with `dutch_deg` in the manifest)

### `--camera-lens` (CameraLens)

`ultrawide` (~16mm) `wide` (~24–35mm) `normal` (~50mm)
`short_tele` (~85mm) `telephoto` (~135mm+)

### `--camera-composition` (CameraComposition)

`rule_of_thirds` `centered` `golden` `frame_in_frame` `leading_lines`

### `--camera-move` (CameraMoveType)

`static` `pan` `tilt` `dolly` `push_in` `pull_out` `truck` `track`
`pedestal` `zoom` `crane` `jib` `orbit` `arc` `handheld` `steadicam`

## Setting a camera via storyboard add

```bash
xgen project storyboard add \
  --id s01_004 \
  --scene s01 \
  --character ada \
  --action "Ada turns to face the camera as the lights flicker" \
  --camera-size MCU \
  --camera-angle low \
  --camera-lens short_tele \
  --camera-composition rule_of_thirds \
  --camera-move push_in \
  --camera-notes "slow 3-second creep" \
  --motion-method kenburns
```

Any structured `--camera-*` flag triggers a CameraSpec; unset fields fall back to
the schema defaults. The free-text `--camera "..."` flag is the legacy form and is
ignored when any structured flag is present (structured takes precedence).

## Setting focal_mm and other manifest-only fields

`focal_mm` (exact lens length) has no CLI flag — set it in the YAML. It coexists
with the `lens` family enum:

```yaml
storyboard:
  - id: s01_004
    scene: s01
    camera:
      size: MCU
      angle: low
      lens: short_tele     # CameraLens family
      focal_mm: 85         # exact mm
      dutch_deg: 12.0      # only meaningful when angle: dutch
      headroom: tight      # tight | normal | loose
      lead_room: left      # none | left | right | up | down
      dof: shallow         # shallow | deep
      bokeh: true          # bokeh=true forces dof=shallow
      move:
        type: orbit        # CameraMoveType value
        direction: left    # left|right|in|out|up|down (free text)
        magnitude: 0.5     # 0..1, or small|medium|large
        speed: slow        # slow | medium | fast
```

Note: `bokeh: true` auto-sets `dof: shallow` (a contradictory `dof: deep` is
overridden). `move` may be a single object or a list of moves.

## Move shorthands

`CameraMove.magnitude` accepts the strings `small` (→0.25), `medium` (→0.5), or
`large` (→0.85), or a raw float in `0..1`. `speed` is one of `slow` / `medium`
(default) / `fast`.

## Source-verified commands

- `CameraSize` enum values — `src/xgen/project/schema.py` lines 41–48
- `CameraAngle` enum values — `src/xgen/project/schema.py` lines 60–66
- `CameraLens` enum values — `src/xgen/project/schema.py` lines 94–98
- `CameraMoveType` enum values — `src/xgen/project/schema.py` lines 110–125
- `CameraComposition` enum values — `src/xgen/project/schema.py` lines 78–82
- `CameraSpec` fields (size/angle/lens/focal_mm/dof/bokeh/move/notes) — `src/xgen/project/schema.py` lines 234–247
- `bokeh` implies `dof=shallow` — `src/xgen/project/schema.py` lines 249–260
- `--camera-size/-angle/-move/-composition/-lens/-notes` flags — `src/xgen/project/cli.py` lines 1568–1609
