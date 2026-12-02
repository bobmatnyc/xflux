---
name: Shot Composition
description: >
  Add shots to the storyboard with full structured camera language using
  xgen project storyboard add. Covers camera size, angle, lens, move, and
  motion method flags with all valid enum values.
---

# Shot Composition

## When to use

Every shot in the storyboard is defined via `storyboard add`. This skill
covers the complete flag set, camera language enums, and ordering control.

## Core command

```bash
xgen project storyboard add \
  --id s01_001 \
  --scene s01 \
  --action "Ada walks into frame from the left, pulls up her hood" \
  --character ada \
  --character ada@winter_coat \
  --camera-size MCU \
  --camera-angle low \
  --camera-lens short_tele \
  --camera-move push_in \
  --motion-method kenburns \
  --frames 81 \
  --model dev \
  --width 1920 \
  --height 816
```

## Camera language reference

### Shot size (--camera-size)

| Value | Name | Frame content |
|---|---|---|
| `EWS` | Extreme Wide Shot | Vast environment; figure tiny |
| `WS` | Wide Shot | Full body; environment prominent |
| `LS` | Long Shot | Full body; environment secondary |
| `MLS` | Medium Long Shot | Knees to head |
| `MS` | Medium Shot | Waist to head |
| `MCU` | Medium Close-Up | Chest to head |
| `CU` | Close-Up | Face only |
| `ECU` | Extreme Close-Up | Feature detail (eye, hand) |

### Camera angle (--camera-angle)

| Value | Effect |
|---|---|
| `eye_level` | Neutral — audience equal to subject |
| `low` | Heroic or threatening — subject appears larger |
| `high` | Vulnerable or surveilled |
| `dutch` | Tilted frame — unease or dynamic tension |
| `birds_eye` | Overhead — map-like or omniscient |
| `worms_eye` | From below — extreme power or scale |
| `ots` | Over-the-shoulder — dialogue or reaction |

### Lens (--camera-lens or focal_mm in manifest)

| Value | Focal equiv. | Character |
|---|---|---|
| `ultrawide` | 10–20 mm | Dramatic distortion |
| `wide` | 20–35 mm | Environmental context |
| `normal` | 40–60 mm | Natural perspective |
| `short_tele` | 70–100 mm | Flattering portraiture |
| `telephoto` | 135 mm+ | Compressed background |

For exact mm in the manifest YAML use `focal_mm: 85` instead of `lens:`.

### Camera move (--camera-move)

| Value | Effect |
|---|---|
| `static` | No camera movement |
| `push_in` | Camera moves toward subject |
| `pull_out` | Camera retreats from subject |
| `pan` | Horizontal sweep |
| `tilt` | Vertical sweep |
| `orbit` | Circles the subject |
| `dolly` | Track along with subject |
| `truck` | Lateral tracking |

### Motion method (--motion-method)

| Value | Cost | Notes |
|---|---|---|
| `none` | free | Still frame only |
| `kenburns` | ~2s | Ken Burns zoom/pan ffmpeg tween |
| `interpolate` | ~2s | ffmpeg minterpolate frame blend |
| `wan` | ~12 min | Wan I2V full video generation |

## Minimal shots

```bash
# Establishing wide shot (EWS), static, no motion
xgen project storyboard add \
  --id s01_001 \
  --scene s01 \
  --action "Establishing shot: rain-soaked alley at night" \
  --camera-size EWS --camera-angle eye_level --camera-move static \
  --motion-method none

# Close-up reaction shot with ken burns tween preview
xgen project storyboard add \
  --id s01_002 \
  --scene s01 \
  --character ada \
  --action "Ada stares at her reflection in a puddle" \
  --camera-size CU --camera-angle low --camera-move static \
  --motion-method kenburns

# Hero shot: Wan I2V full video
xgen project storyboard add \
  --id s01_003 \
  --scene s01 \
  --character ada \
  --action "Ada runs through rain, slow motion" \
  --camera-size MS --camera-angle eye_level --camera-move dolly \
  --motion-method wan \
  --frames 81 \
  --backend wan
```

## Ordering control

By default shots are appended. Use `--after <shot_id>` to insert:

```bash
xgen project storyboard add --id s01_002b \
  --scene s01 --action "insert after s01_002" \
  --camera-size CU --motion-method none \
  --after s01_002
```

## References

- [Camera language enums](references/camera-enums.md)

## Source-verified commands

- `xgen project storyboard add --id --scene --action` — `src/xgen/project/cli.py` line 1549
- `--character` (repeatable) — `src/xgen/project/cli.py` line 1553
- `--camera-size` enum values — `src/xgen/project/schema.py` (CameraSize)
- `--camera-angle` enum values — `src/xgen/project/schema.py` (CameraAngle)
- `--camera-lens` enum values — `src/xgen/project/schema.py` (CameraLens)
- `--camera-move` enum values — `src/xgen/project/schema.py` (CameraMoveType)
- `--motion-method` enum values — `src/xgen/project/schema.py` (MotionMethod)
- `--after <shot_id>` — `src/xgen/project/cli.py` line 1654
