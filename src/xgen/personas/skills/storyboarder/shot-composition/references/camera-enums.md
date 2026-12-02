# Camera Enum Reference

## CameraSize (--camera-size)

Source: `src/xgen/project/schema.py` (CameraSize enum)

| CLI value | Meaning |
|---|---|
| `EWS` | Extreme Wide Shot |
| `WS` | Wide Shot |
| `LS` | Long Shot |
| `MLS` | Medium Long Shot |
| `MS` | Medium Shot |
| `MCU` | Medium Close-Up |
| `CU` | Close-Up |
| `ECU` | Extreme Close-Up |

## CameraAngle (--camera-angle)

Source: `src/xgen/project/schema.py` (CameraAngle enum)

| CLI value | Meaning |
|---|---|
| `eye_level` | Neutral — camera at subject eye level |
| `low` | Low angle — camera below eye level; subject looms large |
| `high` | High angle — camera above eye level; subject appears small |
| `dutch` | Dutch tilt — camera tilted diagonally |
| `birds_eye` | Overhead — camera directly above |
| `worms_eye` | From below — camera at ground level |
| `ots` | Over-the-shoulder — camera behind and above one character |

## CameraLens (--camera-lens)

Source: `src/xgen/project/schema.py` (CameraLens enum)

| CLI value | Focal range | Use |
|---|---|---|
| `ultrawide` | 10–20 mm | Vast environments, dramatic distortion |
| `wide` | 20–35 mm | Environmental portraiture |
| `normal` | 40–60 mm | Natural, unobtrusive framing |
| `short_tele` | 70–100 mm | Flattering portraits, slight compression |
| `telephoto` | 135 mm+ | Strong background compression |

For precise focal length, use `focal_mm: <int>` in the manifest YAML:
```yaml
camera:
  focal_mm: 85
```

## CameraMoveType (--camera-move)

Source: `src/xgen/project/schema.py` (CameraMoveType enum)

| CLI value | Description |
|---|---|
| `static` | No camera movement |
| `push_in` | Dolly/zoom toward subject (approaching) |
| `pull_out` | Dolly/zoom away from subject (retreating) |
| `pan` | Horizontal rotation around vertical axis |
| `tilt` | Vertical rotation around horizontal axis |
| `dolly` | Tracking parallel to subject motion |
| `truck` | Lateral sideways camera movement |
| `track` | Follow shot — camera follows subject |
| `pedestal` | Vertical camera lift or lower |
| `zoom` | Optical zoom (no physical movement) |
| `crane` | Vertical crane movement |
| `jib` | Jib arm pivot |
| `orbit` | Camera circles around subject |
| `arc` | Partial orbit — semi-circular |
| `handheld` | Simulated handheld shake |
| `steadicam` | Smooth stabilised walk |

## MotionMethod (--motion-method)

Source: `src/xgen/project/schema.py` (MotionMethod enum)

| CLI value | Generation path | Cost |
|---|---|---|
| `none` | Still image only | ~0s |
| `kenburns` | ffmpeg Ken Burns zoom/pan | ~2s |
| `interpolate` | ffmpeg minterpolate | ~2s |
| `wan` | Wan I2V model (14B) | ~12 min/shot |

## manifest YAML camera block

```yaml
storyboard:
  - id: s01_001
    scene: s01
    camera:
      size: MCU          # CameraSize value
      angle: low         # CameraAngle value
      lens: short_tele   # CameraLens value (or use focal_mm: 85)
      focal_mm: 85       # exact mm; takes precedence over lens enum
      move:
        type: push_in    # CameraMoveType value
      notes: "slow push-in over 3 seconds"
    motion:
      method: kenburns   # MotionMethod value
```
