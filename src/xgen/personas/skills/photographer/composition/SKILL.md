---
name: Composition
description: >
  Compositional rule vocabulary mapped to the --composition flag. Covers all five
  CameraComposition enum values (rule_of_thirds, centered, golden, frame_in_frame,
  leading_lines) with canonical prompt phrases and combination recipes.
---

# Composition

## When to use

When the position and flow of the subject within the frame matter — balanced
symmetry, dynamic thirds, classical golden ratio, layered depth, or guided
eye movement. Use `--composition` to enforce a consistent compositional rule
without writing framing instructions freehand.

## Core technique

**Flag:** `--composition <VALUE>`

Each value maps to a canonical phrase merged into the prompt. Combine with
`--shot-size`, `--camera-angle`, and `--aperture` for full framing control.

### CameraComposition vocabulary table

| CLI value | Prompt phrase injected | Mood / effect | Combine with |
|---|---|---|---|
| `rule_of_thirds` | `rule-of-thirds framing` | Dynamic, natural tension | `--shot-size MS` |
| `centered` | `centered, symmetrical framing` | Bold, authoritative, calm | `--shot-size CU` or `--shot-size WS` |
| `golden` | `golden-ratio composition` | Harmonious, classical beauty | `--shot-size MCU` |
| `frame_in_frame` | `frame-within-frame composition` | Depth, context, voyeuristic | `--shot-size WS` |
| `leading_lines` | `leading-lines composition` | Movement, direction, depth | `--shot-size EWS` or `--shot-size LS` |

## Quick examples

```bash
# Rule of thirds — dynamic street portrait
xflux image "woman in a crowd, looking away, ambient city lights" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size MS \
  --composition rule_of_thirds \
  --natural-light blue_hour \
  --width 1152 --height 1536 \
  --seed 42

# Centered symmetry — architectural facade
xflux image "Baroque cathedral entrance, stone columns, grand doorway" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --composition centered \
  --shot-size WS \
  --natural-light overcast \
  --width 1920 --height 1280 \
  --seed 7

# Golden ratio — intimate portrait, classical feel
xflux image "elderly musician with a violin, quiet room, afternoon light" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size MCU \
  --composition golden \
  --aperture f_2_8 \
  --natural-light window_soft \
  --width 1152 --height 1536 \
  --seed 55

# Frame in frame — depth and context
xflux image "chef plating food, viewed through a pass-through window, restaurant" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --shot-size WS \
  --composition frame_in_frame \
  --natural-light harsh_midday \
  --width 1536 --height 1024

# Leading lines — draw the eye through the frame
xflux image "empty highway stretching to desert horizon, sunrise" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size EWS \
  --composition leading_lines \
  --natural-light golden_hour_frontfill \
  --color-grade warm \
  --width 1920 --height 1080 \
  --seed 33
```

## Equivalent prompt-text approach

| Instead of `--composition` | Add to prompt |
|---|---|
| `--composition rule_of_thirds` | `"...rule-of-thirds framing, subject off-centre..."` |
| `--composition centered` | `"...centered, symmetrical framing, subject in the middle..."` |
| `--composition leading_lines` | `"...leading-lines composition, road draws the eye to horizon..."` |

The structured flag produces a deterministic phrase in a consistent position
within the assembled prompt.

## Stacking with other framing flags

| Effect | Combination |
|---|---|
| Classic portrait, soft focus | `--shot-size MCU --composition golden --aperture f_2` |
| Dramatic environment | `--shot-size EWS --composition leading_lines --natural-light golden_hour_backlight` |
| Intimate detail | `--shot-size ECU --composition centered --depth-of-field shallow` |
| Documentary layering | `--shot-size MS --composition frame_in_frame --natural-light window_soft` |

## Source-verified commands

- `--composition` — `src/xgen/cli.py` (image command; values: `rule_of_thirds centered golden frame_in_frame leading_lines`)
- `--shot-size` — `src/xgen/cli.py` (image command)
- `--camera-angle` — `src/xgen/cli.py` (image command; values: `eye_level low high dutch birds_eye worms_eye ots`)
- `--aperture` — `src/xgen/cli.py` (image command)
- Enum definition: `src/xgen/controls/_enums.py` class `CameraComposition`
