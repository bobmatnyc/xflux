---
name: Shot Size
description: >
  Camera shot size vocabulary mapped to the --shot-size flag. Covers all eight
  CameraSize enum values (EWS through ECU), their canonical prompt phrases, and
  when to combine with --aperture and --composition for compositional control.
---

# Shot Size

## When to use

Any time framing distance matters — establishing the environment (EWS), showing
a full body (WS/LS), framing at waist or knee (MLS/MS), or isolating expression
(MCU/CU/ECU). Use `--shot-size` instead of writing framing language freehand to
get deterministic, consistent results.

## Core technique

**Flag:** `--shot-size <VALUE>`

Each value maps to a canonical prompt phrase injected before generation. Combine
with `--aperture` for depth-of-field control and `--composition` for framing rules.

### CameraSize vocabulary table

| CLI value | Prompt phrase injected | Typical subject | Combine with |
|---|---|---|---|
| `EWS` | `extreme wide establishing shot` | Landscape, cityscape, setting context | `--natural-light golden_hour_backlight` |
| `WS` | `wide shot` | Subject visible head to toe with context | `--composition rule_of_thirds` |
| `LS` | `long shot` | Subject at distance, full body readable | `--composition leading_lines` |
| `MLS` | `medium long shot` | Thighs up ("cowboy shot") | `--aperture f_4` |
| `MS` | `medium shot` | Waist up, conversational | `--aperture f_2_8` |
| `MCU` | `medium close-up` | Chest up, face prominent | `--aperture f_2` |
| `CU` | `close-up` | Face fills frame, expression dominant | `--aperture f_1_4` |
| `ECU` | `extreme close-up` | Eyes, hands, detail isolated | `--aperture f_1_4 --depth-of-field shallow` |

## Quick examples

```bash
# Establishing wide — set the scene before cutting in
xflux image "abandoned train station, misty morning, empty platforms" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size EWS \
  --natural-light overcast \
  --width 1920 --height 1080

# Medium shot — conversational interview framing
xflux image "scientist at a lab bench, looking at a flask, focused expression" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --shot-size MS \
  --aperture f_4 \
  --composition rule_of_thirds \
  --width 1152 --height 1536 \
  --seed 42

# Close-up portrait — face fills frame, shallow DOF
xflux image "woman, direct gaze, dramatic studio light, catching tears" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --shot-size CU \
  --aperture f_1_4 \
  --lighting-style rembrandt \
  --width 1152 --height 1536 \
  --seed 100

# Extreme close-up — isolate a detail
xflux image "aged hand resting on a wooden table, wedding ring, wrinkles" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --shot-size ECU \
  --aperture f_1_4 \
  --depth-of-field shallow \
  --width 1152 --height 1024

# Cowboy / medium-long shot — western framing
xflux image "ranger in a dusty valley, boots and holster visible, mid afternoon" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size MLS \
  --natural-light harsh_midday \
  --color-grade teal_orange \
  --seed 77
```

## Equivalent prompt-text approach

If you prefer not to use the flag, add the phrase directly to the prompt:

| Instead of `--shot-size` | Add to prompt |
|---|---|
| `--shot-size CU` | `"...close-up, face fills frame..."` |
| `--shot-size WS` | `"...wide shot, full environment visible..."` |
| `--shot-size EWS` | `"...extreme wide establishing shot, vast scale..."` |

The structured flag is preferred because it produces a deterministic phrase
and avoids prompt bloat.

## Stacking with --shot-size

| Effect | Flag combination |
|---|---|
| Tight portrait, shallow focus | `--shot-size CU --aperture f_1_4` |
| Mid-shot with context | `--shot-size MS --composition rule_of_thirds` |
| Dramatic establishing | `--shot-size EWS --natural-light golden_hour_backlight` |
| Intimate detail | `--shot-size ECU --depth-of-field shallow --bokeh` |

## Source-verified commands

- `--shot-size` — `src/xgen/cli.py` (image command; values: `EWS WS LS MLS MS MCU CU ECU`)
- `--aperture` — `src/xgen/cli.py` (image command; values: `f_1_4 f_2 f_2_8 f_4 f_5_6 f_8 f_11 f_16 f_22`)
- `--composition` — `src/xgen/cli.py` (image command; values: `rule_of_thirds centered golden frame_in_frame leading_lines`)
- `--depth-of-field` — `src/xgen/cli.py` (image command; values: `shallow deep`)
- `--bokeh` — `src/xgen/cli.py` (image command; boolean flag)
- `--natural-light` — `src/xgen/cli.py` (image command)
- `--lighting-style` — `src/xgen/cli.py` (image command)
- `--color-grade` — `src/xgen/cli.py` (image command)
- Enum definition: `src/xgen/controls/_enums.py` class `CameraSize`
