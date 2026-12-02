# Structured Visual Controls

xgen exposes a set of structured visual-style controls that let you specify
framing, lighting, tone, and illustration technique via named flags instead of
free-text prompt language. The controls are injected deterministically into the
prompt before generation — the free-text prompt still works unchanged when no
controls are set.

Controls are available via:
- **CLI** — `xflux image` flags (`--shot-size`, `--aperture`, etc.)
- **Python API** — `controls=GenerationControls(...)` keyword argument
- **REST API** — `"controls": { ... }` nested object in the request body

---

## CLI flags reference

All controls flags are optional. They can be combined freely with each other and
with other `xflux image` flags.

### Camera / framing

| Flag | Accepted values | Notes |
|---|---|---|
| `--shot-size` | `EWS WS LS MLS MS MCU CU ECU` | From extreme wide to extreme close-up |
| `--camera-angle` | `eye_level low high dutch birds_eye worms_eye ots` | Camera tilt and vantage |
| `--composition` | `rule_of_thirds centered golden frame_in_frame leading_lines` | Framing compositional rule |
| `--lens` | `ultrawide wide normal short_tele telephoto` | Focal-length family (~16 mm to ~135 mm+) |
| `--focal-length-mm` | integer 8–1200 | Exact focal length; overrides `--lens` family hint |
| `--aperture` | `f_1_4 f_2 f_2_8 f_4 f_5_6 f_8 f_11 f_16 f_22` | f-stop; controls depth of field |
| `--depth-of-field` | `shallow deep` | Coarse DOF intent |
| `--bokeh` / `--no-bokeh` | boolean | Request background bokeh blur |

**Shot size phrases** (injected verbatim into the prompt):

| Value | Phrase |
|---|---|
| `EWS` | `extreme wide establishing shot` |
| `WS` | `wide shot` |
| `LS` | `long shot` |
| `MLS` | `medium long shot` |
| `MS` | `medium shot` |
| `MCU` | `medium close-up` |
| `CU` | `close-up` |
| `ECU` | `extreme close-up` |

**Composition phrases**:

| Value | Phrase |
|---|---|
| `rule_of_thirds` | `rule-of-thirds framing` |
| `centered` | `centered, symmetrical framing` |
| `golden` | `golden-ratio composition` |
| `frame_in_frame` | `frame-within-frame composition` |
| `leading_lines` | `leading-lines composition` |

### Lighting / tone (photographer)

| Flag | Accepted values |
|---|---|
| `--lighting-style` | `three_point rembrandt butterfly split high_key low_key beauty_dish` |
| `--natural-light` | `golden_hour_backlight golden_hour_frontfill window_soft overcast harsh_midday blue_hour` |
| `--exposure-style` | `high_key low_key overexposed_film underexposed_noir high_contrast_editorial soft_matte hdr silhouette` |
| `--color-grade` | `teal_orange faded_matte cross_processed sepia black_and_white warm cool desaturated vibrant` |
| `--film-stock` | `kodak_portra_400 fujifilm_velvia kodak_tri_x ilford_hp5 kodachrome ektachrome` |
| `--color-palette` | free-form text (e.g. `"muted earth tones"` or `"#8B0000, #A0522D"`) |

**Lighting style phrases**:

| Value | Phrase |
|---|---|
| `three_point` | `three-point studio lighting, key light from camera-left, soft fill from right, rim light from behind` |
| `rembrandt` | `Rembrandt lighting, 45-degree key light, characteristic triangle shadow on cheek, deep shadow on opposite side` |
| `butterfly` | `butterfly lighting, key light directly above lens, symmetrical shadows under nose, classic Hollywood glamour` |
| `split` | `split lighting, hard key light from 90 degrees, half face in shadow, dramatic contrast` |
| `high_key` | `high-key studio lighting, bright even exposure, neutral grey background, minimal shadows, commercial product look` |
| `low_key` | `low-key studio, single hard key light, deep shadows, dark background, chiaroscuro` |
| `beauty_dish` | `beauty dish, direct frontal light, even warm illumination on face, subtle catch-lights` |

**Color grade phrases** (selected):

| Value | Phrase |
|---|---|
| `teal_orange` | `teal and orange color grade, filmic blockbuster grade` |
| `black_and_white` | `black and white, monochrome, classic greyscale` |
| `faded_matte` | `faded matte, lifted blacks, desaturated, soft tonal grade` |
| `warm` | `warm 3200K color grade, amber cast, golden tones` |
| `cool` | `cool 8000K, steel blue cast, cold tonal quality` |

### Illustration medium / rendering (illustrator)

| Flag | Accepted values |
|---|---|
| `--medium` | `watercolor oil ink gouache digital vector pastel charcoal` |
| `--rendering-style` | `painterly cel_shaded flat cross_hatched stippled line_art` |

**Medium phrases**:

| Value | Phrase |
|---|---|
| `watercolor` | `watercolour medium, loose washes, visible paper texture, soft wet-on-wet edges` |
| `oil` | `oil painting, thick impasto texture, visible brushstrokes, rich pigment` |
| `ink` | `ink illustration, bold outlines, fluid line work` |
| `gouache` | `gouache painting, opaque matte finish, flat bold colours` |
| `digital` | `digital illustration, clean crisp edges, smooth gradients` |
| `vector` | `vector illustration, geometric shapes, clean flat design` |
| `pastel` | `pastel drawing, soft chalky texture, blended colour` |
| `charcoal` | `charcoal drawing, textured smudged marks, tonal shading` |

**Rendering style phrases**:

| Value | Phrase |
|---|---|
| `painterly` | `painterly rendering, expressive brushwork, artistic texture` |
| `cel_shaded` | `cel shading, flat colour fills, bold outlines, anime style` |
| `flat` | `flat design, minimal shading, solid fills, clean graphic look` |
| `cross_hatched` | `cross-hatching, parallel line shading, pen-and-ink style` |
| `stippled` | `stippling, dot-pattern shading, pointillist texture` |
| `line_art` | `line art, clean outlines, minimal colour, graphic illustration` |

---

## CLI examples

```bash
# Portrait with structured camera + lighting controls
xflux image "woman at a cafe window, rain outside" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size MCU \
  --aperture f_1_4 \
  --focal-length-mm 85 \
  --lighting-style rembrandt \
  --color-grade teal_orange \
  --film-stock kodak_portra_400 \
  --width 1152 --height 1536 \
  --seed 42

# Wide establishing shot at golden hour
xflux image "desolate highway through the Mojave Desert" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size EWS \
  --composition leading_lines \
  --natural-light golden_hour_backlight \
  --exposure-style soft_matte \
  --width 1920 --height 1080

# Watercolour illustration
xflux image "botanical study of a lotus flower, detailed petals, soft background wash" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --medium watercolor \
  --rendering-style painterly \
  --color-palette "pink, ivory, sage green" \
  --preset illustrator-watercolor \
  --seed 7

# Ink editorial illustration
xflux image "Victorian street scene, gas lamps, cobblestones, fog" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --medium ink \
  --rendering-style cross_hatched \
  --color-grade black_and_white
```

---

## Python API usage

Import `GenerationControls` from `xgen.controls` and pass it as the `controls=`
argument to `xgen.generate_image()`.

```python
import xgen
from xgen.controls import (
    GenerationControls,
    CameraSize,
    Aperture,
    LightingStyle,
    ColorGrade,
    FilmStock,
    Medium,
    RenderingStyle,
)

# Photography example — structured controls on a portrait
result = xgen.generate_image(
    "woman at a cafe window, rain outside",
    model="dev",
    steps=25,
    controls=GenerationControls(
        shot_size=CameraSize.MCU,
        aperture=Aperture.f_1_4,
        focal_length_mm=85,
        lighting_style=LightingStyle.rembrandt,
        color_grade=ColorGrade.teal_orange,
        film_stock=FilmStock.kodak_portra_400,
    ),
    seed=42,
)
print(result.path)

# Illustration example — medium + rendering style
from xgen.controls import Medium, RenderingStyle

result = xgen.generate_image(
    "botanical study of a lotus flower, detailed petals",
    model="dev",
    steps=20,
    controls=GenerationControls(
        medium=Medium.watercolor,
        rendering_style=RenderingStyle.painterly,
        color_palette="pink, ivory, sage green",
    ),
    preset="illustrator-watercolor",
    seed=7,
)
print(result.path)

# Empty controls — same as passing controls=None
from xgen.controls import GenerationControls
assert GenerationControls().is_empty() is True
```

All `GenerationControls` fields are optional and default to `None`. Setting a field
to `None` is the same as not setting it — no phrase is injected for that field.

---

## REST API usage

The `POST /v1/generate` endpoint accepts an optional `controls` nested object.
The JSON field names match the `GenerationControls` Pydantic model fields exactly.

```bash
curl -s -X POST http://localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "woman at a cafe window, rain outside",
    "model": "dev",
    "steps": 25,
    "seed": 42,
    "controls": {
      "shot_size": "MCU",
      "aperture": "f_1_4",
      "focal_length_mm": 85,
      "lighting_style": "rembrandt",
      "color_grade": "teal_orange",
      "film_stock": "kodak_portra_400"
    }
  }'
```

Response (immediate, with `job_id` for polling):

```json
{
  "job_id": "job_abc123",
  "status": "queued"
}
```

Poll for completion:

```bash
curl -s http://localhost:8000/v1/jobs/job_abc123
```

```json
{
  "job_id": "job_abc123",
  "status": "done",
  "result": {
    "path": "/path/to/output/2026-06-30/images/woman-at-a-cafe_dev_42_20260630T120000.png",
    "seed": 42,
    "model": "dev",
    "steps": 25,
    "width": 1152,
    "height": 1536
  }
}
```

### Controls JSON schema

Any field not present (or set to `null`) is treated as unset — no phrase is injected.
All values are strings (enum values) or the exact types shown below.

| JSON field | Type | Accepted values |
|---|---|---|
| `shot_size` | string | `"EWS"` `"WS"` `"LS"` `"MLS"` `"MS"` `"MCU"` `"CU"` `"ECU"` |
| `camera_angle` | string | `"eye_level"` `"low"` `"high"` `"dutch"` `"birds_eye"` `"worms_eye"` `"ots"` |
| `composition` | string | `"rule_of_thirds"` `"centered"` `"golden"` `"frame_in_frame"` `"leading_lines"` |
| `lens` | string | `"ultrawide"` `"wide"` `"normal"` `"short_tele"` `"telephoto"` |
| `focal_length_mm` | integer | 8–1200 |
| `aperture` | string | `"f_1_4"` `"f_2"` `"f_2_8"` `"f_4"` `"f_5_6"` `"f_8"` `"f_11"` `"f_16"` `"f_22"` |
| `depth_of_field` | string | `"shallow"` `"deep"` |
| `bokeh` | boolean | `true` / `false` |
| `lighting_style` | string | `"three_point"` `"rembrandt"` `"butterfly"` `"split"` `"high_key"` `"low_key"` `"beauty_dish"` |
| `natural_light` | string | `"golden_hour_backlight"` `"golden_hour_frontfill"` `"window_soft"` `"overcast"` `"harsh_midday"` `"blue_hour"` |
| `exposure_style` | string | `"high_key"` `"low_key"` `"overexposed_film"` `"underexposed_noir"` `"high_contrast_editorial"` `"soft_matte"` `"hdr"` `"silhouette"` |
| `color_grade` | string | `"teal_orange"` `"faded_matte"` `"cross_processed"` `"sepia"` `"black_and_white"` `"warm"` `"cool"` `"desaturated"` `"vibrant"` |
| `film_stock` | string | `"kodak_portra_400"` `"fujifilm_velvia"` `"kodak_tri_x"` `"ilford_hp5"` `"kodachrome"` `"ektachrome"` |
| `medium` | string | `"watercolor"` `"oil"` `"ink"` `"gouache"` `"digital"` `"vector"` `"pastel"` `"charcoal"` |
| `rendering_style` | string | `"painterly"` `"cel_shaded"` `"flat"` `"cross_hatched"` `"stippled"` `"line_art"` |
| `color_palette` | string | free-form text |

---

## How controls interact with the prompt

Controls are assembled into a comma-joined fragment and appended to the base prompt
before generation. The assembler always emits fields in this fixed order (unset fields
are skipped):

```
1.  shot_size
2.  camera_angle
3.  composition
4.  lens
5.  focal_length_mm
6.  aperture
7.  depth_of_field
8.  bokeh
9.  medium
10. rendering_style
11. lighting_style
12. natural_light
13. exposure_style
14. color_grade
15. film_stock
16. color_palette
```

The merged prompt follows the rule:
- base non-empty + controls non-empty → `"{base}, {controls_fragment}"`
- controls empty → `base` unchanged

You can inspect the assembled fragment programmatically:

```python
from xgen.controls import GenerationControls, CameraSize, LightingStyle, assemble_controls_fragment

controls = GenerationControls(shot_size=CameraSize.CU, lighting_style=LightingStyle.rembrandt)
fragment = assemble_controls_fragment(controls)
print(fragment)
# close-up, Rembrandt lighting, 45-degree key light, ...
```

---

## Source references

- Enum definitions + phrase dicts: `src/xgen/controls/_enums.py`
- `GenerationControls` model: `src/xgen/controls/_models.py`
- Assembler functions: `src/xgen/controls/_assembler.py`
- CLI flags: `src/xgen/cli.py` (`image` command)
- Python API: `src/xgen/dispatch.py`, `docs/python-api.md`
- REST API schema: `src/xgen/api/schemas.py`, `docs/rest-api.md`
- Photographer skills: `src/xgen/personas/skills/photographer/`
- Illustrator skills: `src/xgen/personas/skills/illustrator/`
