# Structured Controls — Design Document (Issue #37)

**Date:** 2026-06-30
**Branch:** `feat/37-structured-controls`

## Implementation status

| Stage | Description | Status |
|---|---|---|
| 1 | Foundation — `src/xgen/controls/` package: enums, `GenerationControls`, assembler | **Implemented** |
| 2 | Pipeline wiring — `GenerationRequest.controls`, generator integration, Python API, CLI flags, REST API | **Implemented** |
| 3 | Persona/skills/docs layer — photographer and illustrator skills, agent updates, `docs/controls.md` | **Implemented** |

All enum values, phrase dicts, CLI flags, Python API `controls=` kwarg, and REST
`controls` JSON object are live on `feat/37-structured-controls`. See
`docs/controls.md` for the full user-facing reference.

---

## Design principle

Every generation control must have exactly one definition in the codebase. The four
storyboarder camera enums (`CameraSize`, `CameraAngle`, `CameraComposition`,
`CameraLens`) already exist in `src/xgen/project/schema.py` — they are **moved** into the
new shared `src/xgen/controls/` package and re-imported back into `schema.py`. Nothing
else changes in the project pipeline; `CameraSpec`, `camera.py`, and all existing tests
continue to import from `xgen.project.schema` and see the same objects.

A new `GenerationControls` Pydantic v2 model collects **all** visual-style controls
(camera, lighting, illustration) in one all-optional schema. All fields default to `None`;
free-text prompt still works unchanged.

A pure, offline-testable `assemble_controls_fragment(controls)` function renders only the
**set** fields into a single comma-joined prompt fragment in a locked deterministic order.
`merge_prompt(base, controls)` appends the fragment to a base prompt. Both functions are
stateless — no model loading, no side effects.

---

## Enum-sharing approach: MOVE, then re-import

`CameraSize`, `CameraAngle`, `CameraComposition`, `CameraLens` are **moved** from
`xgen.project.schema` into `xgen.controls._enums`. `schema.py` then re-imports them:

```python
# src/xgen/project/schema.py  (after move)
from xgen.controls._enums import (
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraSize,
)
```

They remain in `schema.py`'s `__all__`, so every existing import
(`from xgen.project.schema import CameraSize`) continues to work without modification.

There is **exactly one definition** of each enum. The identity test
`controls.CameraSize is schema.CameraSize` passes.

---

## Module layout

```
src/xgen/controls/
  __init__.py       # public re-exports (all enums, phrase dicts, model, assembler)
  _enums.py         # ALL enum definitions + PHRASE dicts (camera + photography + illustration)
  _models.py        # GenerationControls (Pydantic v2, all-optional)
  _assembler.py     # assemble_controls_fragment(), merge_prompt()
```

No MLX imports anywhere in the controls package — offline-safe for tests and CI.

---

## Full field list with canonical names and enum values

### Camera / framing

| Field | Type | Source |
|---|---|---|
| `shot_size` | `CameraSize \| None` | moved from schema.py |
| `camera_angle` | `CameraAngle \| None` | moved from schema.py |
| `composition` | `CameraComposition \| None` | moved from schema.py |
| `lens` | `CameraLens \| None` | moved from schema.py |
| `focal_length_mm` | `int \| None` | new; validated 8–1200 |
| `aperture` | `Aperture \| None` | new; f-stop StrEnum |
| `depth_of_field` | `Literal["shallow","deep"] \| None` | new |
| `bokeh` | `bool \| None` | new |

**CameraSize** (values): `EWS`, `WS`, `LS`, `MLS`, `MS`, `MCU`, `CU`, `ECU`

**CameraAngle** (values): `eye_level`, `low`, `high`, `dutch`, `birds_eye`, `worms_eye`, `ots`

**CameraComposition** (values): `rule_of_thirds`, `centered`, `golden`, `frame_in_frame`, `leading_lines`

**CameraLens** (values): `ultrawide`, `wide`, `normal`, `short_tele`, `telephoto`

**Aperture** (values): `f_1_4`, `f_2`, `f_2_8`, `f_4`, `f_5_6`, `f_8`, `f_11`, `f_16`, `f_22`
— enum values are Python-safe names; phrase representation uses the canonical f/N.N notation
from dof-and-lens SKILL.md (e.g. `f_1_4` → `"f/1.4, razor-thin focus plane, creamy bokeh"`).

### Lighting / tone (photographer persona)

| Field | Type | Source |
|---|---|---|
| `lighting_style` | `LightingStyle \| None` | studio-lighting SKILL.md |
| `natural_light` | `NaturalLight \| None` | natural-light SKILL.md |
| `exposure_style` | `ExposureStyle \| None` | exposure-tones SKILL.md |
| `color_grade` | `ColorGrade \| None` | exposure-tones / standard |
| `film_stock` | `FilmStock \| None` | exposure-tones SKILL.md |

**LightingStyle** (values): `three_point`, `rembrandt`, `butterfly`, `split`, `high_key`, `low_key`, `beauty_dish`

**NaturalLight** (values): `golden_hour_backlight`, `golden_hour_frontfill`, `window_soft`, `overcast`, `harsh_midday`, `blue_hour`

**ExposureStyle** (values): `high_key`, `low_key`, `overexposed_film`, `underexposed_noir`, `high_contrast_editorial`, `soft_matte`, `hdr`, `silhouette`

**ColorGrade** (values): `teal_orange`, `faded_matte`, `cross_processed`, `sepia`, `black_and_white`, `warm`, `cool`, `desaturated`, `vibrant`

**FilmStock** (values): `kodak_portra_400`, `fujifilm_velvia`, `kodak_tri_x`, `ilford_hp5`, `kodachrome`, `ektachrome`

### Illustration (illustrator persona)

| Field | Type | Source |
|---|---|---|
| `medium` | `Medium \| None` | illustrator style vocabulary |
| `rendering_style` | `RenderingStyle \| None` | illustrator style vocabulary |
| `color_palette` | `str \| None` | free-form palette description / hex list |

**Medium** (values): `watercolor`, `oil`, `ink`, `gouache`, `digital`, `vector`, `pastel`, `charcoal`

**RenderingStyle** (values): `painterly`, `cel_shaded`, `flat`, `cross_hatched`, `stippled`, `line_art`

---

## Phrase mapping implementation

Each enum's prompt phrases are stored in a module-level `dict[EnumClass, str]` constant
in `_enums.py` (e.g. `LIGHTING_STYLE_PHRASES`). These dicts are public so tests can
parametrize over them to assert full coverage. The assembler indexes directly into the
relevant dict for each set field.

Phrases are drawn verbatim (or closely aligned) from the SKILL.md vocabulary files:
- Camera phrases: aligned with `src/xgen/project/camera.py` lookup tables
- Lighting: `src/xgen/personas/skills/photographer/studio-lighting/SKILL.md`
- Natural light: `src/xgen/personas/skills/photographer/natural-light/SKILL.md`
- Exposure/tones: `src/xgen/personas/skills/photographer/exposure-tones/SKILL.md`
- DOF/aperture: `src/xgen/personas/skills/photographer/dof-and-lens/SKILL.md`
- Illustration: style-library + color-palette SKILL.md vocabulary

---

## Assembler deterministic ordering

`assemble_controls_fragment` always emits fields in this fixed order (unset fields
are skipped; no gaps in the output):

```
1.  shot_size              → CameraSize phrase
2.  camera_angle           → CameraAngle phrase
3.  composition            → CameraComposition phrase
4.  lens                   → CameraLens phrase
5.  focal_length_mm        → "{N}mm focal length"
6.  aperture               → Aperture phrase
7.  depth_of_field         → "shallow depth of field" | "deep focus"
8.  bokeh                  → "bokeh background blur"
9.  medium                 → Medium phrase
10. rendering_style        → RenderingStyle phrase
11. lighting_style         → LightingStyle phrase
12. natural_light          → NaturalLight phrase
13. exposure_style         → ExposureStyle phrase
14. color_grade            → ColorGrade phrase
15. film_stock             → FilmStock phrase
16. color_palette          → verbatim (free-form string)
```

Fields emitted as a single comma-and-space-joined string.
Empty controls → `""` (empty string, not whitespace).

`merge_prompt(base, controls)` rules:
- both non-empty → `"{base}, {fragment}"`
- empty base → `fragment`
- empty fragment → `base`
- both empty → `""`

---

## Future wiring plan (NOT implemented in stage 1)

This section describes the planned (later-stage) wiring path. Nothing below is
implemented in this branch.

### Stage 2 — GenerationRequest integration

`GenerationRequest` (in `src/xgen/models.py`) gains an optional field:

```python
controls: GenerationControls | None = None
```

The image generator (`src/xgen/generators/image.py`) picks this up:

```python
effective_prompt = merge_prompt(req.prompt, req.controls) if req.controls else req.prompt
```

### Stage 3 — Python API

`xgen.generate_image(prompt, controls=GenerationControls(...))` passes controls
through `GenerationRequest` → generator → assembler.

### Stage 4 — CLI flags

`xgen image "..." --shot-size WS --aperture f_1_4 --lighting-style rembrandt`

Each flag maps to the corresponding `GenerationControls` field. The CLI builds a
`GenerationControls` from the flags and attaches it to `GenerationRequest`.

### Stage 5 — REST API

`POST /v1/generate` request body gains an optional `controls` object whose JSON
schema is derived from `GenerationControls`.

---

## Quality constraints

- `make check` must stay green (ruff E/F/W/I/UP + mypy --strict + pytest offline)
- No `Any` types, no bare `except`, all functions return-typed
- All existing project tests pass unmodified (enum identity preserved)
- 100% phrase coverage tested via parametrized tests
