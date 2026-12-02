# Design: Phase B — Persona Agents, Skills, and the `--preset` System

- Status: DRAFT — design only, no implementation
- Author: research analyst (Claude)
- Date: 2026-06-29
- Scope: Three Claude agent personas (`xflux-photographer`, `xflux-illustrator`,
  `xflux-storyboarder`), a progressive-disclosure skill set per persona, a new
  `--preset` CLI flag backed by `src/xgen/presets/`, and a packaging/distribution
  strategy for all persona content.
- Binding decisions (not re-litigated here):
  - Hybrid agent/skill packaging.
  - Three agents as `.claude/agents/xflux-*.md` files.
  - Progressive-disclosure skills: ~11-12 skills per persona.
  - New `--preset` flag backed by `src/xgen/presets/*.yaml`.
  - Python API first; image modes first; publish = tagged release + wheel.
- Source documents cited throughout (all in the xflux repository root):
  - `docs/design/narrative-pipeline.md` (NP)
  - `docs/design/cinematography-and-character-dev.md` (CC)
  - `docs/usage.md`, `docs/models.md`, `docs/agentic-usage.md`
  - `src/xgen/cli.py`, `src/xgen/themes/loader.py`, `src/xgen/themes/schema.py`
  - `src/xgen/model_registry.py`, `src/xgen/config.py`, `src/xgen/models.py`

---

## Part A — Persona Design

### A1. Creative role taxonomy

The three personas correspond to three distinct creative disciplines that map
cleanly onto the xflux feature surface:

| Persona | Creative role | Primary work | Key xflux surface |
|---|---|---|---|
| `xflux-photographer` | Still-image specialist, compositional artist | Single high-quality frames, portrait/product/landscape/reportage | `dev`, ControlNet, Redux, Fill, Kontext, `xflux batch` |
| `xflux-illustrator` | Concept/graphic artist, digital illustrator | Character art, editorial, long-prompt compositions, iterated concepts | `qwen`, `ideogram`, `flux2-klein`, img2img, Kontext, Fill |
| `xflux-storyboarder` | Narrative production artist | Multi-shot sequences, consistent characters, motion preview, assembled film | Full `xgen project` pipeline + tween + Wan I2V |

Each persona's agent file is a Claude sub-agent definition with its own focused
system prompt. The skills are loaded progressively on demand (not all in context
at once). Each skill maps to one concrete xflux capability cluster.

---

### A2. xflux-photographer

**Creative role:** An artist who thinks in photographic terms — light, lens, exposure,
composition, and moment. Works primarily with `dev` (quality workhorse), `zimage-turbo`
(rapid drafts), and the specialised modes that refine or extend a still: Redux for
style transfer, ControlNet for structure, Fill for targeted retouching, Kontext for
instruction-based correction. Output goal: publication-quality individual frames.

**Primary models and modes:**

| Model / mode | Use case |
|---|---|
| `dev` (20 steps, guidance 3.5) | High-quality stills; portrait, landscape, product |
| `zimage-turbo` (4 steps) | Fast composition drafts, grid exploration |
| `dev` + `--style-ref` (Redux) | Mood/style transfer from a reference photograph |
| `dev-controlnet-canny` | Recompose around an edge structure from a reference |
| `dev-controlnet-upscaler` | Add fine detail to an initial draft (two-pass workflow) |
| `dev-fill` + mask | Targeted inpainting: swap background, repair regions |
| `dev-kontext` | Instruction-based scene correction without a mask |

**Theme/preset affinity:** Uses `--preset` files to encode named looks (golden hour,
studio three-point, street candid). Natural pairing with `--theme example-noir` and
custom light-look themes.

**Skill set (11 skills):**

| # | Skill name | One-line description |
|---|---|---|
| 1 | `natural-light` | Outdoor and window light recipes: direction, diffusion, golden-hour/blue-hour via prompt technique on `dev` |
| 2 | `studio-lighting` | Three-point, Rembrandt, butterfly, and split light setups as `--preset` bundles + prompt fragments |
| 3 | `dof-and-lens` | Shallow vs deep DoF; 24 mm / 85 mm / 135 mm focal language; `--guidance` tuning for rendering fidelity on `dev` |
| 4 | `style-ref-transfer` | FLUX Redux (`--style-ref`) for style and mood transfer from a reference image; `--redux-strength` calibration |
| 5 | `controlnet-composition` | Edge-guided recomposition with `dev-controlnet-canny`; when to use `--controlnet-strength` 0.5–1.0 |
| 6 | `detail-upscale` | Two-pass workflow: draft with `zimage-turbo` → polish with `dev-controlnet-upscaler` as `--control-image` |
| 7 | `exposure-tones` | Tonal range, overexposed/underexposed aesthetics, HDR language; negative-prompt discipline |
| 8 | `targeted-retouch` | `dev-fill` (mask-based inpaint) vs `dev-kontext` (instruction-based): when to use each; mask authoring tips |
| 9 | `batch-exploration` | `xflux batch` + seed ranges for grid-style concept exploration before committing to a final render |
| 10 | `preset-authoring` | Writing custom `presets/<name>/preset.yaml` files encoding a photographer's signature look |
| 11 | `portrait-workflow` | End-to-end session: rough draft → composition refine → detail pass → targeted retouch |

**CLI features this persona leans on (from `docs/usage.md`):**
`--model dev`, `--style-ref`, `--redux-strength`, `--control-image`, `--controlnet-strength`,
`--mask`, `--image` (Kontext/Fill/img2img), `--strength`, `--guidance`, `--steps`, `--seed`,
`--theme`, `--preset`, `xflux batch`.

---

### A3. xflux-illustrator

**Creative role:** A digital illustrator and concept artist who composes complex scenes,
works in named visual styles (anime, watercolor, editorial, dark fantasy), iterates on
characters, and produces work that must be commercially safe or text-legible. Relies on
`qwen` for long, detailed natural-language prompts; `ideogram` for text-bearing layouts;
`flux2-klein` variants for Apache-2.0 licensed commercial output; and the img2img /
Kontext / Fill loop for iterative concept development.

**Primary models and modes:**

| Model / mode | Use case |
|---|---|
| `qwen` / `qwen-2512` (4 steps, guidance 4.0) | Long complex prompts; rich scene descriptions |
| `ideogram` (28 steps) | Compositions with text/type; structured layout; poster design |
| `dev` (20 steps) | High-quality character art and concept frames |
| `dev` + `--style-ref` Redux | Artist-reference style transfer |
| `dev-fill` + mask | Region-level element replacement: swap props, backgrounds, clothing |
| `dev-kontext` | Instruction-edit for targeted style or scene changes without masks |
| `qwen-edit` + `--image` + `--strength` | Iterative img2img refinement loop on a base image |
| `flux2-klein-4b` / `flux2-klein-9b` | Commercial-safe (Apache-2.0) high-quality generation |

**Theme/preset affinity:** Heavy `--preset` user — each named illustration style
(anime, watercolor, editorial, dark fantasy) maps cleanly to a preset that bundles
model, steps, guidance, style fragment, and optional negative fragment.

**Skill set (12 skills):**

| # | Skill name | One-line description |
|---|---|---|
| 1 | `style-library` | Master catalogue of named visual styles mapped to models, steps, and preset references; how to pick the right model for a style |
| 2 | `long-prompt-architecture` | Structuring 100+ word prompts for `qwen` / `qwen-2512`: subject → pose → setting → style → technical suffix ordering |
| 3 | `text-and-layout` | `ideogram` model for type-heavy compositions; ideogram JSON prompt style and `--raw-prompt` escape; poster/editorial recipes |
| 4 | `style-transfer-redux` | `dev` + `--style-ref` for artist-reference style transfer; multi-ref averaging; `--redux-strength` 0.6–0.85 sweet spot |
| 5 | `img2img-iteration` | `--image` + `--strength` evolution loop (0.85 draft → 0.5 variation → 0.3 locked detail) on `dev` and `qwen-edit` |
| 6 | `kontext-editing` | `dev-kontext` instruction edits for targeted changes: swap palette, add weather, adjust costume; guidance 2.5–5.0 range |
| 7 | `controlnet-sketch` | `dev-controlnet-canny` from hand-sketch scans or line-art; `--controlnet-strength` for tight vs loose adherence |
| 8 | `fill-inpaint` | `dev-fill` for element replacement (swap character props, fix anatomy, extend composition); mask authoring best practice |
| 9 | `commercial-safe` | `flux2-klein-4b` / `flux2-klein-9b` (Apache-2.0) workflow; no negative prompt; guidance > 1.0 enables CFG |
| 10 | `color-palette` | Palette-control prompt techniques: specifying hex-adjacent language, referencing named palettes, `ernie-image` CFG at guidance 4.0 |
| 11 | `character-consistency` | Maintaining identity across panels with `qwen-edit` + fixed seed + `--image` reference loop; when to graduate to project pipeline |
| 12 | `preset-authoring` | Writing illustrator presets: style fragment craft, negative fragments for quality, bundling LoRA paths |

**CLI features this persona leans on:**
`--model qwen`, `--model ideogram`, `--model flux2-klein-4b/9b`, `--model dev-kontext`,
`--model dev-fill`, `--model dev`, `--image`, `--strength`, `--style-ref`,
`--control-image`, `--mask`, `--guidance`, `--steps`, `--raw-prompt`, `--theme`, `--preset`.

---

### A4. xflux-storyboarder

**Creative role:** A production/narrative artist who builds multi-shot sequences using
the full `xgen project` pipeline (NP §5, CC §A6). The storyboarder thinks in terms of
scenes, shots, character variants, camera language, and motion tiers. Output goal: a
complete, consistent film — from `project init` through `project assemble`.

**Primary models and modes:**

The storyboarder delegates model selection to the manifest (`project.defaults.model`,
`shot.overrides.model`). Internally:
- Character stills: `qwen-edit` (identity-conditioning via `project character adjust/approve`)
- Scene stills: `dev` or `zimage-turbo` (via `project render --stills-only`)
- Motion preview: `project tween` (kenburns / interpolate, ffmpeg-only, seconds)
- Full motion: `WanVideoGenerator` via `project render --video` (Wan2.2 I2V-14B, ~12 min/shot)

**Skill set (12 skills):**

| # | Skill name | One-line description |
|---|---|---|
| 1 | `project-init` | `xgen project init`, manifest scaffolding, `refs/` layout, `.gitignore` for `output/`, validate → status loop |
| 2 | `character-development` | `project character adjust` (propose) → review → `variant approve` (commit); stills-first discipline; seed recording |
| 3 | `shot-composition` | `storyboard add` flags: `--action`, `--scene`, `--character`, `--frames`, `--backend`; manifest ordering; `continuity_from` |
| 4 | `camera-language` | `camera.size` (WS/MCU/CU), `camera.angle` (low/dutch/birds_eye), `camera.lens`, `camera.move` (push_in/pan/orbit) from CC §A2 |
| 5 | `tween-motion-preview` | `project tween --all` for cost-free kenburns/interpolate preview of every shot before spending Wan budget |
| 6 | `wan-i2v-budgeting` | When to promote a shot to Wan I2V; `--dry-run` cost estimate; `--max-rss 90`; safe resolutions; I2V vs T2V model selection |
| 7 | `build-caching` | SHA-256 input hash semantics; skip-if-fresh; `project status --json` staleness reasons; `--force` to invalidate |
| 8 | `agentic-recipes` | `--json` envelope shapes; exit code table; error recovery (`E_REF_MISSING`, `E_DUPLICATE_ID`, `E_NO_PROJECT`); Python subprocess recipes from `docs/agentic-usage.md` |
| 9 | `character-variants` | `@variant` syntax (`ada@winter_coat`); `derived_from` lineage; compound drift risk (CC §B7); `variant list/show` inspection |
| 10 | `assembly-workflow` | `project render --stills-only` → gate → `render --video` → `assemble`; ffmpeg concat in storyboard order; output layout |
| 11 | `preset-theme-integration` | How `--preset` and `--theme` flow into `project render`; overriding model/steps per-shot vs per-project |
| 12 | `reference-management` | `refs/` directory discipline; variant ref naming (`ada__winter_coat__v2.png`); approval gate before refs propagate to shots |

**CLI features this persona leans on:**
Full `xgen project` sub-app (NP §5, CC §A6/B8): `init`, `validate`, `character add/adjust/variant`, `scene add`, `storyboard add`, `plan`, `render`, `tween`, `assemble`, `status`. Plus `--json`, `--dry-run`, `--force`, `--max-rss`, `--shot`, `--all`.

---

## Part B — `--preset` System Design

### B1. Design intent

A **preset** is a more opinionated, persona-aware configuration bundle than a theme.
Where a theme contributes style (prompt fragment + LoRAs + Redux refs + numeric
overrides), a preset can additionally set **output dimensions** and embed a
**theme reference**. Presets are the mechanism by which persona-specific default
looks (e.g. "photographer-golden-hour", "illustrator-anime") become one-flag invocable.

The preset system **mirrors the theme system exactly** (`src/xgen/themes/`) except:
- Module: `src/xgen/presets/` instead of `src/xgen/themes/`
- File name inside each directory: `preset.yaml` instead of `theme.yaml`
- Schema adds `width`, `height`, `persona`, and `theme` fields
- Search path adds a **third built-in tier** (package-level)

PyYAML (`pyyaml>=6.0.3`) is already a dependency — no new deps needed.

### B2. `PresetSpec` YAML schema

```yaml
# src/xgen/presets/builtin/photographer-golden-hour/preset.yaml

name: photographer-golden-hour           # required; should match directory name
description: >
  Golden-hour portraiture: warm backlight, rim light, soft shadows.
  Tuned for the dev model at portrait dimensions.

persona: photographer   # optional metadata tag: photographer | illustrator | storyboarder

# --- Generation overrides (apply only when user did NOT set flag explicitly) ---
model: dev
steps: 25
guidance: 3.5
width: 1152
height: 1536

# --- Style ---
style_prompt_fragment: >-
  golden hour photography, warm backlight, rim light, soft diffuse shadows,
  85mm portrait lens, shallow depth of field, cinematic

negative_prompt_fragment: >-
  harsh flash, overexposed, studio artificial light

# --- LoRA (paths relative to preset directory; same rules as theme) ---
lora_paths: []
lora_scales: []

# --- Redux style reference images (relative to preset directory) ---
redux_reference_images: []
redux_strength: null

# --- Embedded theme reference ---
# When --theme is NOT explicitly passed, auto-apply this theme alongside the preset.
# Explicit --theme <name> beats this field.
theme: null
```

**Full field inventory for `PresetSpec` pydantic model:**

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | `str` | required | Must match directory name |
| `description` | `str` | `""` | Human-readable |
| `persona` | `str \| None` | `None` | Metadata tag; not enforced |
| `model` | `str \| None` | `None` | Override; validated against `MODEL_REGISTRY` |
| `steps` | `int \| None` | `None` | Override; `gt=0` |
| `guidance` | `float \| None` | `None` | Override; `gt=0.0` |
| `width` | `int \| None` | `None` | NEW vs ThemeSpec; rounded to even |
| `height` | `int \| None` | `None` | NEW vs ThemeSpec; rounded to even |
| `style_prompt_fragment` | `str` | `""` | Appended to user prompt |
| `negative_prompt_fragment` | `str` | `""` | Appended to negative prompt when supported |
| `lora_paths` | `list[str]` | `[]` | Relative to preset directory |
| `lora_scales` | `list[float]` | `[]` | Must match `lora_paths` length |
| `redux_reference_images` | `list[str]` | `[]` | Relative to preset directory |
| `redux_strength` | `float \| None` | `None` | Validated `[0.0, 1.0]` |
| `theme` | `str \| None` | `None` | Embedded theme name; auto-applied if `--theme` not explicit |

**Validators (same discipline as `ThemeSpec`, `src/xgen/themes/schema.py`):**
- At least one of `model`, `steps`, `guidance`, `width`, `height`,
  `style_prompt_fragment`, `negative_prompt_fragment`, `lora_paths`,
  `redux_reference_images`, or `theme` must be non-null/non-empty.
- `lora_paths` and `lora_scales` must have equal length.
- `redux_strength` in `[0.0, 1.0]` when provided.
- `model` must be in `MODEL_REGISTRY` when provided (same check as theme loader,
  `src/xgen/themes/loader.py` line 129).
- Asset paths (`lora_paths`, `redux_reference_images`) must be relative, not absolute
  (same rule as themes, `src/xgen/themes/loader.py` line 119–126).

`ResolvedPreset` (mirrors `ResolvedTheme`): holds `spec`, `source_dir`, `source_root`
(`"project"` / `"global"` / `"builtin"`), `lora_paths: list[Path]`,
`redux_reference_images: list[Path]`.

### B3. Search path and discovery

Three tiers (first match wins):

```
1. ./presets/<name>/preset.yaml          (project-local; cwd → project root)
2. ~/.xgen/presets/<name>/preset.yaml    (global user)
3. {xgen_pkg}/presets/builtin/<name>/preset.yaml  (built-in; shipped with wheel)
```

Implementation in `src/xgen/presets/loader.py`:

```python
PRESET_FILENAME = "preset.yaml"

def _preset_search_roots(project_root: Path | None = None) -> list[PresetRoot]:
    base = (project_root or Path.cwd()).resolve()
    pkg_builtin = Path(__file__).parent / "builtin"
    return [
        PresetRoot(path=base / "presets", label="project"),
        PresetRoot(path=Path.home() / ".xgen" / "presets", label="global"),
        PresetRoot(path=pkg_builtin, label="builtin"),
    ]
```

The `builtin` tier is discovered via `Path(__file__).parent / "builtin"` — no
`importlib.resources` API needed; works in both editable installs and wheel installs
as long as `src/xgen/presets/builtin/**` is included as package data (see Part C).

`find_preset(name, project_root=None) -> ResolvedPreset | None` iterates the three
roots, returns first hit. `list_presets()` collects all across all roots (mirrors
`list_themes`). `PresetLoadError` is raised for found-but-broken presets (same
semantics as `ThemeLoadError`).

**Project-root discovery:** Uses the same `find_project_root` call already used by
the theme resolver (line 421–432 of `src/xgen/cli.py`):
```python
from xgen.project.loader import find_project_root as _find_project_root
_project_root = _find_project_root(Path.cwd())
```

### B4. Precedence rules

This is the most critical design decision. The full precedence stack from lowest to
highest priority:

```
Built-in defaults (AppConfig / model registry)
  ← theme numeric overrides (model, steps, guidance)
    ← preset numeric overrides (model, steps, guidance, width, height)
      ← explicit CLI flags (--model, --steps, --guidance, --width, --height)
```

Style fragments **accumulate** (do not override):
```
[user prompt] + [theme style_prompt_fragment] + [preset style_prompt_fragment]
```

LoRAs **accumulate** (both applied):
```
lora_paths = _theme_lora_paths + _preset_lora_paths
```

Redux refs: explicit `--style-ref` wins; then preset refs; then theme refs.
(Preset is checked before theme because preset runs after theme in the resolution block.)

**Implementation:** Apply theme FIRST, then preset SECOND. Both use the same
`ctx.get_parameter_source(field) == click.core.ParameterSource.DEFAULT` guard. Because
preset runs after theme, preset's numeric overrides naturally beat theme's (the param is
still `DEFAULT` — the user did not set it — so preset can write it, overriding what theme wrote).
This is correct: a persona preset should win over a style theme for model/steps/guidance.

**Embedded theme:** When a preset declares `theme: "example-noir"` and the user did NOT
pass `--theme` explicitly, the preset's embedded theme is auto-applied. Check:
```python
if (
    _preset_spec.theme is not None
    and ctx.get_parameter_source("theme_name") == click.core.ParameterSource.DEFAULT
):
    _effective_theme_name = _preset_spec.theme
```
Explicit `--theme foo` always beats the preset's embedded theme.

### B5. CLI wiring in `src/xgen/cli.py`

**New parameter on the `image` command:**

```python
preset_name: Annotated[
    str | None,
    typer.Option(
        "--preset",
        help=(
            "Apply a named generation preset. Resolved from ./presets/<name>/preset.yaml "
            "(project-local) then ~/.xgen/presets/<name>/preset.yaml (global) then the "
            "package built-in presets. "
            "Precedence: explicit CLI flags WIN over preset overrides (model, steps, guidance, "
            "width, height). Preset beats --theme for numeric params; style fragments accumulate. "
            "A preset may embed a theme name; explicit --theme beats the preset's embedded one. "
            "Run 'xflux preset list' to see available presets."
        ),
    ),
] = None
```

**Resolution block in `image()` (inserts AFTER the existing theme block):**

```python
# --- Resolve preset --------------------------------------------------------- #
# Preset resolution runs AFTER theme so preset numeric overrides beat theme.
# Lazy import: keep xgen --help fast even when presets/ dir is absent.
_preset_lora_paths: list[str] = []
_preset_lora_scales: list[float] = []
_preset_negative_fragment: str = ""

if preset_name is not None:
    from xgen.presets.loader import PresetLoadError, find_preset  # noqa: PLC0415
    _resolved_preset = None
    try:
        _resolved_preset = find_preset(preset_name, project_root=_project_root)
    except PresetLoadError as _pe:
        rprint(f"[red]Error loading preset {preset_name!r}:[/red] {_pe}")
        raise typer.Exit(code=1)
    if _resolved_preset is None:
        rprint(
            f"[red]Preset {preset_name!r} not found.[/red]\n"
            "Run 'xflux preset list' to see available presets."
        )
        raise typer.Exit(code=1)

    _ps = _resolved_preset.spec

    # Auto-apply preset's embedded theme (if --theme not explicit)
    if (
        _ps.theme is not None
        and ctx.get_parameter_source("theme_name") == click.core.ParameterSource.DEFAULT
        and theme_name is None  # theme block above has already run; re-run it now
    ):
        # Load and apply the embedded theme (same logic as the theme block above)
        # ...existing theme resolution code, parameterised...

    # Numeric overrides: preset wins over theme, explicit CLI wins over preset.
    if _ps.model is not None and ctx.get_parameter_source("model") == click.core.ParameterSource.DEFAULT:
        model = _ps.model
    if _ps.steps is not None and steps is None:
        steps = _ps.steps
    if _ps.guidance is not None and guidance is None:
        guidance = _ps.guidance
    if _ps.width is not None and ctx.get_parameter_source("width") == click.core.ParameterSource.DEFAULT:
        width = _ps.width
    if _ps.height is not None and ctx.get_parameter_source("height") == click.core.ParameterSource.DEFAULT:
        height = _ps.height

    # Style fragment: accumulate (append after theme fragment if any)
    if _ps.style_prompt_fragment.strip():
        prompt = prompt.rstrip(", ") + ", " + _ps.style_prompt_fragment.strip()

    # Negative prompt fragment: collect for merging
    if _ps.negative_prompt_fragment.strip():
        _preset_negative_fragment = _ps.negative_prompt_fragment.strip()

    # LoRAs: collect for merging with theme LoRAs below
    _preset_lora_paths = [str(p) for p in _resolved_preset.lora_paths]
    _preset_lora_scales = list(_ps.lora_scales)

    # Redux: preset refs apply only if --style-ref not explicit AND theme didn't set them
    if _resolved_preset.redux_reference_images and not style_ref:
        style_ref = [str(p) for p in _resolved_preset.redux_reference_images]
        if _ps.redux_strength is not None and redux_strength is None:
            redux_strength = _ps.redux_strength
```

**GenerationRequest construction:** merge LoRAs and negative fragments:
```python
lora_paths=_theme_lora_paths + _preset_lora_paths,
lora_scales=_theme_lora_scales + _preset_lora_scales,
```

For `_effective_negative`, the existing HIGH-2 check should include the preset fragment:
```python
_combined_negative = " ".join(filter(None, [_theme_negative_fragment, _preset_negative_fragment]))
_effective_negative = _combined_negative if _combined_negative and spec.supports_negative_prompt else None
```

**New sub-app: `xflux preset`** (mirrors `xflux theme`):

Mount in `src/xgen/cli.py`:
```python
from xgen.presets.cli import preset_app
app.add_typer(preset_app, name="preset")
```

Commands (mirrors `src/xgen/themes/cli.py` exactly):
- `xflux preset list` — list all discovered presets (project / global / builtin), grouped by tier
- `xflux preset show <name>` — display a preset's full resolved spec
- `xflux preset validate <name>` — parse and validate a preset, report errors

### B6. Built-in preset catalog (initial set)

All files live under `src/xgen/presets/builtin/`. Each is a directory containing
`preset.yaml`. Concrete file tree:

```
src/xgen/presets/builtin/
  photographer-golden-hour/preset.yaml      # dev, 25 steps, golden hour, 1152×1536
  photographer-studio-portrait/preset.yaml  # dev, 20 steps, three-point studio
  photographer-street/preset.yaml           # zimage-turbo, 4 steps, candid handheld
  photographer-product/preset.yaml          # dev, 20 steps, neutral bg, commercial
  illustrator-anime/preset.yaml             # qwen, 4 steps, anime/manga style
  illustrator-editorial/preset.yaml         # ideogram, 28 steps, graphic editorial
  illustrator-watercolor/preset.yaml        # dev, 20 steps, soft watercolor, paper
  illustrator-concept-dark/preset.yaml      # flux2-klein-9b, 20 steps, dark fantasy
  storyboard-rough/preset.yaml              # zimage-turbo, 4 steps, rough sketch
  storyboard-cinematic/preset.yaml          # dev, 20 steps, widescreen 1920×816
  storyboard-noir/preset.yaml               # theme: example-noir + widescreen dims
  storyboard-animation/preset.yaml          # qwen, 4 steps, stylized animation frame
```

The `storyboard-noir` preset demonstrates the embedded-theme feature:
```yaml
name: storyboard-noir
description: Cinematic storyboard in film noir aesthetic. Widescreen 16:9.
persona: storyboarder
width: 1920
height: 816
theme: example-noir     # auto-applies themes/example-noir/ style fragment
style_prompt_fragment: "widescreen storyboard panel, sharp establishing frame"
```

This preset sets dimensions AND delegates style to the already-existing `example-noir`
theme — no duplication of style content.

**Recommended sample: `photographer-golden-hour/preset.yaml`:**
```yaml
name: photographer-golden-hour
description: >
  Warm golden-hour portraiture: directional backlight, rim glow, soft shadows.
  Tuned for dev model at portrait dimensions.
persona: photographer
model: dev
steps: 25
guidance: 3.5
width: 1152
height: 1536
style_prompt_fragment: >-
  golden hour photography, warm backlight, rim light halo,
  soft diffuse shadows, 85mm portrait lens, shallow depth of field,
  bokeh background, cinematic color grade
negative_prompt_fragment: >-
  harsh flash, overexposed highlights, flat artificial lighting
```

### B7. Interaction matrix: `--preset` vs `--theme` vs explicit flags

| Parameter | Explicit `--flag` | Preset value | Theme value | Winner |
|---|---|---|---|---|
| `--model` | `dev` | `qwen` | `schnell` | `dev` (explicit) |
| (no `--model`)| — | `qwen` | `schnell` | `qwen` (preset > theme) |
| (no `--model`, no preset) | — | — | `schnell` | `schnell` (theme) |
| `style_prompt_fragment` | — | `"anime style"` | `"noir, shadows"` | both appended (accumulate) |
| `--style-ref ref.png` | set | redux refs | redux refs | `ref.png` (explicit) |
| (no `--style-ref`) | — | `ref.png` in preset | theme refs | preset refs (preset runs after theme) |
| `--width 1024` | `1024` | `1920` | — | `1024` (explicit) |
| (no `--width`) | — | `1920` | — | `1920` (preset) |

---

## Part C — Packaging and Distribution

### C1. The problem

`.gitignore` ignores `.claude-mpm/` but NOT `.claude/`. The `.claude/skills/`
directory (shown as `?? .claude/skills/` in `git status`) contains ~35 untracked
MPM-deployed framework skills (`toolchains-*/`, `universal-*`). The session decree
is "never stage" these. Dropping xflux skills directly into `.claude/skills/` would
create a mixed directory where xflux content and MPM noise are indistinguishable
at the `git add` level.

`.claude/agents/` has tracked metadata files (`.dependency_cache`,
`.mpm_deployment_state`) alongside ~18 untracked MPM agent `.md` files. Committing
xflux `.md` files directly into `.claude/agents/` is technically viable but creates
the same noise-mixing concern over time.

### C2. Options evaluated

**Option (i): `assets/personas/` source + `make install-personas` target**
- Source of truth committed under `assets/personas/agents/` and `assets/personas/skills/`
- A Makefile target copies/symlinks to `.claude/`
- Pros: Clean separation; assets/ is pure git content; .claude/ remains the MPM zone
- Cons: Two copies on disk; `assets/` is not importable as package data without extra config;
  `xflux personas install` would need a hardcoded path

**Option (ii): Wheel package_data + `xflux personas install` via `importlib.resources`**
- Source lives under `src/xgen/personas/` (inside the Python package)
- Ships automatically with the wheel as package data
- `xflux personas install` reads from the installed package, copies to `~/.claude/`
- Pros: Works in both dev and installed wheel; single canonical location; no extra pyproject.toml tweaks beyond package-data declaration
- Cons: `src/xgen/personas/` contains non-Python content (.md files), which is fine for hatchling/setuptools with explicit package-data

**Option (iii): Commit directly under `.claude/agents/` (tracked), `.claude/skills/` for copies**
- Agents committed in git; skills never committed (deployed copies only)
- Pros: Agents immediately discoverable by Claude without install step
- Cons: Perpetuates the mixed-content problem; skills have no version-controlled source

### C3. Recommendation

**Option (ii) — source in `src/xgen/personas/` as Python package data, distribute via `xflux personas install`.**

Rationale:
1. Single canonical location that ships with the wheel — no install-time path ambiguity.
2. Cleanly separates xflux persona content from `.claude/` (which remains the MPM tooling zone).
3. `git status` stays clean — no untracked MPM noise mixed with xflux files.
4. `xflux personas install` is discoverable via `xflux --help` and `xflux doctor`.
5. Works in editable install (`pip install -e .`) because `Path(__file__).parent / "agents"` resolves correctly in both modes.

### C4. Directory layout

**Source of truth (committed to git, ships with wheel):**

```
src/xgen/personas/
  __init__.py                          # empty; marks as package data container
  agents/
    xflux-photographer.md              # agent definition
    xflux-illustrator.md
    xflux-storyboarder.md
  skills/
    photographer/
      01-natural-light/
        SKILL.md
        references/
          lighting-recipes.md
          prompt-vocabulary.md
      02-studio-lighting/
        SKILL.md
        references/
          setup-recipes.md
      03-dof-and-lens/SKILL.md
      04-style-ref-transfer/SKILL.md
      05-controlnet-composition/SKILL.md
      06-detail-upscale/SKILL.md
      07-exposure-tones/SKILL.md
      08-targeted-retouch/SKILL.md
      09-batch-exploration/SKILL.md
      10-preset-authoring/SKILL.md
      11-portrait-workflow/SKILL.md
    illustrator/
      01-style-library/SKILL.md
      02-long-prompt-architecture/SKILL.md
      03-text-and-layout/SKILL.md
      04-style-transfer-redux/SKILL.md
      05-img2img-iteration/SKILL.md
      06-kontext-editing/SKILL.md
      07-controlnet-sketch/SKILL.md
      08-fill-inpaint/SKILL.md
      09-commercial-safe/SKILL.md
      10-color-palette/SKILL.md
      11-character-consistency/SKILL.md
      12-preset-authoring/SKILL.md
    storyboarder/
      01-project-init/SKILL.md
      02-character-development/SKILL.md
      03-shot-composition/SKILL.md
      04-camera-language/SKILL.md
      05-tween-motion-preview/SKILL.md
      06-wan-i2v-budgeting/SKILL.md
      07-build-caching/SKILL.md
      08-agentic-recipes/SKILL.md
      09-character-variants/SKILL.md
      10-assembly-workflow/SKILL.md
      11-preset-theme-integration/SKILL.md
      12-reference-management/SKILL.md
  cli.py                               # xflux personas sub-app
```

**`pyproject.toml` package data declaration** (to be confirmed against actual build
backend — project uses uv, likely hatchling or setuptools):
```toml
# For hatchling:
[tool.hatch.build.targets.wheel]
packages = ["src/xgen"]
# hatchling auto-includes all files under src/xgen/, including non-.py files

# For setuptools (if applicable):
[tool.setuptools.package-data]
xgen = ["personas/**/*", "presets/builtin/**/*"]
```

Also needed for `src/xgen/presets/builtin/` (the built-in preset YAML files).

**Deployment targets (where `xflux personas install` copies to):**
- `~/.claude/agents/xflux-photographer.md`
- `~/.claude/agents/xflux-illustrator.md`
- `~/.claude/agents/xflux-storyboarder.md`
- `~/.claude/skills/xflux-photographer/` (directory, each skill as a sub-dir)
- `~/.claude/skills/xflux-illustrator/`
- `~/.claude/skills/xflux-storyboarder/`

### C5. `xflux personas install` command

New Typer sub-app mounted as `xflux personas`:

```python
# src/xgen/personas/cli.py
personas_app = typer.Typer(name="personas", help="Install xflux persona agents and skills.")

@personas_app.command("install")
def install(
    global_install: bool = typer.Option(True, "--global/--local",
        help="Install to ~/.claude/ (global) or .claude/ (project-local)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be installed."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files."),
) -> None: ...

@personas_app.command("list")
def list_cmd() -> None: ...   # list installed vs available
```

`install` logic:
1. Locate source: `Path(xgen.personas.__file__).parent`
2. Determine target: `~/.claude/` (global) or `.claude/` (local)
3. Copy `agents/xflux-*.md` → `<target>/agents/`
4. Copy `skills/<persona>/` tree → `<target>/skills/xflux-<persona>/`
5. Report each copied file; respect `--dry-run` and `--force`

Mount in `src/xgen/cli.py`:
```python
from xgen.personas.cli import personas_app
app.add_typer(personas_app, name="personas")
```

### C6. `xflux doctor` integration

Add a "Personas" section to the existing `xflux doctor` output:

```
Personas:
  xflux-photographer  ✓ installed  (~/.claude/agents/xflux-photographer.md)
  xflux-illustrator   ✗ missing    (run: xflux personas install)
  xflux-storyboarder  ✗ missing
  Skills:
    photographer (11 skills)  ✓ installed  (~/.claude/skills/xflux-photographer/)
    illustrator  (12 skills)  ✗ missing
    storyboarder (12 skills)  ✗ missing
```

JSON mode (`xflux doctor --json`) adds:
```json
"personas": {
  "agents": [{"name": "xflux-photographer", "installed": true, "path": "..."}],
  "skills": [{"persona": "photographer", "installed": true, "count": 11, "path": "..."}]
}
```

### C7. `.gitignore` update

Add to `.gitignore` to protect the MPM deployment zone from accidental staging:
```
.claude/skills/
```

This has no effect on persona content (which lives in `src/xgen/personas/skills/`,
not `.claude/skills/`) and cleanly prevents the 35 MPM framework skills from ever
appearing in `git add .` or `git add -A`.

`.claude/agents/` is intentionally NOT added to `.gitignore` because the tracked
metadata files (`.dependency_cache`, `.mpm_deployment_state`) must remain committed.
The untracked MPM agent `.md` files simply remain untracked; they will not be
accidentally staged unless the user runs `git add .claude/agents/` explicitly.

---

## Part D — Build Plan

### D1. Sequencing rationale

1. `--preset` infrastructure FIRST — pure code, no content, immediately verifiable
   with `make check`. Mirrors the proven theme pattern.
2. Built-in preset catalog — YAML content only, no code changes.
3. Persona agent `.md` files — content, no code.
4. Skill sets — content, largest volume, can be developed incrementally.
5. `xflux personas install` CLI — code, depends on agent/skill content existing.
6. `xflux doctor` persona checks — small code addition.
7. `.gitignore` update — single line, can land at any point.

### D2. Task list (implementation-ready)

---

#### TASK P-1 — `src/xgen/presets/` module scaffold

**New files:**
- `src/xgen/presets/__init__.py` — empty
- `src/xgen/presets/schema.py` — `PresetSpec` (pydantic BaseModel) and `ResolvedPreset`
  (mirrors `src/xgen/themes/schema.py`; adds `persona`, `width`, `height`, `theme` fields)
- `src/xgen/presets/loader.py` — `PresetLoadError`, `PresetRoot`, `_preset_search_roots()`,
  `_load_preset_from_dir()`, `find_preset()`, `list_presets()` (mirrors
  `src/xgen/themes/loader.py` with three search roots; third root = `Path(__file__).parent / "builtin"`)
- `src/xgen/presets/cli.py` — `preset_app` Typer sub-app with `list`, `show`, `validate`
  commands (mirrors `src/xgen/themes/cli.py`)
- `src/xgen/presets/builtin/.gitkeep` — placeholder until preset YAML files land in P-3

**Modified files:**
- `src/xgen/cli.py`:
  1. Add `from xgen.presets.cli import preset_app` and `app.add_typer(preset_app, name="preset")`
  2. Add `preset_name` parameter to `image()` command (after `theme_name`)
  3. Add preset resolution block (after existing theme block, per B5 wiring above)
  4. Update `GenerationRequest` construction: `lora_paths=_theme_lora_paths + _preset_lora_paths`
  5. Update `_effective_negative` to merge preset negative fragment

**Tests:** `tests/test_presets.py` (new file, mirrors `tests/test_themes.py` structure):
- `TestPresetSpec`: validation rules (must-do-something, lora-length, redux-strength, model-registry)
- `TestPresetLoader`: `find_preset` project/global/builtin discovery; precedence order; broken preset
- `TestPresetCLI`: `xflux preset list`, `show`, `validate` via CliRunner
- `TestPresetIntegration` (in `tests/test_presets.py` or extend `tests/test_themes.py`):
  - `--preset` applies numeric overrides when CLI flags are default
  - Explicit `--model` beats preset model
  - `--preset` + `--theme`: preset wins over theme for model/steps
  - Style fragments accumulate: `[user prompt], [theme frag], [preset frag]`
  - Embedded `theme:` auto-applied when `--theme` not explicit
  - Explicit `--theme` beats preset's embedded theme

**Acceptance:** `make check` green; `xflux preset list` shows no presets (builtin/ empty);
`xflux image "test" --preset nonexistent` exits 1 with clear error.

**No new dependencies** (PyYAML `pyyaml>=6.0.3` already in `pyproject.toml`).

---

#### TASK P-2 — `src/xgen/personas/` module scaffold (install infrastructure)

**New files:**
- `src/xgen/personas/__init__.py` — empty
- `src/xgen/personas/cli.py` — `personas_app` Typer sub-app with `install` and `list`
  commands; uses `Path(xgen.personas.__file__).parent` to locate source

**Modified files:**
- `src/xgen/cli.py`: add `from xgen.personas.cli import personas_app` and
  `app.add_typer(personas_app, name="personas")`
- `src/xgen/cli.py` doctor command: add personas installation check
- `.gitignore`: add `.claude/skills/` line
- `Makefile`: add `install-personas` target that calls `uv run xgen personas install --global`

**pyproject.toml**: verify/add package-data declaration for `xgen/personas/**/*` and
`xgen/presets/builtin/**/*`. (Check actual build backend first — if hatchling with
default settings, non-.py files under `src/xgen/` are auto-included in the wheel;
confirm by building a test wheel with `make build` and inspecting contents.)

**Tests:** `tests/test_personas_cli.py` (new):
- `xflux personas list` with no content installed: exits 0, reports nothing installed
- `xflux personas install --dry-run`: exits 0, prints what would be installed
- (Install tests against a temp `~/.claude` mock via monkeypatch)

**Acceptance:** `xflux personas install --dry-run` exits 0 (even with empty `agents/` and `skills/`).

---

#### TASK P-3 — Built-in preset catalog (YAML content)

**New files (12 preset directories):**

```
src/xgen/presets/builtin/
  photographer-golden-hour/preset.yaml
  photographer-studio-portrait/preset.yaml
  photographer-street/preset.yaml
  photographer-product/preset.yaml
  illustrator-anime/preset.yaml
  illustrator-editorial/preset.yaml
  illustrator-watercolor/preset.yaml
  illustrator-concept-dark/preset.yaml
  storyboard-rough/preset.yaml
  storyboard-cinematic/preset.yaml
  storyboard-noir/preset.yaml
  storyboard-animation/preset.yaml
```

Exact YAML for each file follows the schema in B2. Key specs:

| Preset name | Model | Steps | Width | Height | Notes |
|---|---|---|---|---|---|
| `photographer-golden-hour` | `dev` | 25 | 1152 | 1536 | golden hour, 85mm |
| `photographer-studio-portrait` | `dev` | 20 | 1152 | 1536 | three-point studio |
| `photographer-street` | `zimage-turbo` | 4 | 1024 | 1024 | candid, square |
| `photographer-product` | `dev` | 20 | 1536 | 1536 | clean neutral bg |
| `illustrator-anime` | `qwen` | 4 | 1024 | 1024 | anime/manga |
| `illustrator-editorial` | `ideogram` | 28 | 1152 | 1536 | text/layout |
| `illustrator-watercolor` | `dev` | 20 | 1152 | 1536 | watercolor texture |
| `illustrator-concept-dark` | `flux2-klein-9b` | 20 | 1152 | 1536 | dark fantasy |
| `storyboard-rough` | `zimage-turbo` | 4 | 1280 | 720 | 16:9 widescreen |
| `storyboard-cinematic` | `dev` | 20 | 1920 | 816 | 2.35:1 anamorphic |
| `storyboard-noir` | (none) | (none) | 1920 | 816 | `theme: example-noir` |
| `storyboard-animation` | `qwen` | 4 | 1280 | 720 | stylized animation |

**Tests:** extend `tests/test_presets.py`:
- `xflux preset list` now returns 12 built-in presets
- `find_preset("photographer-golden-hour")` returns `ResolvedPreset` with
  `source_root == "builtin"`, `spec.model == "dev"`, `spec.steps == 25`
- `storyboard-noir` preset has embedded `theme == "example-noir"`
- All 12 presets validate cleanly (no `PresetLoadError`)

---

#### TASK P-4 — Persona agent `.md` files

**New files:**
- `src/xgen/personas/agents/xflux-photographer.md`
- `src/xgen/personas/agents/xflux-illustrator.md`
- `src/xgen/personas/agents/xflux-storyboarder.md`

Each agent `.md` follows the Claude sub-agent format with frontmatter and a focused
system prompt. The system prompt should:
- Declare the persona's creative role and scope (from A2–A4)
- List the xflux models/modes this persona primarily uses (model table from A2–A4)
- Reference the persona's skill set (names from A2–A4 skill tables)
- Include the key CLI commands and flags for that persona
- Reference the relevant docs (e.g. storyboarder references `docs/agentic-usage.md`,
  `docs/pipeline.md`; photographer references `docs/usage.md`, `docs/models.md`)
- State what the persona does NOT do (e.g. photographer does not run `xgen project`)

**No tests required** for `.md` content files. Validate format manually.

**Acceptance:** `xflux personas install --dry-run` lists all three agents.

---

#### TASK P-5 — Skill sets (content)

**New files:** ~35 `SKILL.md` files + ~20 `references/*.md` files (see P-C4 tree above).

Each `SKILL.md` follows the progressive-disclosure format:
- 100–160 lines maximum
- Frontmatter: `name`, `description`, `when_to_use`
- Body: core technique (concrete xflux commands with exact flags), quick examples,
  navigation links to `references/`
- At minimum one `references/` file for skills with deep technique content

Skills are written as specialized, concrete xflux knowledge — not generic advice.
Every example includes the exact `xflux image` / `xflux video` / `xgen project`
command the agent would issue.

Example structure for `01-natural-light/SKILL.md` (photographer):
```markdown
# Natural Light Photography

## When to use
Outdoor shoots, window light, golden hour, blue hour — any shoot where
the light source is the sun (direct or indirect).

## Core technique

**Model:** `dev` (20-25 steps, guidance 3.5)
**Preset:** `--preset photographer-golden-hour` (golden hour) or custom

Key prompt vocabulary for natural light quality:
- Diffuse: "overcast sky light, soft diffuse illumination, no hard shadows"
- Golden hour: "golden hour backlight, rim light halo, warm 3200K color temperature"
- Window: "window light from camera-left, soft box equivalent, north-facing studio"
- Blue hour: "blue hour, cool 8000K twilight, ambient street glow"

Quick examples:
  xflux image "woman reading by a window, soft diffuse light" \
    --preset photographer-golden-hour --seed 42
  
  xflux image "landscape, blue hour, cool ambient light" \
    --model dev --steps 20 --guidance 3.5 \
    --width 1920 --height 816

## References
- [Lighting vocabulary](references/lighting-vocabulary.md)
- [Prompt recipes by light source](references/light-source-recipes.md)
```

**Prioritization for first release:** Implement all `SKILL.md` entry points first
(35 files), then add `references/` files for the top 5 highest-value skills:
1. `photographer/01-natural-light/references/` (2 files)
2. `storyboarder/08-agentic-recipes/references/` (1 file: JSON shapes and exit codes)
3. `storyboarder/04-camera-language/references/` (1 file: camera enum tables)
4. `illustrator/02-long-prompt-architecture/references/` (1 file: qwen prompt structure)
5. `storyboarder/02-character-development/references/` (1 file: adjust/approve workflow)

**Acceptance:** `xflux personas install --dry-run` lists all agent and skill files.
`make check` still green (non-Python content doesn't affect linting/mypy/pytest).

---

#### TASK P-6 — `xflux doctor` persona check + final wiring

**Modified files:**
- `src/xgen/cli.py`: add personas section to doctor command output (both Rich and
  `--json` modes)

**Tests:** extend existing doctor tests (likely in `tests/test_config.py` or a new
`tests/test_doctor.py`) to assert the personas section appears in `--json` output.

**Acceptance:** `xflux doctor --json` includes `"personas"` key; reports installed/missing
status for each agent and skill set.

---

### D3. Sign-offs required before build

The following decisions need explicit user confirmation:

1. **Preset YAML schema finalization:** confirm that `width` and `height` as preset-settable
   fields is desired (vs dimension control remaining CLI-only). Dimensions in a preset
   make persona defaults clean but add a new class of "implicit flag" that could surprise
   users.

2. **Package-data mechanism:** confirm the actual build backend (`hatchling` vs `setuptools`)
   and whether non-`.py` files under `src/xgen/` are auto-included, or whether an explicit
   `[tool.hatch.build.targets.wheel]` / `[tool.setuptools.package-data]` stanza is needed.
   Check by running `make build` on a test commit and inspecting `dist/*.whl` contents with
   `python -m zipfile -l dist/xgen-*.whl | grep personas`.

3. **Preset vs theme precedence for style fragments:** confirm the "accumulate" behavior
   (user prompt + theme fragment + preset fragment) is desired vs "last-writer-wins".
   Accumulation is consistent with theme behavior and generally what users expect.

4. **Embedded `theme:` field scope:** confirm whether the `theme:` field in a preset YAML
   should also work with user-authored local themes (in `./themes/`) or only with built-in
   themes. The proposed implementation supports both (uses the same `find_theme` call).

5. **Skill content scope for first release:** confirm whether to ship all 35 `SKILL.md` files
   (full tree) or a minimum viable set (e.g., 4 skills per persona = 12 files) for the first
   tagged release, with remaining skills added incrementally.

6. **`.claude/skills/` gitignore:** confirm adding `.claude/skills/` to `.gitignore` is
   acceptable. This is a one-line change but has the semantic effect of permanently
   uncommitting the entire MPM deployment zone.

### D4. Stack additions

None. `pyyaml>=6.0.3` is already in `pyproject.toml`. All new code is pure Python
(`pathlib`, `pydantic`, `typer`, `shutil`). No new frameworks or third-party libraries.

### D5. Files to add/modify — complete reference

| Action | Path |
|---|---|
| NEW | `src/xgen/presets/__init__.py` |
| NEW | `src/xgen/presets/schema.py` |
| NEW | `src/xgen/presets/loader.py` |
| NEW | `src/xgen/presets/cli.py` |
| NEW | `src/xgen/presets/builtin/<12 preset dirs>/preset.yaml` |
| NEW | `src/xgen/personas/__init__.py` |
| NEW | `src/xgen/personas/cli.py` |
| NEW | `src/xgen/personas/agents/xflux-photographer.md` |
| NEW | `src/xgen/personas/agents/xflux-illustrator.md` |
| NEW | `src/xgen/personas/agents/xflux-storyboarder.md` |
| NEW | `src/xgen/personas/skills/<35 skill dirs>/SKILL.md` |
| NEW | `src/xgen/personas/skills/<5 priority dirs>/references/*.md` |
| NEW | `tests/test_presets.py` |
| NEW | `tests/test_personas_cli.py` |
| MODIFY | `src/xgen/cli.py` (4 changes: preset_app mount, personas_app mount, `--preset` flag, preset resolution block, doctor personas section) |
| MODIFY | `.gitignore` (add `.claude/skills/`) |
| MODIFY | `Makefile` (add `install-personas` target) |
| VERIFY | `pyproject.toml` (package-data for `xgen/personas/**/*` and `xgen/presets/builtin/**/*`) |
| UPDATE | `CLAUDE.md` (add `--preset` to Key modules table; add `xflux personas` to Single-path commands) |
| UPDATE | `docs/usage.md` (add `--preset` to image options table; add `xflux preset` and `xflux personas` sections) |

---

## Appendix: Key codebase anchors for implementers

- **Theme schema to mirror:** `src/xgen/themes/schema.py` — `ThemeSpec`, `ResolvedTheme`
- **Theme loader to mirror:** `src/xgen/themes/loader.py` — `find_theme`, `list_themes`, `_theme_search_roots`
- **Theme CLI to mirror:** `src/xgen/themes/cli.py` — `theme_app` (list/show/validate)
- **Theme resolution in `image()` command:** `src/xgen/cli.py` lines 417–497
  (theme resolution block; `ctx.get_parameter_source` precedence; LoRA collection;
  `_theme_lora_paths` used in `GenerationRequest` at lines 773–775)
- **Project root discovery:** `src/xgen/cli.py` line 421 —
  `from xgen.project.loader import find_project_root`; called at line 432
- **`GenerationRequest` fields a preset can set:** `src/xgen/models.py` —
  `model`, `steps`, `guidance`, `width`, `height`, `lora_paths`, `lora_scales`,
  `style_ref_images`, `redux_strength`, `negative_prompt`
- **Tests to mirror:** `tests/test_themes.py` — schema validation, loader discovery,
  CLI commands, `--theme` integration tests
- **Example theme for reference:** `themes/example-noir/theme.yaml` (style-only,
  no LoRAs or Redux — the simplest valid theme)
- **PyYAML already in deps:** `pyproject.toml` — `pyyaml>=6.0.3`
