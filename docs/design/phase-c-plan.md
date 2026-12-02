# Phase C Implementation Plan: Python API + CLI Refactor + Publish

**Date:** 2026-06-29
**Scope:** Three binding decisions from the design session —
(1) Python API first, REST later;
(2) cli.py cleanup / refactor;
(3) tagged release + GitHub wheel + keep main current; Homebrew later.

**Safety net:** `make check` = ruff + mypy --strict + pytest (all non-integration tests).
No step in this plan is accepted unless `make check` stays green end-to-end.

---

## Groundwork: What the Codebase Actually Looks Like Today

### cli.py anatomy (1701 lines total)

| Section | Lines | Size |
|---|---|---|
| Imports + module-level config | 1–221 | ~221 |
| `_ThemeOverrideResult` + `_apply_theme_overrides()` | 60–189 | ~130 |
| `_build_effective_config()` | 224–257 | ~34 |
| `_resolve_image_params()` | 260–298 | ~39 |
| `_print_mem_report()` | 301–327 | ~27 |
| `image()` command (flags + implementation) | 329–1101 | **773** |
| `video()` command | 1103–1392 | ~290 |
| `batch()` command | 1395–1468 | ~74 |
| `_invoke_in_process()` | 1476–1503 | ~28 |
| `run()` command | 1506–1701 | ~196 |

### The `image()` command internals (329–1101, 773 lines)

The function has two distinct phases:

**Phase A — flag declarations (329–543, ~214 lines):** Annotated Typer parameters for 20+
flags. These are CLI surface; they stay in `cli.py`.

**Phase B — implementation (544–1101, ~557 lines):** This is the tangled part. Broken down:

| Block | Lines | Description |
|---|---|---|
| Docstring | 544–578 | ~35 |
| Theme resolution | 579–630 | Lazy import + find_theme + `_apply_theme_overrides` |
| Preset resolution | 631–755 | Lazy import + find_preset + embedded theme + 6 ParameterSource guards |
| Redux mode guard | 756–810 | is_redux checks + mutual exclusion |
| Fill mode guard | 811–865 | mask + supports_fill checks |
| Kontext mode guard | 866–908 | supports_kontext checks |
| ControlNet mode guard | 909–954 | control_image + supports_controlnet checks |
| Model name validation | 956–961 | MODEL_REGISTRY lookup |
| Negative prompt merge | 963–972 | theme + preset fragment combine |
| Strength validation | 974–981 | range + requires --image |
| Image/kind contract | 983–996 | edit requires image; t2i + image requires strength |
| Parameter resolution | 998–1001 | `_resolve_image_params()` |
| Config building | 1003–1010 | `_build_effective_config()` |
| GenerationRequest build | 1012–1034 | All fields wired up |
| Dispatch (render_lock) | 1036–1061 | 5-branch if/elif |
| Output (Rich panel / JSON) | 1063–1100 | --json vs human output |
| mem_report | 1099–1100 | Optional MLX stats |

**What's tangled:** Lines 579–1034 (~456 lines) are pure imperative logic that mutates local
variables (`model`, `steps`, `guidance`, `prompt`, `style_ref`, `_theme_lora_paths`, etc.) in
sequence. This block is what the CLI and Python API both need, and it currently only exists
inside a Typer callback.

**What's already clean:** `_apply_theme_overrides()`, `_resolve_image_params()`,
`_build_effective_config()` are already extracted helpers. The dispatch chain (lines 1036–1061)
is correctly ordered and tight. All generators subclass `BaseGenerator[T]` with a single
`generate(req)` method.

### Existing programmatic surface

`src/xgen/generators/` exposes five concrete generators, all accepting
`GenerationRequest -> ImageResult`:

| Generator class | File | Handles |
|---|---|---|
| `MFluxImageGenerator` | `generators/image.py` (443 lines) | t2i, img2img, edit |
| `ReduxImageGenerator` | `generators/redux.py` (205 lines) | Redux style-ref |
| `FillImageGenerator` | `generators/fill.py` (249 lines) | Fill inpainting |
| `KontextImageGenerator` | `generators/kontext.py` (239 lines) | Kontext edit |
| `ControlnetImageGenerator` | `generators/controlnet.py` (263 lines) | ControlNet Canny/upscaler |

`src/xgen/project/orchestrator.py` already provides `render_shot_still`, `render_stills`,
`render_shot_clip`, `render_clips`, and `assemble_film` — the pipeline API exists; it just is
not yet exported from `xgen.__init__`.

### Existing `xgen.__init__.py`

```python
"""xgen — local image & video generation on Apple Silicon via MFLUX/MLX."""
__version__ = "0.1.0"
```

Two lines. No public symbols exported. `import xgen` today gives only `__version__`.

### Build and release state

- `pyproject.toml` version: `0.1.0` (line 3)
- `src/xgen/__init__.py`: `__version__ = "0.1.0"` (line 3)
- `dist/`: `xgen-0.1.0-py3-none-any.whl` and `xgen-0.1.0.tar.gz` exist (previously built)
- Git tags: none (no tag has been created for 0.1.0 release)
- `make build` = `uv build`
- No `make release-*` targets
- No CHANGELOG

---

## PART 1 — Python API Surface

### Design objective

Enable `import xgen` and call generation functions from a Python script or Jupyter notebook
without going through the CLI. The generators already exist; the missing piece is a thin facade
that (a) handles the resolution logic (theme, preset, model defaults, mode detection) that
currently lives inside `cli.py image()`, and (b) exports a stable, documented surface.

**Constraint:** The API must call the SAME resolution code that the CLI calls. Extracting
a shared resolution core in Part 2 is the linchpin — Part 1 is built on top of that.

### Proposed surface (`src/xgen/_api.py`, new file)

```python
# --- High-level functions ---------------------------------------------------

def generate_image(
    prompt: str,
    *,
    # Model selection
    model: str | None = None,        # default: AppConfig().default_model ("dev")
    preset: str | None = None,       # named preset (builtin or project-local)
    theme: str | None = None,        # named theme (project-local or global)
    # Generation parameters (all optional — resolved from model registry + preset/theme)
    steps: int | None = None,
    guidance: float | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    quantize: int | None = None,
    # Generation mode (mutually exclusive; at most one mode active at a time)
    image: str | Path | None = None,           # source image for img2img / edit / fill / kontext
    strength: float | None = None,              # img2img denoising strength (0.0–1.0)
    mask: str | Path | None = None,             # fill inpaint mask
    style_ref: list[str | Path] | None = None,  # Redux style-reference images
    redux_strength: float | None = None,
    control_image: str | Path | None = None,    # ControlNet conditioning image
    controlnet_strength: float | None = None,
    # LoRA
    lora_paths: list[str] | None = None,
    lora_scales: list[float] | None = None,
    # Misc
    raw_prompt: bool = False,
    output_dir: str | Path | None = None,       # default: AppConfig().get_output_dir("images")
    # Config override — pass a custom AppConfig to control memory limits etc.
    config: AppConfig | None = None,
) -> ImageResult: ...


def generate_video(
    prompt: str,
    *,
    backend: str = "mflux",          # "mflux" or "wan"
    model: str = "zimage-turbo",
    frames: int | None = None,
    fps: int | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    image: str | Path | None = None, # Wan I2V source
    tiling: bool = False,
    no_compile: bool = False,
    output_dir: str | Path | None = None,
    config: AppConfig | None = None,
) -> VideoResult: ...


def render_project(
    manifest_path: str | Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    shot_ids: list[str] | None = None,
    config: AppConfig | None = None,
) -> list[RenderShotResult]: ...
```

### `xgen/__init__.py` additions

```python
"""xgen — local image & video generation on Apple Silicon via MFLUX/MLX."""

__version__ = "0.2.0"  # bumped in Part 3

from xgen._api import generate_image, generate_video, render_project

__all__ = [
    "__version__",
    "generate_image",
    "generate_video",
    "render_project",
]
```

All three names become the stable public API. Everything else (generators, config, models,
project internals) remains importable but is considered internal (no stability promise).

### How `generate_image()` maps to existing code

`generate_image()` calls the extracted resolution core (Part 2) then dispatches:

```python
def generate_image(prompt, *, model=None, preset=None, theme=None, ...) -> ImageResult:
    cfg = config or AppConfig()
    apply_model_env(cfg)
    effective_model = model or cfg.default_model

    # Call the shared resolution core (extracted in Part 2):
    req, mode = build_image_request(
        prompt=prompt,
        model=effective_model,
        preset=preset,
        theme=theme,
        steps=steps,
        guidance=guidance,
        width=width or cfg.default_width,
        height=height or cfg.default_height,
        seed=seed,
        quantize=quantize,
        image=image,
        strength=strength,
        mask=mask,
        style_ref=style_ref,
        redux_strength=redux_strength,
        control_image=control_image,
        controlnet_strength=controlnet_strength,
        lora_paths=lora_paths or [],
        lora_scales=lora_scales or [],
        raw_prompt=raw_prompt,
        output_dir=Path(output_dir) if output_dir else cfg.get_output_dir("images"),
        config=cfg,
        # No ParameterSource — API callers don't need that; None = "not explicitly set"
        explicit_model=model is not None,
        explicit_steps=steps is not None,
        explicit_guidance=guidance is not None,
        explicit_theme=theme is not None,
        explicit_width=width is not None,
        explicit_height=height is not None,
    )

    with render_lock(cfg):
        return _dispatch_image(req, mode, cfg)
```

**No ParameterSource.** The CLI uses `ctx.get_parameter_source()` to distinguish "user passed this
flag" from "Typer used the default". The Python API uses explicit `bool` flags instead:
`explicit_model = model is not None`. The resolution core accepts both conventions (it already
receives the precedence decisions as simple booleans).

### Model caching across calls

The generators carry an instance-level `_model_cache`. Callers who want to reuse the cached
model across multiple calls should create a generator explicitly and call `.generate()` directly:

```python
from xgen.generators.image import MFluxImageGenerator
from xgen.models import GenerationRequest

gen = MFluxImageGenerator()
for prompt in prompts:
    req = GenerationRequest(prompt=prompt, model="dev", ...)
    result = gen.generate(req)
```

`generate_image()` creates a fresh generator each call. This is the right default for scripting
(no shared state surprise); document the direct-generator path for batch use cases.

### Memory flags

`AppConfig` is the mechanism:

```python
from xgen.config import AppConfig
cfg = AppConfig(max_rss_gb=70, low_ram=True)
result = xgen.generate_image("a fox", config=cfg)
```

All `XGEN_*` env vars still work. `config=` lets scripts override without mutating the
environment.

### Return types

`ImageResult` and `VideoResult` are Pydantic models already in `src/xgen/models.py`.
`RenderShotResult` is a dataclass in `src/xgen/project/orchestrator.py`. All three are stable
and already used by existing tests.

### Error handling

Raise Python exceptions, not `typer.Exit`. The resolution core must be refactored to raise
`ValueError` (bad model, invalid mode combination) and `RuntimeError` (missing resources like
wan venv) instead of calling `rprint` + `raise typer.Exit`. The CLI wrapper catches these and
converts them to Rich error output + exit code 1.

### Presets and themes applied programmatically

```python
# Apply a preset — same resolution logic as --preset
result = xgen.generate_image("a portrait", preset="photographer-studio-portrait")

# Apply a theme
result = xgen.generate_image("a portrait", theme="example-noir")

# Combine (same precedence as CLI: explicit params > preset > theme)
result = xgen.generate_image("a portrait", model="dev", preset="photographer-studio-portrait")
```

Resolution uses the same `find_preset()` / `find_theme()` loaders with the same search order
(project-local → global → builtin). `project_root` defaults to `Path.cwd()`.

### Stability and experimental marking

- `generate_image`, `generate_video`, `render_project`: **stable** (in `__all__`, documented)
- Direct generator access (`xgen.generators.image.MFluxImageGenerator`): **internal** (not in
  `__all__`; importable but no API stability promise)
- The resolution core (`xgen._api.build_image_request`): **internal** (prefixed `_`)
- REST API: explicitly out of scope for Phase C. Document the path but don't implement it.

**Needs sign-off:** Is the flat-function shape (`generate_image(...)`) preferred over a
class-based facade (`client = xgen.Client(config=...); client.image(...)`)?
The flat-function shape is simpler for scripting; a class groups state (config, model cache).
Current recommendation: flat functions for Phase C; class facade is a Phase D addition.

---

## PART 2 — CLI Refactor

### Guiding principles

1. **Behavior-preserving:** every test that passes before must pass after each step.
   `make check` is the gate.
2. **Incremental:** each step is a standalone PR that can be reviewed and reverted independently.
3. **Low to high risk:** extract pure helpers first; move stateful/complex logic last.
4. **No CLI flag changes:** user-visible flags, defaults, and help text are frozen.

### Step 1: Extract `build_image_request()` — the linchpin (Medium-High)

**What:** Create `src/xgen/request_builder.py` and move lines 579–1034 of `cli.py image()`
into a new function `build_image_request()`. The CLI calls it; the Python API calls it.

**Why first:** This is the step that enables Part 1. Nothing else in Phase C is blocked on
anything else.

**New file:** `src/xgen/request_builder.py`

```python
"""Shared resolution core: converts raw CLI/API args into (GenerationRequest, GenerationMode).

Why: Both the CLI image() command and the Python API generate_image() need identical
     resolution semantics (theme, preset, mode guards, parameter resolution). Centralising
     here prevents them from drifting apart.
What: build_image_request() is the single entry point. It returns a fully validated
     GenerationRequest and a GenerationMode literal.
     Raises ValueError for invalid combinations (unknown model, mutual exclusions, bad ranges).
     Raises RuntimeError for missing resources.
     Never calls typer.Exit or rprint — callers handle presentation.
"""

from __future__ import annotations
from pathlib import Path
from typing import Literal

from xgen.config import AppConfig
from xgen.models import GenerationRequest

GenerationMode = Literal["t2i", "img2img", "redux", "fill", "kontext", "controlnet"]

def build_image_request(
    prompt: str,
    model: str,
    # ... (all the parameters that image() resolves today)
    config: AppConfig,
    # Explicit-flag booleans for ParameterSource semantics:
    explicit_model: bool = False,
    explicit_steps: bool = False,
    explicit_guidance: bool = False,
    explicit_theme: bool = False,
    explicit_width: bool = False,
    explicit_height: bool = False,
) -> tuple[GenerationRequest, GenerationMode]:
    ...
```

**What moves in:**
- Theme resolution (lines 579–630): the `find_theme` / `_apply_theme_overrides` calls
- Preset resolution (lines 631–755): the `find_preset` + embedded theme + 6 ParameterSource guards
- Redux mode guard (lines 756–810)
- Fill mode guard (lines 811–865)
- Kontext mode guard (lines 866–908)
- ControlNet mode guard (lines 909–954)
- Model name validation (lines 956–961)
- Negative prompt merge (lines 963–972)
- Strength validation (lines 974–981)
- Image/kind contract (lines 983–996)
- `_resolve_image_params()` call (lines 998–1001)
- `GenerationRequest` construction (lines 1012–1034)

**What stays in `cli.py image()`:**
- All flag declarations (lines 329–543) — Typer surface, not moveable
- `_build_effective_config()` call (lines 1003–1010) — config building (CLI-specific; API passes
  config directly)
- The `render_lock` dispatch block (lines 1036–1061)
- The Rich panel / JSON output (lines 1063–1100)
- The translation from `click.core.ParameterSource` to the `explicit_*` booleans that
  `build_image_request()` accepts

**ParameterSource bridge (critical detail):**
```python
# In cli.py image(), before calling build_image_request():
explicit_model   = ctx.get_parameter_source("model")   != click.core.ParameterSource.DEFAULT
explicit_steps   = ctx.get_parameter_source("steps")   != click.core.ParameterSource.DEFAULT
explicit_guidance = ctx.get_parameter_source("guidance") != click.core.ParameterSource.DEFAULT
explicit_theme   = ctx.get_parameter_source("theme_name") != click.core.ParameterSource.DEFAULT
explicit_width   = ctx.get_parameter_source("width")   != click.core.ParameterSource.DEFAULT
explicit_height  = ctx.get_parameter_source("height")  != click.core.ParameterSource.DEFAULT
```

**Error contract:** inside `build_image_request()`, replace every `rprint(...); raise typer.Exit`
with `raise ValueError(...)`. The CLI wrapper catches `ValueError` in a try/except block around
the call and does `rprint(f"[red]Error:[/red] {e}"); raise typer.Exit(code=1)`.

**Tests:** The extraction enables the first pure-Python unit tests of the resolution logic
without going through CliRunner. Write tests in `tests/test_request_builder.py`.

**Size estimate:** `request_builder.py` will be ~250–300 lines. `cli.py image()` drops from 773
to ~350 lines. Net: `cli.py` shrinks by ~420 lines.

**Risk:** Medium. This is a non-trivial move because the theme/preset resolution mutates several
local variables. The key discipline: move the code exactly (no logic changes), add a try/except
wrapper in `cli.py`, run `make check`. If any CLI test fails it is a mechanical error in the
ParameterSource bridge, not a logic error.

---

### Step 2: Extract `_dispatch_image()` helper (Low)

**What:** Extract the dispatch block (lines 1036–1061) from `cli.py image()` into a module-level
helper `_dispatch_image(req, mode, config) -> ImageResult`.

**Why:** The Python API also needs to call this. It is a pure 5-branch if/elif that constructs
the right generator and calls `.generate(req)`. No business logic.

```python
def _dispatch_image(req: GenerationRequest, mode: GenerationMode, config: AppConfig) -> ImageResult:
    with render_lock(config):
        if mode == "redux":
            return ReduxImageGenerator(config=config).generate(req)
        elif mode == "fill":
            return FillImageGenerator(config=config).generate(req)
        elif mode == "kontext":
            return KontextImageGenerator(config=config).generate(req)
        elif mode == "controlnet":
            return ControlnetImageGenerator(config=config).generate(req)
        else:
            return MFluxImageGenerator(config=config).generate(req)
```

**Size estimate:** ~15 lines. `cli.py` shrinks by another ~26 lines.

**Risk:** Very low. Pure mechanical extraction. The render_lock context manager wraps the whole
block.

---

### Step 3: Add `src/xgen/_api.py` and update `__init__.py` (Medium)

**What:** Create `src/xgen/_api.py` with `generate_image()`, `generate_video()`, and
`render_project()`. Update `src/xgen/__init__.py` to export them.

**Dependencies:** Steps 1 and 2 must be complete.

**Implementation sketch for `generate_image()`:** Calls `build_image_request()` and
`_dispatch_image()`. No Typer, no Rich, no Click.

**Implementation sketch for `generate_video()`:** Constructs `GenerationRequest` for video path;
calls `SimpleFrameVideoGenerator` or `WanVideoGenerator` directly (both already have a clean
`generate(req)` interface).

**Implementation sketch for `render_project()`:** Thin wrapper around
`project.orchestrator.render_stills(manifest, config=config, ...)`.

**Tests:** `tests/test_api.py` — smoke tests using mocked generators (no mflux).

**Risk:** Low if Steps 1 and 2 are done cleanly. Medium if `build_image_request()` still has
hidden Typer coupling.

---

### Step 4: Optional — split image sub-app to `cli_image.py` (Low priority)

**What:** Move the `image()` Typer command (still ~350 lines after Step 1) to
`src/xgen/cli_image.py` and import it in `cli.py`. This keeps `cli.py` as a thin router.

**Why:** `cli.py` after Step 1 will be ~1280 lines. Moving the `image` command drops it to
~1000. Useful if more commands are added.

**Risk:** Very low — pure mechanical move. Typer `app.command()` works identically when the
function is defined in another module and imported.

**Recommendation:** Defer until after Part 3 ships (release comes first). Assess whether
`cli.py` at ~1280 lines is still a problem.

---

### What NOT to change in the refactor

- Do not change any flag name, default value, or help text.
- Do not change any error message visible to users.
- Do not change output format (Rich panel or JSON shape).
- Do not change `_apply_theme_overrides()`, `_resolve_image_params()`, or
  `_build_effective_config()` — they are already clean and tested.
- Do not change the `video()`, `batch()`, or `run()` commands in this phase (they are well-scoped
  and do not benefit from the resolution core extraction).

---

## PART 3 — Publish

### Current version

`0.1.0` in `pyproject.toml` (line 3) and `src/xgen/__init__.py` (line 3).
No git tag exists. A wheel (`xgen-0.1.0-py3-none-any.whl`) is in `dist/` from a prior
`make build` run but was never released.

### Proposed next version

**Recommend `0.2.0`** (needs user sign-off).

Rationale: since the implicit 0.1.0 baseline, the feature set expanded substantially:
img2img, Redux style-ref, ControlNet (Canny + upscaler), FLUX Fill, FLUX Kontext, named themes
registry, presets system, persona agents, `--theme` / `--preset` flags. These are backward-compatible
additions, not a rewrite — no flag or API breaks — which maps to a minor version bump under
SemVer. If you prefer `0.1.1` (patch) or `1.0.0` (signal of intentional stability), flag it.

### Two-location version update (always both together)

```
pyproject.toml        line 3:  version = "0.2.0"
src/xgen/__init__.py  line 3:  __version__ = "0.2.0"
```

Keep them in sync manually; a single-source solution is a Phase D quality-of-life item.

### Exact release process

```bash
# 1. Ensure main is clean and tests pass
git checkout main
git pull
make check

# 2. Bump version in both files
#    Edit pyproject.toml   → version = "0.2.0"
#    Edit src/xgen/__init__.py → __version__ = "0.2.0"

# 3. Commit the version bump
git add pyproject.toml src/xgen/__init__.py
git commit -m "chore: bump version to 0.2.0"

# 4. Tag the release
git tag -a v0.2.0 -m "Release v0.2.0"

# 5. Build the wheel (drops into dist/)
make build
# produces dist/xgen-0.2.0-py3-none-any.whl and dist/xgen-0.2.0.tar.gz

# 6. Push commit + tag
git push origin main
git push origin v0.2.0

# 7. Create GitHub release with wheel attached
gh release create v0.2.0 \
  --title "xgen v0.2.0" \
  --notes-file CHANGELOG.md \
  dist/xgen-0.2.0-py3-none-any.whl \
  dist/xgen-0.2.0.tar.gz
```

### CHANGELOG recommendation

No CHANGELOG exists today. Add one. A minimal `CHANGELOG.md` at repo root following
[Keep a Changelog](https://keepachangelog.com/) format is sufficient for this project's audience.

**Proposed initial entry (needs user review before publish):**

```markdown
# Changelog

## [0.2.0] — 2026-06-29

### Added
- Python API: `import xgen; xgen.generate_image(...)` (Part 1)
- CLI refactor: shared resolution core; cleaner `cli.py` (Part 2)
- FLUX Redux style-reference conditioning (`--style-ref`, `--redux-strength`)
- Image-to-image partial denoising (`--image` + `--strength` on t2i models)
- ControlNet Canny / upscaler conditioning (`--control-image`, `--controlnet-strength`)
- FLUX Fill inpainting (`--model dev-fill`, `--mask`)
- FLUX Kontext instruction editing (`--model dev-kontext`)
- Named themes registry (`--theme`, `xgen theme list/show`)
- Presets system (`--preset`, `xgen preset list/show`)
- Persona agents for creative generation

## [0.1.0] — initial release

- Text-to-image via MFLUX (dev, schnell, zimage-turbo, qwen, ideogram, qwen-edit)
- Video via keyframe assembly (mflux) and Wan2.1 (wan backend)
- Batch generation
- Project/pipeline pipeline (xgen project render)
- Memory management (--max-memory, --max-rss, --low-ram)
- Anatomy guard with auto-retry
```

### `make release` target recommendation

Add to Makefile (optional convenience, not blocking):

```makefile
release:         ## Tag, build, and publish a GitHub release (requires gh auth)
	@echo "Version: $(shell grep '^version' pyproject.toml | head -1 | cut -d'"' -f2)"
	@read -p "Confirm release? [y/N] " confirm && [ "$$confirm" = "y" ]
	uv build
	$(eval VERSION := $(shell python -c "import xgen; print(xgen.__version__)"))
	git tag -a v$(VERSION) -m "Release v$(VERSION)"
	git push origin main
	git push origin v$(VERSION)
	gh release create v$(VERSION) \
	  --title "xgen v$(VERSION)" \
	  --notes-file CHANGELOG.md \
	  dist/xgen-$(VERSION)-py3-none-any.whl \
	  dist/xgen-$(VERSION).tar.gz
```

### Homebrew — explicitly out of scope for Phase C

The typical Homebrew path for a Python wheel:

1. Publish the release to GitHub (done above).
2. Create a Homebrew formula in either your personal tap (`homebrew-tap`) or submit to
   `homebrew-core` once the project has PyPI presence.
3. Formula installs via `pip install xgen==$(version)` inside a virtualenv managed by Homebrew.

The project needs PyPI publication before a clean Homebrew formula is possible. PyPI is Phase D.
Homebrew is Phase E.

---

## PART 4 — Recommended Sequencing as PRs

### Dependency graph

```
Step 1: extract build_image_request()
  └→ Step 2: extract _dispatch_image()
       └→ Step 3: add _api.py + update __init__.py
            └→ Part 3: version bump + release
```

Step 4 (cli_image.py split) is independent and can be done at any time after Step 1.

### PR breakdown

---

#### PR C-1: Extract `build_image_request()` (the linchpin)

**Branch:** `feat/request-builder`
**Files touched:**
- `src/xgen/request_builder.py` (new, ~280 lines)
- `src/xgen/cli.py` (lines 579–1034 replaced with call + try/except bridge, ~-420 lines)
- `tests/test_request_builder.py` (new, cover mode detection and guard logic)

**Must NOT break:**
- All existing CLI tests in `tests/test_cli.py` (no flag changes, no output changes)
- All existing `make check` tests

**Review gate:** Run `make check`. Spot-check that `xflux image "a fox" --help` output is
identical before and after.

**Estimated size:** ~420 lines removed from cli.py, ~280 lines added to request_builder.py,
~100 lines of new tests.

---

#### PR C-2: Extract `_dispatch_image()`

**Branch:** `refactor/dispatch-helper`
**Files touched:**
- `src/xgen/cli.py` (extract ~26 lines into module-level function, net ~0 change)

**Must NOT break:** All existing tests.

**Estimated size:** ~15 lines moved, no net change. Trivial PR; can be squashed into C-1 if
preferred.

---

#### PR C-3: Python API (`_api.py` + `__init__.py`)

**Branch:** `feat/python-api`
**Files touched:**
- `src/xgen/_api.py` (new, ~150 lines)
- `src/xgen/__init__.py` (add imports + `__all__`)
- `tests/test_api.py` (new, ~100 lines smoke tests with mocked generators)

**Must NOT break:** All existing tests. The `__init__.py` change must not import any heavy dep
at module level (preserves fast `xgen --help`).

**Estimated size:** ~250 lines added, net-new functionality.

---

#### PR C-4: Publish — version bump + CHANGELOG + release

**Branch:** `chore/release-0.2.0` (or commit directly to main — see CLAUDE.md exemption)
**Files touched:**
- `pyproject.toml` (version bump)
- `src/xgen/__init__.py` (version bump)
- `CHANGELOG.md` (new)
- `Makefile` (optional: add `release` target)

**Actions after merge:**
```bash
make build
git tag -a v0.2.0 -m "Release v0.2.0"
git push origin main && git push origin v0.2.0
gh release create v0.2.0 --title "xgen v0.2.0" --notes-file CHANGELOG.md \
  dist/xgen-0.2.0-py3-none-any.whl dist/xgen-0.2.0.tar.gz
```

**Must NOT break:** The release process is additive and non-destructive.

---

#### PR C-5 (optional, deferred): Split `cli_image.py`

**Branch:** `refactor/cli-image-split`
**Files touched:**
- `src/xgen/cli_image.py` (new, ~350 lines — the image() command)
- `src/xgen/cli.py` (import cli_image, remove image() definition)

**When:** After C-4 ships. Only needed if `cli.py` size remains a pain point post-refactor.

---

### Which part first and why

**Correct order: C-1 → C-2 → C-3 → C-4.**

1. **C-1 first** because the Python API (C-3) cannot share the resolution logic until it is
   extracted. C-1 is also the PR with the most test coverage benefit — pure Python unit tests
   of the resolution core, no CliRunner needed.

2. **C-2 after C-1** because `_dispatch_image()` is trivial and its extraction is only clean
   once the resolution core is out of `cli.py`.

3. **C-3 after C-2** because `generate_image()` needs both `build_image_request()` and
   `_dispatch_image()`.

4. **C-4 last** so the release captures all Phase C work (API + refactor) in one tagged release.
   Publishing a half-complete Phase C as 0.2.0 wastes a version number.

5. **C-5 deferred** — optional quality-of-life. Does not affect users or the API.

---

## Items Requiring User Sign-Off

| Item | Options | Recommendation |
|---|---|---|
| Next version number | `0.1.1` (patch) / `0.2.0` (minor) / `1.0.0` (stability signal) | **0.2.0** |
| Python API shape | Flat functions vs class facade (`xgen.Client`) | **Flat functions** for C; class in Phase D |
| CHANGELOG | Add now / skip / use GitHub releases only | **Add CHANGELOG.md** |
| `make release` target | Add to Makefile / document as manual steps | **Add Makefile target** |
| C-5 cli_image.py split | Do in Phase C / defer to Phase D / skip forever | **Defer** |
| PyPI publish | Phase C / Phase D / never | Recommend **Phase D** (after Homebrew assessment) |

---

## Appendix: Example Usage Snippets for Docs

```python
import xgen

# Minimal — text to image
result = xgen.generate_image("a red fox in snow at golden hour")
print(result.path)   # ~/xflux/output/2026-06-29/images/a-red-fox_dev_42_20260629T142335.png

# With model + seed
result = xgen.generate_image("a red fox", model="zimage-turbo", seed=42)

# Redux style conditioning
result = xgen.generate_image(
    "a red fox in the style of the reference",
    model="dev",
    style_ref=["my_style_ref.png"],
    redux_strength=0.8,
)

# ControlNet Canny
result = xgen.generate_image(
    "a red fox",
    model="dev-controlnet-canny",
    control_image="edge_map.png",
    controlnet_strength=0.9,
)

# Fill inpainting
result = xgen.generate_image(
    "blue sky",
    model="dev-fill",
    image="photo.png",
    mask="sky_mask.png",
)

# Kontext instruction edit
result = xgen.generate_image(
    "make it night time",
    model="dev-kontext",
    image="daytime_photo.png",
)

# Preset
result = xgen.generate_image(
    "a portrait of a woman",
    preset="photographer-studio-portrait",
)

# Memory-constrained generation
from xgen.config import AppConfig
cfg = AppConfig(max_rss_gb=40, low_ram=True)
result = xgen.generate_image("a fox", config=cfg)

# Video
video = xgen.generate_video(
    "a fox running through a snowy forest",
    backend="wan",
    width=832,
    height=480,
    tiling=True,
)
print(video.path)

# Project pipeline render
from xgen.project.orchestrator import RenderShotResult
results = xgen.render_project("xgen-project.yaml", dry_run=True)
for r in results:
    print(r.shot_id, r.status)
```
