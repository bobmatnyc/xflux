# Python API

`xgen` exposes a public, framework-free Python API.  You can call it from scripts,
notebooks, or any Python process — no Typer, Click, or Rich required.

## Quickstart

```python
import xgen

# Text-to-image (default model: "dev")
result = xgen.generate_image("a red fox in snow at golden hour")
print(result.path)          # Path to the saved PNG
print(result.seed)          # Seed used (useful for reproducibility)

# Explicit model and seed
result = xgen.generate_image("a red fox", model="zimage-turbo", seed=42)

# Redux style conditioning
result = xgen.generate_image(
    "a fox in the style of the reference",
    model="dev",
    style_ref=["my_style_ref.png"],
    redux_strength=0.8,
)

# Memory-constrained generation
from xgen.config import AppConfig
cfg = AppConfig(max_rss_gb=40, low_ram=True)
result = xgen.generate_image("a fox", config=cfg)

# Video (mflux keyframe backend)
video = xgen.generate_video("a fox running through snow")
print(video.path)           # Path to the output MP4

# Project pipeline (dry-run)
results = xgen.render_project("/path/to/project", dry_run=True)
for r in results:
    print(r.shot_id, r.status)
```

---

## `generate_image()`

```python
xgen.generate_image(
    prompt: str,
    *,
    model: str | None = None,
    preset: str | None = None,
    theme: str | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    quantize: int | None = None,
    image: str | Path | None = None,
    strength: float | None = None,
    mask: str | Path | None = None,
    style_ref: list[str | Path] | None = None,
    redux_strength: float | None = None,
    control_image: str | Path | None = None,
    controlnet_strength: float | None = None,
    controls: GenerationControls | None = None,
    raw_prompt: bool = False,
    output_dir: str | Path | None = None,
    config: AppConfig | None = None,
) -> ImageResult
```

Generates a single image using the same resolution logic as `xflux image`.

### Parameter precedence (highest to lowest)

1. Explicit keyword arguments (e.g. `steps=10`)
2. `preset` overrides (named preset from `./presets/` or `~/.xgen/presets/`)
3. `theme` values (from `./themes/` or `~/.xgen/themes/`)
4. Model-registry defaults (from `MODEL_REGISTRY[model]`)
5. `AppConfig` global defaults (`XGEN_DEFAULT_STEPS`, etc.)

### Generation modes

The mode is auto-detected from the arguments you provide:

| Arguments supplied | Mode |
|---|---|
| `style_ref=["ref.png"]` | Redux (style conditioning) |
| `image="base.png"`, `mask="mask.png"` | Fill (inpaint) |
| `image="base.png"` (kontext model) | Kontext (image editing) |
| `control_image="canny.png"` | ControlNet |
| (none of the above) | Plain text-to-image |

Modes are mutually exclusive; supplying conflicting arguments raises `InvalidRequestError`.

### Returns

`ImageResult` with:
- `.path` — `Path` to the saved PNG
- `.prompt` — prompt string passed to the model
- `.seed` — integer seed used
- `.model` — model name used
- `.steps` — inference steps used
- `.guidance` — guidance scale used; always a `float` reflecting the effective/configured value (guidance-free models hold the configured default, typically `3.5`)
- `.width` — output image width in pixels
- `.height` — output image height in pixels
- `.generated_at` — ISO-8601 generation timestamp
- `.anatomy_guard` — anatomy guard result or None

### Raises

`xgen.InvalidRequestError` — unknown model, conflicting mode arguments, or other
parameter validation failure.  The message is plain text (no Rich markup).

### Structured controls

`controls` accepts a `GenerationControls` object that injects visual-style parameters
(camera, lighting, colour grade, etc.) into the prompt as a prefix.  All fields are
optional:

```python
from xgen.controls import GenerationControls

result = xgen.generate_image(
    "a red fox in snow",
    controls=GenerationControls(
        shot_size="MCU",
        lighting_style="rembrandt",
        color_grade="teal_orange",
    ),
)
```

See [docs/mcp.md](mcp.md) for the full enum value tables.

### Caveats

**Warnings silently ignored.** Theme and preset resolution warnings — for example,
an embedded theme name referenced by a preset that cannot be found on disk — are
silently discarded in API mode (`on_warning=None`).  Hard failures such as an
unknown model name or conflicting mode arguments still raise `InvalidRequestError`.

**Model caching.** Each `generate_image()` call constructs a fresh generator
instance, which reloads model weights from the HuggingFace cache (~10 GB for
`zimage-turbo`, up to ~100 GB for `qwen`).  For repeated generation with the same
model, reuse a generator directly:

```python
from xgen.generators.image import MFluxImageGenerator
from xgen.models import GenerationRequest
from pathlib import Path

gen = MFluxImageGenerator()
for prompt in prompts:
    req = GenerationRequest(
        prompt=prompt, model="dev", output_dir=Path("outputs")
    )
    result = gen.generate(req)
```

Alternatively, use the CLI `batch` command (`xflux batch prompts.txt`), which
loads the model once and holds it in memory for the entire batch.

---

## `generate_video()`

```python
xgen.generate_video(
    prompt: str,
    *,
    backend: str = "mflux",
    model: str = "zimage-turbo",
    steps: int | None = None,
    frames: int | None = None,
    fps: int | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    image: str | Path | None = None,
    tiling: bool = False,
    no_compile: bool = False,
    raw_prompt: bool = False,
    output_dir: str | Path | None = None,
    config: AppConfig | None = None,
) -> VideoResult
```

Generates a video using either the `mflux` keyframe backend or Wan2.1.

### Backend differences

| `backend` | Model | Default dims | Notes |
|---|---|---|---|
| `"mflux"` | Any image model | 1152×1536 | Generates N keyframes via MFLUX, assembles with ffmpeg |
| `"wan"` | Wan T2V / I2V | 480×272 | Subprocess call to `mlx-video`; needs separate venv |

### Image-to-video (Wan I2V)

Pass `image="source.jpg"` with `backend="wan"` to animate a source image.  The
I2V model is loaded automatically from `XGEN_WAN_I2V_MODEL_DIR`.

```python
video = xgen.generate_video(
    "the scene comes to life",
    backend="wan",
    image="source.jpg",
    width=832,
    height=480,
    tiling=True,   # recommended at ≥832×480
)
```

### Raises

- `xgen.VideoError` — generator failure (missing Wan venv, ffmpeg absent, etc.)
- `xgen.InvalidRequestError` — `backend="mflux"` + `image=...` (unsupported combo)

---

## `render_project()`

```python
xgen.render_project(
    manifest_path: str | Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    shot_ids: list[str] | None = None,
    config: AppConfig | None = None,
) -> list[RenderShotResult]
```

Renders still images for all (or selected) shots in an xgen project manifest.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `manifest_path` | — | Path to `xgen-project.yaml` or the project directory |
| `dry_run` | `False` | Plan without generating any images |
| `force` | `False` | Re-render even if a shot is already cached |
| `shot_ids` | `None` | Render only these shots (default: all planned/stale) |
| `config` | `None` | `AppConfig` override for memory limits, paths, etc. |

### Returns

`list[RenderShotResult]` where each entry has:
- `.shot_id` — shot identifier from the manifest
- `.status` — `"cached"` / `"rendered"` / `"planned"` (dry-run) / `"error"`
- `.still_path` — `Path` to the rendered still, or `None`
- `.cached` — `True` if the generator was NOT called (cache hit)
- `.elapsed_s` — wall-clock seconds for this shot
- `.error` — error message string, or `None`

### Example

```python
import xgen

# Plan the full pipeline without generating anything.
results = xgen.render_project("/path/to/project", dry_run=True)
for r in results:
    print(f"  {r.shot_id}: {r.status}")

# Render specific shots.
results = xgen.render_project(
    "/path/to/project",
    shot_ids=["s01", "s02"],
)

# Force re-render of all shots.
results = xgen.render_project("/path/to/project", force=True)
```

### Raises

`xgen.RenderProjectError` — manifest not found, schema invalid, unknown shot ID,
or other project pipeline error.

---

## Exception hierarchy

```
xgen.XgenError                  # Base class — catch all xgen API errors
├── xgen.InvalidRequestError    # Bad arguments to generate_image() / generate_video()
├── xgen.VideoError             # generate_video() generator failure
└── xgen.RenderProjectError     # render_project() manifest / pipeline error
```

All are subclasses of the built-in `Exception`.

```python
try:
    result = xgen.generate_image("fox", model="nonexistent")
except xgen.InvalidRequestError as e:
    print("Bad request:", e)
except xgen.XgenError as e:
    print("Any other xgen error:", e)
```

---

## AppConfig override

Pass `config=AppConfig(...)` to control memory limits, output directories, and
other global settings without environment variables:

```python
from xgen.config import AppConfig

cfg = AppConfig(
    max_rss_gb=30,
    low_ram=True,
    default_model="zimage-turbo",
    output_dir="/tmp/xgen-out",
)
result = xgen.generate_image("a fox", config=cfg)
```

All `XGEN_*` env vars have `AppConfig` equivalents — see
[docs/configuration.md](configuration.md) for the full list.

---

## Framework-free guarantee

`xgen._api`, `xgen.__init__`, and `xgen.dispatch` contain no imports of
`typer`, `click`, or `rich`.  `import xgen` is safe in headless environments and
automated pipelines.

```python
# Verify at import time that no framework leaked in:
import xgen  # always safe — no CLI framework dependency
```

---

## Public exports (`xgen.__all__`)

```python
xgen.__version__            # "0.2.0"

# Functions
xgen.generate_image         # text-to-image / img2img / Redux / Fill / Kontext / ControlNet
xgen.generate_video         # mflux keyframe or Wan2.1 video
xgen.render_project         # project manifest still pipeline

# Exceptions
xgen.XgenError
xgen.InvalidRequestError
xgen.VideoError
xgen.RenderProjectError

# Types
xgen.AppConfig              # Config; pass as config= to any function
xgen.ImageResult            # Returned by generate_image()
xgen.VideoResult            # Returned by generate_video()

# Controls (import from subpackage)
from xgen.controls import GenerationControls  # structured visual controls
```
