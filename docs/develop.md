# Photo Develop & Retouch

`xflux photo develop` is a hybrid RAW-develop pipeline: **deterministic** photo
ops (crop, white balance, dehaze, sharpen) composed with **generative** object
removal (FLUX Fill / FLUX Kontext), a **generative AI-enhance** pass
(SeedVR2 faithful upscale, or an honest creative img2img re-render), and a
**synthetic depth-of-field** pass (Apple Depth Pro — see
[Synthetic depth-of-field](#synthetic-depth-of-field-aperture) below). Runs
locally — same MFLUX/MLX stack as `xflux image`/`xflux video`, with no provider calls.

```bash
uv run xgen photo develop photo.CR2 --wb-auto --dehaze 0.3 --json
```

---

## RAW input support

Supported RAW containers: `.cr2 .nef .arw .dng .raf .orf` (case-insensitive),
decoded via `rawpy` (LibRaw). Standard rasters (`.png .jpg .jpeg .tif .tiff`)
are opened directly with Pillow — no RAW decode step.

**Decode-in, raster-out is one-way.** RAW files carry a demosaiced sensor
mosaic, per-camera white-balance metadata, and (often) a wider dynamic range
than any 8/16-bit raster container can hold. `develop` decodes the RAW file
once (`rawpy`, camera white balance, no auto-brightness — deterministic, not
scene-adaptive), applies every requested op against that decoded buffer, and
writes a standard raster (PNG/JPEG/TIFF16). There is no path back from the
output raster to the original RAW mosaic — treat the RAW source as the only
authoritative copy and re-run `develop` from it if you need different
parameters, rather than re-developing the output.

`rawpy` is imported lazily inside the decode step, never at import time —
`xflux photo develop --help` works offline with neither `rawpy` nor `mflux`
installed.

---

## The hybrid engine

Ops run in a **fixed order** so the same `DevelopSpec` always produces the
same pipeline shape (only pixel values differ across models/seeds):

```
decode/open → crop → white balance → dehaze → [generative removal] →
  defringe → clarity → tone → vibrance → [AI enhance] → acutance → sharpen →
  [aperture] → encode
```

- **Deterministic ops** (crop, white balance, dehaze, the five "lens upgrade"
  ops, sharpen) are plain NumPy transforms — no model weights, no GPU,
  sub-second.
- **Generative removal** re-encodes the current buffer to a scratch PNG and
  routes through the same FLUX Fill (`--remove-mask`) or FLUX Kontext
  (`--remove`) generators used by `xflux image --mask` / `--model
  dev-kontext`, inheriting the render lock, in-process model cache, and
  memory limits for free. This is why removal needs a
  `--model dev-fill`/`dev-kontext`-sized amount of GPU memory (~34 GB) even
  though the rest of the pipeline is nearly free.
- **AI enhance** (`--enhance`) is a second, independent generative pass: by
  default it runs mflux's **SeedVR2-3B** faithful diffusion upscaler
  (`--upscale`/`--softness`/`--enhance-blend`) — see [Generative AI enhance](#generative-ai-enhance-seedvr2-faithful-upscale)
  below. It can run in the same pipeline as removal (two sequential
  generative passes) and is intentionally the one step that **changes the
  output resolution**.
- **Aperture** (`--aperture`) is a third, independent model-backed pass —
  Apple Depth Pro depth estimation, then a pure numpy/Pillow blur, no
  diffusion — that runs **last**, after sharpen, as a final optical effect
  on the finished image. See
  [Synthetic depth-of-field](#synthetic-depth-of-field-aperture) below.

Only one of `--remove-mask` or `--remove` may be set per run (mutually
exclusive — enforced by `DevelopSpec`, not just documented convention).

---

## Default strengths (`/improve` web page only)

Every **programmatic** surface — the CLI, `POST /v1/develop`, and the MCP
`develop_photo` tool — defaults every one of these ops to **off** (`None`). A
bare `xflux photo develop photo.jpg` or an empty `spec` is a decode/encode
no-op, and stays that way; nothing below applies to those callers.

The **web Improve page** (`/improve`) is different: it deliberately pre-enables
a light treatment so a first-time user who drops a photo and clicks Develop
gets a subtly better image rather than a no-op pass. Those defaults live in the
client (`src/xgen/lightbox/static/improve.js`) and are pinned by
`tests/test_serve_improve_defaults.py`:

| Op | Default | On by default? |
|---|---|---|
| `wb_auto` | on | yes |
| `dehaze` | 0.15 | yes |
| `sharpen` | 0.2 | yes |
| `defringe` | 0.2 | no — "Lens upgrade" is opt-in |
| `clarity` | 0.1 | no — "Lens upgrade" is opt-in |
| `tone` | 0.1 | no — "Lens upgrade" is opt-in |
| `vibrance` | 0.1 | no — "Lens upgrade" is opt-in |
| `acutance` | 0.2 | no — "Lens upgrade" is opt-in |

The five "Lens upgrade" values are what the **Apply tuned defaults** button
writes into the sliders; crop, generative removal, and AI enhance all start off.

The AI-enhance controls are **not** in this table because the page no longer
overrides the server on any of them: its Softness slider ships at `0` and its
Plain-upscale blend slider at `50%` — exactly `DevelopSpec`'s own defaults (see
[Generative AI enhance](#generative-ai-enhance-seedvr2-faithful-upscale)), and
`buildSpec()` omits each field entirely while it sits at that value. Before
#119 the page shipped `softness = 0.18` and sent it on every run, which
silently pre-downsampled the input by `2.26x` before SeedVR2 ever saw it.
A session saved by that older page is not honoured on this one point: a
restored softness of exactly `0.18` is treated as the old shipped default (not
a value you chose) and dropped back to `0`. Any other saved softness is
restored verbatim.

These strengths are deliberately gentle — they were lowered after a measurement
pass showed the previous ones (dehaze 0.35, clarity 0.25, tone 0.2, acutance
0.4) cost real fine detail and introduced visible edge rim.

### Reset to defaults

The page **remembers your last session's settings** in IndexedDB and restores
them on your next visit, so what you see after your first visit is your own
last state, not this table. That is deliberate — a slider you moved to 0.30
still reads 0.30 tomorrow — but it means a returning user keeps the strengths
that shipped the day they first opened the page, and keeps Lens upgrade or AI
enhance switched on for good once either was ticked even once.

**Reset to defaults**, at the right-hand end of the develop-settings toolbar,
is the way back to this table. One click restores both halves of the shipped
state — which ops are on (white balance and dehaze/sharpen on; Lens upgrade,
AI enhance and Remove object off) and every strength — and writes that over
the saved settings, so it survives the next reload. Quality goes back to the
`default_quality` you configured on the Settings page, not a hardcoded value.

It resets settings only. Your loaded photo, staged crop, current result, and
any develop job still running are untouched, which is why it does not ask for
confirmation.

---

## CLI usage

```bash
# Auto white balance + mild dehaze, JSON output for agents
uv run xflux photo develop photo.CR2 --wb-auto --dehaze 0.3 --json

# Centre-crop to 16:9 and sharpen, custom output directory
uv run xflux photo develop photo.CR2 --crop-aspect 16:9 --sharpen 1.0 -o ./out

# Exact crop box (left, top, right, bottom in pixels)
uv run xflux photo develop photo.png --crop 100,50,1900,1050

# Generative removal via free-text instruction (FLUX Kontext)
uv run xflux photo develop photo.png --remove "remove the trash can" --format jpeg

# Generative removal via mask (FLUX Fill) with a custom fill prompt
uv run xflux photo develop photo.png --remove-mask mask.png \
  --remove-prompt "clean pavement, seamless"

# Manual white balance shift
uv run xflux photo develop photo.CR2 --wb-temp 8 --wb-tint -3

# Faithful AI detail enhancement (SeedVR2), 2x upscale
uv run xflux photo develop photo.png --enhance --upscale 2x

# ... keeping more of the AI's own detail (less blend back to a plain upscale)
uv run xflux photo develop photo.png --enhance --upscale 2x --enhance-blend 0.25

# Synthetic depth-of-field: blur everything behind the nearest subject
uv run xflux photo develop photo.png --aperture 0.6
```

### Flags

| Flag | Type | Default | Notes |
|---|---|---|---|
| `source` (positional) | path | — | RAW or standard image file |
| `--crop` | `L,T,R,B` | none | Exact crop box in pixels. Mutually exclusive with `--crop-aspect`. |
| `--crop-aspect` | `W:H` | none | Centre-crop to an aspect ratio (e.g. `16:9`). Mutually exclusive with `--crop`. |
| `--wb-temp` | float | `0.0` | White balance temperature shift; `0.0` = no-op. |
| `--wb-tint` | float | `0.0` | White balance tint shift; `0.0` = no-op. |
| `--wb-auto` / `--no-wb-auto` | bool | off | Gray-world auto white balance. |
| `--dehaze` | float | none | Dehaze strength `0.0`–`1.0`. Omitted/`0.0` = no-op. |
| `--sharpen` | float | none | Unsharp-mask amount. Omitted/`0.0` = no-op. |
| `--remove-mask` | path | none | FLUX Fill: white=regenerate, black=preserve. Mutually exclusive with `--remove`. Must exactly match the post-crop working image size — see below. |
| `--remove` | text | none | FLUX Kontext free-text instruction (e.g. `"remove the trash can"`). Mutually exclusive with `--remove-mask`. |
| `--remove-prompt` | text | none | Custom fill prompt for `--remove-mask` mode (default: a neutral background-fill prompt). |
| `--enhance` / `--no-enhance` | bool | off | Faithful AI detail enhancement via SeedVR2 (see [Generative AI enhance](#generative-ai-enhance-seedvr2-faithful-upscale)). |
| `--upscale` | `<int>` \| `<N>x` | `2x` | SeedVR2 target resolution (pixel count or scale factor). Only used with `--enhance`. |
| `--softness` | float | `0.0` | SeedVR2 **input pre-downsample**, `0.0`–`1.0` (mapped to a `1x`–`8x` bicubic round-trip *before* the model sees the photo). Higher = less source detail reaches the model. Only used with `--enhance`. |
| `--text-guard` / `--no-text-guard` | bool | on | Text/fine-detail-preservation guard for the faithful SeedVR2 pass — see [Generative AI enhance](#generative-ai-enhance-seedvr2-faithful-upscale). Only used with `--enhance`. |
| `--enhance-blend` | float | `0.5` | How far to pull the AI-enhanced result back toward a plain upscale of the source, `0.0`–`1.0`. `0.0` = raw SeedVR2. Only used with `--enhance`. |
| `--aperture` | float | `0.0` | Synthetic depth-of-field strength `0.0`–`1.0`; `0.0` = off. See [Synthetic depth-of-field](#synthetic-depth-of-field-aperture). |
| `--format` | `png`\|`tiff16`\|`jpeg` | `png` (`XGEN_DEVELOP_DEFAULT_FORMAT`) | Output container. `tiff16` is incompatible with removal/AI-enhance — see below. |
| `--jpeg-quality` | int | `95` (`XGEN_DEVELOP_JPEG_QUALITY`) | Only used with `--format jpeg`. |
| `-o`, `--output` | path | dated dir under `XGEN_OUTPUT_DIR` | Output directory (`.../develop/`). |
| `--json` | flag | off | Emit machine-readable JSON instead of a Rich panel. |

### Validation guards

`DevelopSpec` enforces these invariants — violations exit **1** with a clear
error, never a raw traceback:

- `--crop` and `--crop-aspect` are mutually exclusive.
- `--remove-mask` and `--remove` are mutually exclusive.
- `--format tiff16` cannot be combined with `--remove-mask`/`--remove` or
  `--enhance` (FLUX Fill/Kontext, SeedVR2, and the img2img "creative" mode
  are all 8-bit models; silently downgrading a requested 16-bit output
  would be surprising — the pipeline refuses instead).
- `--remove-mask` must be a file that exists (checked before any model
  loads) and its pixel dimensions must exactly match the **post-crop**
  working image — removal runs after crop/white-balance/dehaze, so a mask
  drawn against the original source can silently misalign with the working
  buffer. A mismatch raises a clear error rather than resizing the mask.

### Hi-res removal limitation

FLUX Fill/Kontext are **not tiled**. When the source's largest edge exceeds
1536 px, generative removal downscales to 1536 px (rounded to a multiple of
16) before dispatch and logs a warning — the removed/replaced region comes
back at a lower resolution than the source. This is the accepted v1 policy
(downscale-and-accept); tiling to preserve full resolution through removal is
a tracked follow-up, not yet implemented. Deterministic ops (crop, white
balance, dehaze, sharpen) have no such limit — only the generative-removal
step is capped.

---

## Generative AI enhance (SeedVR2 faithful upscale)

`--enhance` (CLI) / `ai_enhance=true` (Python API / REST) turns on a second,
independent generative pass with two modes (`ai_enhance_mode`,
Python/REST-only — the CLI always uses the default "faithful" mode):

- **`"faithful"` (default)** — mflux's **SeedVR2-3B** diffusion upscaler. A
  head-to-head bake-off against a Flux ControlNet upscaler and a
  dev-kontext instruction-edit showed SeedVR2 preserving both interlocked
  hands *and* face identity, in a single diffusion step (~4s, ~11.5 GB
  peak) — a genuinely **faithful** upscale, not a re-imagining. It **adds
  real resolution**: `upscale_resolution` (`--upscale`, default `"2x"`) is
  either a scale factor (`"2x"`, `"1.5x"`) or a bare pixel count (`"768"`,
  shortest edge). `softness` (`--softness`, default `0.0`, range
  `0.0`–`1.0`) is **not** an output over-sharpen guard, despite what this
  page used to say: it is mflux's **input pre-downsample**. mflux's
  `SeedVR2Util.preprocess_image` bicubic-shrinks the input by
  `1 + softness*7` and scales it back up again *before* diffusion, so every
  step above `0.0` throws away real source resolution the model then has to
  invent (measured, #119: the old `0.18` default meant a `2.26x` round-trip
  — the model never saw more than 44% of the source's linear resolution).
  mflux's own default is likewise `0.0`. Raise it only for a genuinely soft
  or noisy source whose noise SeedVR2 amplifies. **Unlike every other generative
  step in this pipeline, the faithful pass does NOT get resized back to the
  pre-step size** — the output resolution genuinely changes, and
  acutance/sharpen (and the final encode) run on the upscaled buffer.
  Downloads `numz/SeedVR2_comfyUI` on first use.

  **Text/detail-preservation guard:** SeedVR2 has no concept of glyphs, so it
  can mangle small text and fine lettering even while faithfully
  reconstructing everything else. `text_guard` (`--text-guard`/
  `--no-text-guard`, default **on**) composites a faithful Lanczos-resize +
  mild unsharp upscale of the pre-SeedVR2 input back into just the regions
  where SeedVR2's output structurally diverged from that faithful layer at a
  real high-contrast edge — the signature of mangled text/fine lines —
  keeping SeedVR2's genuinely-added detail everywhere else. Pure numpy/
  Pillow, no extra model pass, adds negligible time. `text_guard_strength`
  (Python/REST only, `0.0`–`1.0`, default `1.0`) scales the guard's blend
  mask; `0.0` is an explicit no-op (pure SeedVR2, matching `text_guard=False`).
  Uncheck "Preserve text & fine detail" in `/improve` (or pass
  `--no-text-guard`) for maximum, unguarded AI detail.

  **Plain-upscale blend:** SeedVR2 also strips flat-region film grain and
  over-sharpens edges across the *whole* frame — something the text guard's
  own sharpened reference layer cannot undo. `ai_enhance_blend`
  (`--enhance-blend`, `0.0`–`1.0`, default `0.5`; "Plain-upscale blend" in
  `/improve`) blends a plain, unsharpened Lanczos upscale of the same input
  back over SeedVR2's output. `0.0` reproduces raw SeedVR2 exactly; `1.0` is
  a plain upscale with no AI detail at all. The `0.5` default came from a
  measured sweep of a real SeedVR2 run on a 3000x2000 source — the smallest
  value at which the enhance pass is no worse than its pre-#119 behaviour on
  every measured axis (flat-region grain retention 30.9% → 45.2% of source,
  resolved fine detail 77.4% → 88.4%, fine-detail fidelity r=+0.59 → +0.91,
  silhouette rim at parity). See
  `xgen.develop.upscale.blend_source_detail`.
- **`"creative"`** — the original plain t2i img2img partial re-render (model
  `dev`), using `ai_enhance_amount` (mflux's `image_strength` — the
  fraction of the ORIGINAL to PRESERVE, `0.1`–`0.97`) and an optional
  `ai_enhance_instruction` prompt override. This is an honest
  re-interpretation, not a faithful capture — it **will** alter fine detail
  (distant faces, small figures, text). Resizes back to the pre-step size
  like generative removal.

Both modes are 8-bit, so `--format tiff16` is incompatible with `--enhance`
(same guard as removal — see [Validation guards](#validation-guards)).
AI enhance can run in the same pipeline as generative removal (two
sequential generative passes, removal first) — see
[The hybrid engine](#the-hybrid-engine) for the full step order.

---

## Synthetic depth-of-field (`--aperture`)

`--aperture` (CLI) / `aperture` (Python API / REST, `DevelopSpec.aperture` /
`DevelopSpecBody.aperture`) simulates a wide-aperture lens's optical
background blur, using **Apple's Depth Pro** monocular depth model
(vendored inside `mflux` — zero new dependency) to estimate per-pixel depth
from the ordinary 2D photo:

- **Auto-focus (v1 scope):** the pipeline automatically focuses on the
  **nearest subject** — the 5th percentile of the depth map (robust to a
  handful of noisy near-zero outliers). Manual focus-point selection (e.g.
  click-to-focus at an arbitrary depth) is a clear future extension, **not**
  implemented in v1.
- **Progressive blur:** every pixel is blurred by an amount proportional to
  `aperture × |depth − focus_depth|`, capped at a maximum Gaussian radius —
  `aperture=0.0` (default) is off; `1.0` is the strongest supported blur.
  The blur uses a background-extension (matte-guarded) compositing
  technique specifically to avoid the classic "foreground bleeds into
  blurred background" halo — see `xgen.develop.ops.apply_depth_of_field`'s
  docstring for the exact algorithm.
- **Runs LAST**, after every other develop stage including `--sharpen`/
  `acutance` — aperture is a final creative/optical effect on the
  *finished* image, not a detail-recovery step, so sharpening a region
  about to be blurred away would be wasted work (and would fight the
  intentional blur).
- **First-use weight download:** Depth Pro's weights (~1.9 GB) download once
  from Apple's CDN on first use and are cached thereafter, exactly like
  every other MFLUX model.
- **License:** Depth Pro is distributed under **Apple's non-commercial
  research license** — this is a real constraint on `--aperture` (and only
  `--aperture`; no other `develop` step uses Depth Pro), distinct from the
  Apache-2.0/permissive licensing of the rest of this project's model
  stack. Confirm the license terms fit your use case before enabling
  `--aperture` in a commercial context.
- **In-process, same render lock:** Depth Pro runs on MLX in-process, under
  the same machine-global render lock (`xgen.render_lock.render_lock`) as
  every other model-backed develop step (SeedVR2, Fill, Kontext) — it never
  runs concurrently with another render.

`aperture > 0.0` does not require `--format` to be non-`tiff16` (unlike
removal/AI-enhance) since `apply_depth_of_field` is a pure numpy/Pillow op,
not a generative model — it works on any bit depth the pipeline already
produced.

---

## Output

Files are written under `<output_dir>/develop/` (or `-o/--output`), named
`{source_stem}_develop_{timestamp}.{ext}` with a `.json` sidecar recording
`source`, `ops_applied`, `output_format`, `params` (the full `DevelopSpec`),
and `removal` (the generative sub-result, or `null`).

### `--json` output shape

```json
{
  "path": "/path/to/output/2026-07-05/develop/photo_develop_20260705T142335.png",
  "source": "/path/to/photo.CR2",
  "ops_applied": ["crop", "white_balance", "dehaze", "removal", "sharpen"],
  "output_format": "png",
  "removal": {
    "path": "/tmp/xgen-develop/develop-pre-removal_dev-kontext_..._....png",
    "prompt": "remove the trash can",
    "seed": 12345,
    "model": "dev-kontext",
    "steps": 28,
    "guidance": 2.5,
    "width": 1536,
    "height": 1024,
    "generated_at": "2026-07-05T14:23:35.123456+00:00",
    "anatomy_guard": null
  }
}
```

`removal` is `null` when neither `--remove-mask` nor `--remove` was set.
`ops_applied` lists only the steps that actually ran (a no-op white balance,
for example, is omitted).

### Exit codes

`photo develop` follows the same simple exit-code convention as `image`,
`video`, and `batch` (not the multi-code `project` sub-app scheme): `0` on
success, `1` for any input/validation/pipeline error (missing source file,
mutually-exclusive flags, `tiff16`+removal, or a `ValueError`/`RuntimeError`
raised deep in the pipeline — e.g. `rawpy` not installed). Errors always
print a `[red]Error:[/red] ...` message; agents can rely on non-zero exit +
`--json` being absent (errors are never wrapped in the JSON envelope) to
detect failure.

---

## REST API — `POST /v1/develop`

`POST /v1/develop` submits a develop job onto the same background worker
queue as `POST /v1/generate` (one worker — a develop job's generative-removal
step never runs concurrently with a `/v1/generate` render, avoiding a
memory-safety violation on a single GPU).

The route is `multipart/form-data` with two parts:

- `spec` (required) — JSON-encoded body matching `DevelopSpecBody` (every
  `DevelopSpec` field except `source`/`output_dir`, which are server-controlled).
- `file` (optional) — the RAW/image source, streamed to
  `config.get_develop_scratch_dir()` under a fresh UUID name (the client
  filename is **never** used as an on-disk path — only a validated extension
  is kept, to prevent path-traversal / arbitrary-write).

**Two input modes:**

1. **Multipart upload (default, always available):** send `file` — no
   server-local filesystem access required.
2. **Trusted server-path mode:** omit `file` and set `spec.source_path` (an
   absolute path) instead. Requires `AppConfig.api_allow_local_paths=True`
   (`XGEN_API_ALLOW_LOCAL_PATHS=1`); returns `403` otherwise. The same gate
   applies to `spec.remove_mask`, which is also a server-local path read.
   Use this mode only when the API client and server share a filesystem
   (e.g. a local agent talking to `xflux serve` on the same machine) —
   enabling it on a public-facing server exposes arbitrary local-file reads.

```bash
# Multipart upload mode
curl -s -X POST http://127.0.0.1:8000/v1/develop \
  -F 'spec={"wb_auto": true, "dehaze": 0.3, "output_format": "png"}' \
  -F 'file=@photo.CR2' | jq

# Trusted server-path mode (XGEN_API_ALLOW_LOCAL_PATHS=1 required)
curl -s -X POST http://127.0.0.1:8000/v1/develop \
  -F 'spec={"source_path": "/path/to/xflux/incoming/photo.CR2", "crop_aspect": [16, 9]}' | jq
```

Response: `{"job_id": "...", "status": "queued"}` (mirrors `POST /v1/generate`).
Poll `GET /v1/jobs/{job_id}` (the `kind` field is `"develop"`) and download
the result via `GET /v1/jobs/{job_id}/result` — content-type is detected from
the output suffix (PNG/JPEG/TIFF). See [docs/rest-api.md](rest-api.md) for the
shared job-lifecycle, polling, and error-response conventions.

---

## Configuration

| Env var | Default | Effect |
|---|---|---|
| `XGEN_DEVELOP_DEFAULT_FORMAT` | `png` | Default `--format` when not passed explicitly. |
| `XGEN_DEVELOP_JPEG_QUALITY` | `95` | Default `--jpeg-quality`. |
| `XGEN_DEVELOP_SHARPEN_AMOUNT` | `1.0` | Reserved default sharpen amount (mild). |
| `XGEN_DEVELOP_DEHAZE_STRENGTH` | `0.0` | Reserved default dehaze strength (off). |
| `XGEN_DEVELOP_SCRATCH_DIR` | `$TMPDIR/xgen-develop` | Scratch dir for the pre-removal raster and removal-generator output. |
| `XGEN_API_ALLOW_LOCAL_PATHS` | `false` | Enables `spec.source_path`/`spec.remove_mask` server-path mode on `POST /v1/develop`. |
| `XGEN_API_MAX_UPLOAD_MB` | `512` | Maximum accepted request-body size (MiB) on every body-accepting `/v1/*` route — the multipart routes (`POST /v1/develop`, `/v1/generate`, `/v1/style/apply`, `/v1/video/extend`) and the JSON routes (`POST /v1/infographic`, `/v1/video/generate`, `/v1/vault/unlock`, `/v1/style/templates`, `PUT /v1/settings`, `/v1/style/templates/{name}`); larger bodies get `413`. Applies to **every** body shape, JSON as well as multipart, with or without a declared `Content-Length`. |

See [docs/configuration.md](configuration.md) for the full `XGEN_*` reference.

---

## Key modules

| Module | Role |
|---|---|
| `src/xgen/develop/raw.py` | `is_raw_path`, `decode_raw` (lazy `rawpy` import) |
| `src/xgen/develop/ops.py` | Deterministic ops: `crop`, `crop_to_aspect`, `white_balance`, `dehaze`, `unsharp_mask`, `apply_depth_of_field` (pure numpy/Pillow depth-of-field blur, no model dependency) |
| `src/xgen/develop/removal.py` | `apply_removal`, `apply_img2img_enhance` — bridge to FLUX Fill/Kontext and the "creative" img2img mode via the shared `_dispatch_image` |
| `src/xgen/develop/upscale.py` | `apply_seedvr2_upscale` — bridges to mflux's SeedVR2-3B faithful diffusion upscaler (the default AI-enhance mode); `blend_preserve_detail` — the text/detail-preservation guard |
| `src/xgen/develop/refocus.py` | `compute_depth_map` — bridges to mflux's Apple Depth Pro monocular depth model, returns a normalized `[0, 1]` depth array (0 = nearest, 1 = farthest) |
| `src/xgen/develop/pipeline.py` | `DevelopSpec`, `DevelopResult`, `run_develop` — the single typed entry point |
| `src/xgen/develop/cli.py` | `xflux photo develop` Typer sub-app |
