# xgen MCP Server

The xgen MCP (Model Context Protocol) server exposes xgen's **full generation
surface** — image (text-to-image + img2img/edit), cloud video (text-to-video +
extend), style application, RAW photo develop, and infographics — to
MCP-compatible AI clients (Claude Desktop, Cursor, Continue, and any other host
that supports the MCP standard). Each tool calls the **same** service/pipeline
function the REST API and CLI use, so models, providers, and options behave
identically across all three entry points.

Because the tools run **locally**, they take and return **absolute filesystem
paths** (no upload step, no base64) — every generation tool returns a dict with
an absolute `path` plus metadata.

---

## Install

The MCP server requires the `mcp` extra:

```bash
uv sync --extra mcp
# or
pip install 'xgen[mcp]'
```

---

## Start the server

```bash
xflux mcp
```

The server runs over **stdio** (the MCP standard transport for local tools).
Do not redirect stdout — it carries the MCP JSON-RPC protocol.  Any startup
messages are printed to stderr instead.

---

## MCP client configuration

Add xgen to your MCP client config.  The exact file location depends on the
client; the field names follow the MCP spec.

**Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "xgen": {
      "command": "xflux",
      "args": ["mcp"]
    }
  }
}
```

**Cursor** (`.cursor/mcp.json` in your project, or `~/.cursor/mcp.json` globally):

```json
{
  "mcpServers": {
    "xgen": {
      "command": "xflux",
      "args": ["mcp"]
    }
  }
}
```

If `xflux` is not on the system PATH at the path the client uses, supply the
absolute path:

```json
{
  "mcpServers": {
    "xgen": {
      "command": "/path/to/home/.local/bin/xflux",
      "args": ["mcp"]
    }
  }
}
```

---

## Tools

Ten tools (plus one deprecated alias):

| Tool | Purpose | May run for minutes |
|---|---|---|
| [`generate_image`](#generate_image) | Text-to-image / single-image img2img (local or cloud) | — |
| [`edit_image`](#edit_image) | Cloud image edit / compose from one or more source images | — |
| [`generate_video`](#generate_video) | Cloud text-to-video | ✅ |
| [`extend_video`](#extend_video) | Extend a clip with one AI continuation | ✅ |
| [`apply_style`](#apply_style) | Apply a named style template | ✅ (tens of s) |
| [`list_style_templates`](#list_style_templates) | List available style templates | — |
| [`develop_photo`](#develop_photo) | RAW/standard photo develop | ✅ (if generative) |
| [`generate_infographic`](#generate_infographic) | Prompt → markdown/mermaid/svg/png | — |
| [`list_models`](#list_models) | Image model catalogue (local + cloud) | — |
| [`list_video_models`](#list_video_models) | Cloud text-to-video model catalogue | — |

`render_infographic` is a **deprecated alias** for `generate_infographic` (same
behaviour), kept registered so existing clients keep working.

---

### `generate_image`

Generate an image and return its file path plus generation metadata. With
`provider="local"` (default) this is on-device MLX; pass `image_path` for
single-image img2img. Cloud providers run a single REST call.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | yes | Text description (3+ characters) |
| `model` | string | no | Model key from `list_models` (default: `"dev"`) |
| `provider` | string | no | `local` (default), `fireworks`, `together`, `atlascloud` |
| `image_path` | string | no | Absolute local path to a single img2img source (local provider) |
| `seed` | integer | no | Deterministic seed ≥ 0; omit for random |
| `steps` | integer | no | Diffusion steps ≥ 1; default: per-model value |
| `width` | integer | no | Output width in pixels ≥ 64; default: 1152 |
| `height` | integer | no | Output height in pixels ≥ 64; default: 1536 |
| `guidance` | float | no | Guidance scale ≥ 0.0; default: per-model value |
| `controls` | object | no | Structured visual-style controls (see below) |

**Return value** — a JSON object:

```json
{
  "path": "/path/to/output/2026-06-30/a-red-fox_dev_42_20260630T142335.png",
  "model": "dev",
  "seed": 42,
  "prompt": "a red fox in snow at golden hour",
  "steps": 20,
  "guidance": 3.5,
  "width": 1152,
  "height": 1536
}
```

**Controls object** — all fields optional, matches `GenerationControls`:

| Field | Values |
|---|---|
| `shot_size` | `EWS`, `WS`, `LS`, `MLS`, `MS`, `MCU`, `CU`, `ECU` |
| `camera_angle` | `eye_level`, `low`, `high`, `dutch`, `birds_eye`, `worms_eye`, `ots` |
| `composition` | `rule_of_thirds`, `centered`, `golden`, `frame_in_frame`, `leading_lines` |
| `lens` | `ultrawide`, `wide`, `normal`, `short_tele`, `telephoto` |
| `focal_length_mm` | integer 8–1200 |
| `aperture` | `f_1_4`, `f_2`, `f_2_8`, `f_4`, `f_5_6`, `f_8`, `f_11`, `f_16`, `f_22` |
| `depth_of_field` | `shallow`, `deep` |
| `bokeh` | boolean |
| `lighting_style` | `three_point`, `rembrandt`, `butterfly`, `split`, `high_key`, `low_key`, `beauty_dish` |
| `natural_light` | `golden_hour_backlight`, `golden_hour_frontfill`, `window_soft`, `overcast`, `harsh_midday`, `blue_hour` |
| `exposure_style` | `high_key`, `low_key`, `overexposed_film`, `underexposed_noir`, `high_contrast_editorial`, `soft_matte`, `hdr`, `silhouette` |
| `color_grade` | `teal_orange`, `faded_matte`, `cross_processed`, `sepia`, `black_and_white`, `warm`, `cool`, `desaturated`, `vibrant` |
| `film_stock` | `kodak_portra_400`, `fujifilm_velvia`, `kodak_tri_x`, `ilford_hp5`, `kodachrome`, `ektachrome` |
| `medium` | `watercolor`, `oil`, `ink`, `gouache`, `digital`, `vector`, `pastel`, `charcoal` |
| `rendering_style` | `painterly`, `cel_shaded`, `flat`, `cross_hatched`, `stippled`, `line_art` |
| `color_palette` | free-text (e.g. `"earth tones, warm browns and oranges"`) |

---

Domain errors (unknown model, provider failure) surface as a clean `ToolError`.

---

### `edit_image`

Cloud image edit / composition on an **edit** model. Source images are absolute
local paths; the provider inlines them (base64 for one image, the `images[]`
array for multi-image AtlasCloud models). Returns the same shape as
`generate_image`.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | yes | Edit / composition instruction (3+ characters) |
| `image_paths` | string[] | yes | Absolute local paths to source images (≤ the model's `max_images`) |
| `provider` | string | no | `together` or `atlascloud` (default) |
| `model` | string | no | Cloud image-**edit** model slug (default `google/nano-banana-2/edit`) |

The tool validates against the model's catalogue (`list_models`): a
text-to-image model, or more images than the model's `max_images`, is rejected
with a `ToolError` before any network call. For **local** img2img use
`generate_image` with `image_path` instead.

---

### `generate_video`

Cloud text-to-video. Submits the prompt, polls until done, and downloads the
MP4 locally. **May run for minutes** — the tool blocks until the clip is ready.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | yes | Text description (3+ characters) |
| `provider` | string | no | `together` or `atlascloud` (default) |
| `model` | string | no | Provider model slug (see `list_video_models`) |
| `width` | int | no | Output width in px (mapped to a provider preset) |
| `height` | int | no | Output height in px (mapped to a provider preset) |
| `duration_s` | float | no | Clip duration in seconds; default: provider default |
| `seed` | int | no | RNG seed ≥ 0; default: random |

**Return** — `{path, prompt, provider, model, external_id}`.

---

### `extend_video`

Extend an existing video with one AI-generated continuation clip (last-frame
extraction → caption → one image-to-video clip → concatenate). **May run for
minutes.**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `source_path` | string | yes | Absolute local path to the video to extend |
| `prompt` | string | no | Continuation prompt; when set, skips vision captioning |
| `frames` | int | no | Continuation-clip frame count (local; default 81) |
| `fps` | int | no | Output FPS override (local backend) |
| `seed` | int | no | Base RNG seed ≥ 0 |
| `width` | int | no | Clip width px (default: source dimensions) |
| `height` | int | no | Clip height px (default: source dimensions) |
| `backend` | string | no | `local` (Wan2.1 I2V, default) or `cloud` |
| `provider` | string | no | Cloud i2v provider (cloud backend): `together`/`atlascloud` |
| `cloud_model` | string | no | Cloud i2v model slug (cloud backend) |
| `duration_s` | float | no | Cloud clip duration in seconds (cloud backend) |

**Return** — `{path, source, description, prompt_provided, vision_model, num_frames, fps}`.

---

### `apply_style`

Apply a named style template (see `list_style_templates`) to an image via FLUX
Kontext (or the template's model). **May run for tens of seconds.**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `image_path` | string | yes | Absolute local path to the source image |
| `template_name` | string | yes | Style template name (from `list_style_templates`) |
| `instruction_override` | string | no | Replace the template's instruction for this run |
| `guidance` | float | no | Override the guidance scale (> 0.0) |
| `steps` | int | no | Override the inference steps (> 0) |
| `target_long_edge` | int | no | Render-canvas long edge in px (256–2048) |

**Return** — the `generate_image` shape plus a `template` field. An unknown
template name is a `ToolError`.

---

### `list_style_templates`

List all discovered style templates (project, global, and built-in). No
parameters.

**Return** — a JSON array of `{name, source_root, model, description, tags}`.
`source_root` is `"project"`, `"global"`, or `"builtin"`.

---

### `develop_photo`

Develop a RAW or standard photo — the same pipeline as `xgen photo develop` and
REST `POST /v1/develop`. Flat, CLI-style parameters (not one opaque dict).
**May run for minutes** when a generative stage (`remove_*` / `ai_enhance`) is
requested.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `image_path` | string | — (required) | Absolute local path to the source (RAW or standard) |
| `crop` | int[4] | null | Explicit crop box `[left, top, right, bottom]` (excl. `crop_aspect`) |
| `crop_aspect` | int[2] | null | Centred crop to aspect `[w, h]` (excl. `crop`) |
| `wb_temp` / `wb_tint` | float | 0.0 | White-balance temperature / tint shift |
| `wb_auto` | bool | false | Auto white balance (gray-world) |
| `dehaze` | float | null | Dehaze strength 0.0–1.0 |
| `sharpen` | float | null | Unsharp-mask amount |
| `defringe` / `clarity` / `tone` / `vibrance` / `acutance` | float | null | Lens-upgrade ops, 0.0–1.0 each |
| `remove_mask` | string | null | Absolute mask path (excl. `remove_instruction`) |
| `remove_instruction` | string | null | Natural-language removal instruction (excl. `remove_mask`) |
| `remove_prompt` | string | null | Custom fill prompt for the removed region |
| `ai_enhance` | bool | false | Enable the generative detail pass |
| `ai_enhance_mode` | string | `faithful` | `faithful` (SeedVR2 upscaler) or `creative` (img2img) |
| `upscale_resolution` | string | `2x` | SeedVR2 target, e.g. `2x` or `768` (faithful) |
| `softness` | float | 0.18 | SeedVR2 over-sharpen guard 0.0–1.0 (faithful) |
| `text_guard` | bool | true | Preserve text/fine detail during SeedVR2 (faithful) |
| `text_guard_strength` | float | 1.0 | Text-guard blend strength 0.0–1.0 (faithful) |
| `ai_enhance_amount` | float | null | img2img preserve fraction 0.1–0.97 (creative) |
| `ai_enhance_instruction` | string | null | img2img prompt override (creative) |
| `aperture` | float | 0.0 | Synthetic depth-of-field 0.0–1.0 (0.0 = off) |
| `quality` | string | null | Develop-speed preset: `fast` / `balanced` / `best` |
| `output_format` | string | `png` | `png`, `tiff16`, or `jpeg` |
| `jpeg_quality` | int | null | JPEG quality (only for `output_format="jpeg"`) |

**Return** — `{path, source, ops_applied, output_format, generative_used}`.

---

### `generate_infographic`

Turn a prompt into an infographic: **markdown**, **mermaid**, **svg**, or
**png**. Content is drafted via the OpenRouter API (requires
`OPENROUTER_API_KEY` in the environment or `.env.local`); all rendering is
local. See [infographic.md](infographic.md).

> `render_infographic` is a **deprecated alias** for this tool (identical
> parameters and behaviour), kept registered for backward compatibility.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | yes | Topic/description (3+ characters) |
| `format` | string | no | `markdown`, `mermaid`, `svg`, or `png` (default `markdown`) |
| `width` | int | no | Raster width in px — **png only** (default 1200) |
| `height` | int | no | Raster height in px — **png only** (default auto) |
| `model` | string | no | OpenRouter model slug override |

**Return value** — a JSON object:

```json
{
  "path": "/…/output/2026-07-10/infographic/the-water-cycle_svg_20260710T142335.svg",
  "format": "svg",
  "model": "anthropic/claude-sonnet-4.5",
  "prompt": "the water cycle"
}
```

Domain errors (missing key, HTTP failure, invalid model output) surface as a
clean `ToolError`.

---

### `list_models`

Return the unified image-model catalogue — local `MODEL_REGISTRY` entries
(sorted) followed by every cloud provider's catalogue — matching
`GET /v1/models`. No parameters.

**Return value** — a JSON array; each row has `name`, `kind` (`t2i`/`edit`),
`default_steps`, `default_guidance`, `provider` (`local`/`fireworks`/`together`/
`atlascloud`), `supports_img2img`, `moderated`, and `max_images`:

```json
[
  {"name": "dev", "kind": "t2i", "default_steps": 20, "default_guidance": 3.5,
   "provider": "local", "supports_img2img": true, "moderated": false, "max_images": 1},
  {"name": "zimage-turbo", "kind": "t2i", "default_steps": 4, "default_guidance": null,
   "provider": "local", "supports_img2img": true, "moderated": false, "max_images": 1},
  {"name": "google/nano-banana-2/edit", "kind": "edit", "default_steps": 4, "default_guidance": null,
   "provider": "atlascloud", "supports_img2img": true, "moderated": true, "max_images": 6}
]
```

*(local rows shown first and abbreviated; the real response also lists every
`fireworks`/`together`/`atlascloud` model.)*

---

### `list_video_models`

Return the cloud text-to-video model catalogue — every `VIDEO_PROVIDERS`
provider's models flattened — matching `GET /v1/video/models`. No parameters.

**Return value** — a JSON array of
`{name, provider, kind, default_duration_s, moderated}` (`provider` is
`together` or `atlascloud`; `kind` is `t2v`).

---

## Example prompts

Once connected, you can ask your AI client:

- *"Generate an image of a red fox in snow using the dev model with seed 42"*
- *"What image / video models does xgen support?"* (`list_models` / `list_video_models`)
- *"Compose these two product photos into one scene"* (`edit_image`)
- *"Create a portrait with close-up framing, golden hour lighting, and shallow depth of field"*
- *"Make an SVG infographic of the water cycle"* (`generate_infographic`)
- *"Develop this RAW with auto white balance and light dehaze"* (`develop_photo`)
- *"Apply the pen-and-ink style to this photo"* (`list_style_templates` → `apply_style`)
- *"Generate a 5-second cloud video of a fox running through snow"* (`generate_video`)
- *"Extend this clip by continuing the camera pan"* (`extend_video`)

The AI discovers options via the `list_*` tools, then calls the matching
generation tool.

---

## Architecture

```
AI client  ←—stdio JSON-RPC—→  xflux mcp  ←—in-process—→  the same pipeline the
                                                          REST API / CLI use
```

The MCP server runs in the same process as xgen. Every tool calls the **same**
service/pipeline function the corresponding REST router uses — image →
`resolve_provider().generate` (the local provider forwards into
`xgen._api.generate_image`), cloud video → `run_cloud_video`, extend →
`run_video_extend`, style → `apply_style`, develop → `run_develop`, infographic
→ `run_infographic` — never a private job-queue seam and never a
re-implementation. Each blocking pipeline runs in a worker thread (via
`anyio.to_thread.run_sync`) so the async MCP event loop stays responsive during
the synchronous generation.

Generation is serialised — xgen loads models into Apple Silicon unified memory and
generates one job at a time.  Concurrent requests from the MCP client are handled
sequentially.  `generate_video`, `extend_video`, and `develop_photo` (with a
generative stage) can each run for minutes; the tool blocks until the result is
ready.

---

## Troubleshooting

**`MCP extra not installed` on startup:**
```bash
uv sync --extra mcp
```

**Model not found error:**
Call `list_models` first to see valid model names.  The `model` field must match exactly.

**Slow first generation:**
The first call loads model weights from disk.  Subsequent calls with the same model
are faster.  See [docs/models.md](models.md) for weight sizes.

**Output directory:**
Images are saved to the configured output directory (default: `~/xflux/output/YYYY-MM-DD/`).
Override with `XGEN_OUTPUT_DIR=/your/path xflux mcp`.
