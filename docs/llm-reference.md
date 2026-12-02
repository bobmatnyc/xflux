# xgen LLM Reference

**Purpose:** Feed this document to an LLM. It knows everything needed to emit
two types of xgen files:

1. **Command files** — plain-text files of `xflux image/video` lines, executed
   via `xflux run <file>` (or `uv run xgen run <file>`).
2. **Project manifests** (`xgen-project.yaml`) — YAML storyboard pipeline files
   consumed by `xgen project` commands.

This document is verified by `tests/test_llm_reference_examples.py`, which
loads and schema-validates every example manifest shown here.

---

## 1. Purpose and How to Use

**For generating command files (quick generations):**

```
Feed this doc to the LLM → describe the images/videos you want →
LLM writes command lines → save as commands.txt →
xflux run commands.txt
```

**For generating project manifests (narrative pipelines):**

```
Feed this doc to the LLM → describe characters, scenes, storyboard →
LLM writes xgen-project.yaml → xgen project validate →
xgen project plan → xgen project render
```

---

## 2. CLI Surface

### 2.1 Image command

```
uv run xgen image PROMPT [OPTIONS]
# or:  xflux image PROMPT [OPTIONS]
```

| Flag | Short | Default | Notes |
|---|---|---|---|
| `--model` | `-m` | `dev` | See model table below |
| `--image` | `-i` | none | Required for `qwen-edit`; rejected for t2i models |
| `--steps` | `-s` | model default | See model table |
| `--guidance` | `-g` | model default | Omit for guidance-free models |
| `--width` | | 1152 | Output width in pixels |
| `--height` | | 1536 | Output height in pixels |
| `--quantize` | `-q` | model default (8) | 4 or 8 |
| `--seed` | | random | RNG seed |
| `--output` | `-o` | `XGEN_OUTPUT_DIR/YYYY-MM-DD/images/` | Output directory |
| `--max-rss` | | none | Hard RSS cap in GB (os._exit(137) if exceeded) |
| `--max-memory` | | none | MLX memory cap in GB (soft) |
| `--mlx-cache-limit` | | none | MLX buffer-cache cap in GB |
| `--low-ram` | | off | Evict model after each generation |
| `--mem-report` | | off | Print MLX active/peak/cache after generation |
| `--raw-prompt` | | off | Bypass per-model prompt formatting (send verbatim) |

### 2.2 Video command

```
uv run xgen video PROMPT [OPTIONS]
# or:  xflux video PROMPT [OPTIONS]
```

| Flag | Short | Default | Notes |
|---|---|---|---|
| `--backend` | `-b` | `mflux` | `mflux` (keyframes) or `wan` (Wan2.1 1.3B) |
| `--model` | `-m` | `zimage-turbo` | mflux backend only; image model for keyframes |
| `--steps` | `-s` | model default | mflux: per-keyframe; wan: denoising steps |
| `--frames` | | mflux: 16 / wan: 81 | wan must be 4n+1 (e.g. 81, 41, 21, 17, 9) |
| `--fps` | | 12 | mflux assembled MP4 frame rate; wan always 16 fps |
| `--width` | | mflux: 1152 / wan: 480 | Frame width |
| `--height` | | mflux: 1536 / wan: 272 | Frame height |
| `--seed` | | random | mflux: base seed; per-frame = base + i*11 |
| `--image` | `-i` | none | wan I2V only; error with `--backend mflux` |
| `--tiling` | | off | wan: VAE spatial tiling; recommended at >=832x480 |
| `--no-compile` | | off | wan: disable mx.compile; combine with `--tiling` at high res |
| `--max-rss` | | none | **Always include for wan commands** (auto-injected at 70 GB by run executor if omitted) |
| `--output` | `-o` | `XGEN_OUTPUT_DIR/YYYY-MM-DD/videos/` | Output directory |
| `--raw-prompt` | | off | Bypass per-model prompt formatting for keyframes |

### 2.3 Batch command

```
uv run xgen batch PROMPTS_FILE [OPTIONS]
```

One image per line in `PROMPTS_FILE`. Shares `--model`, `--output`, `--max-rss`,
`--max-memory`, `--mlx-cache-limit`, `--low-ram`, `--mem-report` flags with
`image`. No per-line model switching (same model for all prompts).

### 2.4 Run command

```
uv run xgen run COMMAND_FILE [OPTIONS]
# or:  xflux run COMMAND_FILE [OPTIONS]
```

| Flag | Default | Notes |
|---|---|---|
| `--dry-run` | off | Parse and print commands without executing |
| `--json` | off | Emit JSON array of per-line results |
| `--continue-on-error` | off (stop on first failure) | Keep going after a failed line |
| `--max-rss` | 70.0 | Default injected into wan lines that omit `--max-rss` |

---

## 3. Model Table

| CLI name | Kind | Steps | Guidance | Prompt style | When to use |
|---|---|---|---|---|---|
| `zimage-turbo` | t2i | 4 | none (guidance-free) | passthrough | Fastest iteration; ~10.5 GB peak; default for video keyframes |
| `dev` | t2i | 20 | 3.5 | passthrough | High-quality Flux.1-dev; ~20 GB peak; CLI default |
| `qwen` | t2i | 4 | 4.0 | passthrough | Long-prompt / detailed descriptions; ~38 GB peak |
| `qwen-2512` | t2i | 4 | 4.0 | passthrough | Qwen-Image-2512 variant; same arch, ~39 GB peak |
| `ideogram` | t2i | 28 | none (internal) | **ideogram JSON** | Text rendering, layout, poster design; ~29 GB peak |
| `qwen-edit` | **edit** | 4 | 4.0 | passthrough | Image editing; requires `--image`; ~39 GB peak |
| `schnell` | t2i | 4 | none (guidance-free) | passthrough | Guidance-free distilled Flux; fast, lower quality than dev |
| `flux2-klein-4b` | t2i | 20 | 3.5 | passthrough | FLUX.2 Klein 4B (Apache-2.0); ~16 GB peak; no negative prompt |
| `flux2-klein-9b` | t2i | 20 | 3.5 | passthrough | FLUX.2 Klein 9B (Apache-2.0); ~32 GB peak; no negative prompt |
| `ernie-image` | t2i | 20 | 4.0 | passthrough | Baidu ERNIE-Image (Apache-2.0); ~32 GB peak |
| `ernie-image-turbo` | t2i | 8 | 1.0 (no CFG) | passthrough | ERNIE-Image-Turbo; distilled ~8-step; ~32 GB peak |
| `dev-controlnet-canny` | t2i | 20 | 4.0 | passthrough | ControlNet Canny (dev base); requires `--control-image` |
| `schnell-controlnet-canny` | t2i | 4 | none | passthrough | ControlNet Canny (schnell base); fast, guidance-free |
| `dev-controlnet-upscaler` | t2i | 20 | 4.0 | passthrough | ControlNet upscaler (dev base); requires `--control-image` |
| `dev-fill` | **edit** | 50 | 30.0 | passthrough | FLUX Fill inpainting; requires `--image` + `--mask`; ~34 GB |
| `dev-kontext` | **edit** | 28 | 2.5 | passthrough | FLUX Kontext instruction-edit; requires `--image`; ~34 GB |

**Ideogram prompt formatting**: When `--model ideogram` is used without
`--raw-prompt`, the prompt is automatically wrapped in a structured JSON caption
(`{"caption": {...}}`). Write prompts as natural English; the wrapper is applied
automatically. Use `--raw-prompt` only if you need to supply the JSON yourself.

**Model grouping rule**: In command files, group all lines for the same model
together. xgen caches the model in-process; mixing models causes expensive
reloads (10–40 s each).

---

## 4. Command-File Format

### 4.1 Line format

Each non-blank, non-comment line is one command. All of these are equivalent:

```
xflux image "a red fox in snow" --model zimage-turbo
xgen image "a red fox in snow" --model zimage-turbo
uv run xgen image "a red fox in snow" --model zimage-turbo
uv run --directory /path/to/xflux xgen image "a red fox in snow" --model zimage-turbo
image "a red fox in snow" --model zimage-turbo
```

The launcher prefix is stripped automatically by `xgen run`. Use the `xflux`
form in LLM-generated files — it is the most human-readable.

### 4.2 Comments and blank lines

```
# This is a comment — ignored by the run executor
# Lines starting with # are skipped
# Blank lines are also skipped

xflux image "a mountain at dusk" --model zimage-turbo
```

### 4.3 Automatic `--max-rss` injection

Any line with `--backend wan` that omits `--max-rss` gets `--max-rss 70`
auto-injected and logged. Being explicit is safer:

```
xflux video "ocean waves" --backend wan --max-rss 70
```

### 4.4 Video backend recipes

| Scenario | Command |
|---|---|
| Quick keyframe video | `xflux video "..." --model zimage-turbo --frames 8 --fps 12` |
| Wan T2V (safe resolution) | `xflux video "..." --backend wan --width 480 --height 272 --frames 17 --max-rss 70` |
| Wan T2V (high resolution) | `xflux video "..." --backend wan --width 832 --height 480 --tiling --frames 17 --max-rss 70` |
| Wan I2V (image to video) | `xflux video "..." --backend wan --image src.png --frames 9 --max-rss 70` |

**Wan frame counts**: must be 4n+1. Valid values: 9, 13, 17, 21, 25, 41, 81.

### 4.5 Example command files

#### Example A — image exploration (copy-paste ready)

```
# Quick image exploration — zimage-turbo then dev
# Run: xflux run exploration.txt

# --- zimage-turbo (fast iteration) ---
xflux image "a red fox curled in fresh snow, golden hour, telephoto 200mm" --model zimage-turbo --seed 42
xflux image "a red fox jumping over a frozen creek, motion blur, wide angle" --model zimage-turbo --seed 43
xflux image "close-up of red fox face, amber eyes, frost on whiskers, f/2.8 bokeh" --model zimage-turbo --seed 44

# --- dev (quality selects) ---
xflux image "a red fox in a pine forest at dusk, cinematic 2.39:1, film grain, shallow DOF" --model dev --steps 20 --seed 100
```

#### Example B — mixed image + video

```
# Forest session — stills then keyframe video then wan clip
# Run: xflux run forest.txt

# --- stills ---
xflux image "dense pine forest, shafts of morning light, no people, photorealistic" --model zimage-turbo --seed 1 --width 1152 --height 768
xflux image "same pine forest at dusk, warm orange glow, mist rising" --model zimage-turbo --seed 2 --width 1152 --height 768

# --- keyframe video ---
xflux video "slow camera push through morning pine forest, light rays, birds" --model zimage-turbo --frames 12 --fps 12 --seed 50

# --- wan video (safe resolution) ---
xflux video "a single pine tree branch swaying in breeze, sunlit" --backend wan --width 480 --height 272 --frames 17 --max-rss 70
```

#### Example C — ideogram text-in-image

```
# Text rendering with ideogram (prompts are auto-wrapped in JSON caption)
xflux image "a bold vintage poster reading 'GOLDEN HOUR', retro letterpress, warm amber, centered" --model ideogram --steps 28 --seed 300
xflux image "neon sign spelling 'OPEN 24H', rain-slicked city street, cyberpunk bokeh" --model ideogram --steps 28 --seed 301
```

---

## 5. Project Manifest (`xgen-project.yaml`) Full Reference

### 5.1 Top-level structure

```yaml
version: 1            # required; only 1 is accepted
project:              # required
  name: "my-film"     # required (slug-safe, used in paths)
  description: ""
  defaults: ...       # ProjectDefaults
characters: []        # list[Character]
scenes: []            # list[Scene]
storyboard: []        # list[Shot], in order
```

### 5.2 `project.defaults`

All fields are optional; shown with built-in defaults.

```yaml
defaults:
  model: "zimage-turbo"    # t2i model for stills
  edit_model: "qwen-edit"  # edit model for continuity shots
  width: 1152              # must be even
  height: 1536             # must be even
  seed_base: 1000          # shot[0].seed = seed_base + 0 * seed_step
  seed_step: 100           # shot[n].seed = seed_base + n * seed_step
  video:
    backend: "mflux"       # "mflux" or "wan"
    frames: 16             # wan: must be 4n+1
    fps: 12                # assembled MP4 fps (mflux only; wan is fixed 16fps)
  output:
    descriptor_dir: null   # dir for descriptor JSONs (default: project root)
    binary_dir: null       # dir for stills/clips/film (default: project root/output)
  preview:
    scale: 0.5             # preview resolution = shot resolution * scale
    steps: 4               # inference steps for preview renders
    model: "zimage-turbo"  # t2i model for preview tier
```

**Seed derivation:**
`effective_seed(n) = seed_base + n * seed_step` where `n` is 0-based shot index.
A shot with `overrides.seed` set uses that value directly.

**Output segmentation:**
- `binary_dir`: stills, clips, and film go here (default: `<project-root>/output/`).
  Gitignored; can be on a different drive.
- `descriptor_dir`: small JSON sidecars go here (default: project root).
  Version-controlled alongside the manifest.

### 5.3 `characters[]`

```yaml
characters:
  - id: "ada"                      # required; stable unique identifier
    name: "Ada Reyes"              # display name
    description: "30s scientist..."# appearance text in prompts
    refs: []                       # list of ref image paths (first is primary anchor)
    ref_strength: 0.75             # 0.0–1.0 identity fidelity; default 0.75
    model: null                    # per-character t2i model override
    seed: null                     # fixed identity seed
    style_tokens: null             # tokens appended to every prompt for this character
    prompt_template: null          # str.format-style template (see manifest-reference.md)
    variants: []                   # list[CharacterVariant]
```

**`character.variants[]`** (named appearance states):

```yaml
variants:
  - id: "winter_coat"              # stable id; used as 'ada@winter_coat' in shots
    kind: "wardrobe"               # wardrobe | age | mood | injury | lighting | other
    description_delta: "wearing heavy wool coat, breath misting"  # appended to base description
    refs: []                       # overrides base refs for this variant
    ref_strength: null             # inherits from character if null
    derived_from: "base"           # "base" or another variant id (lineage chain)
    derived_via: "qwen-edit"       # generation method for lineage record
    seed: null
    instruction: null              # edit instruction for qwen-edit (lineage record)
    approved_at: null              # ISO 8601 timestamp of approval
```

**`char@variant` shorthand**: In `shot.characters`, use `"ada@winter_coat"` to
reference a specific variant. Use `"ada"` alone for the base character.

### 5.4 `scenes[]`

```yaml
scenes:
  - id: "lab"                      # required; stable unique identifier
    setting: "underground laboratory, concrete walls"
    lighting: "cold blue fluorescent overhead"
    composition: "medium shot, rule of thirds"
    style: "cinematic, high contrast, 35mm grain"
    style_ref: null                # path to a style-anchor image
```

### 5.5 `storyboard[]` shots

```yaml
storyboard:
  - id: "s01"                      # required; stable unique identifier
    scene: "lab"                   # required; must match a scene id
    characters: ["ada"]            # list of character ids or 'id@variant' refs
    action: "Ada examines a glowing specimen under UV light"
    camera: "low angle, slow push in"   # free-text OR structured CameraSpec (see 5.6)
    pose: null                     # character pose description
    frames: null                   # overrides project.defaults.video.frames
    duration_s: null               # informational only (seconds)
    continuity_from: null          # id of a prior shot whose still seeds this one (img2img base)
    overrides: null                # ShotOverrides (see below)
    keyframes: null                # Keyframes (see below)
    motion: null                   # MotionConfig (see below)
```

**`shot.overrides`** (highest priority in inheritance chain):

```yaml
overrides:
  model: null          # still model override
  width: null          # must be even
  height: null         # must be even
  seed: null           # direct seed override (bypasses derivation formula)
  video:
    backend: null      # "mflux" or "wan"
    frames: null       # wan: must be 4n+1
    fps: null          # mflux only
```

**`shot.keyframes`** (optional start/end frame overrides for motion):

```yaml
keyframes:
  start:
    pose: "mid-stride"
    action: null
    camera: null       # CameraSpec override at this keyframe
  end:
    pose: "reaching out"
    action: null
    camera: null
```

**`shot.motion`** (motion synthesis method):

```yaml
motion:
  method: "wan"        # none | kenburns | interpolate | wan
```

| Method | Cost | Description |
|---|---|---|
| `none` | free | Still only — no motion clip |
| `kenburns` | cheap (ffmpeg) | 2.5-D pan/zoom; no model call; uses camera spec |
| `interpolate` | cheap (ffmpeg) | Optical-flow A→B between two stills |
| `wan` | expensive (~12 min) | Generative Wan I2V animation |

### 5.6 `CameraSpec` (structured camera)

Use either a free-text string or a structured object for `shot.camera`:

```yaml
# Free-text (simple):
camera: "low angle, slow push in"

# Structured (preferred for agent use):
camera:
  size: "MS"                # EWS | WS | LS | MLS | MS | MCU | CU | ECU
  angle: "eye_level"        # eye_level | low | high | dutch | birds_eye | worms_eye | ots
  dutch_deg: 0.0            # roll angle in degrees (meaningful when angle=dutch)
  composition: "rule_of_thirds"  # rule_of_thirds | centered | golden | frame_in_frame | leading_lines
  headroom: "normal"        # tight | normal | loose
  lead_room: "none"         # none | left | right | up | down
  lens: null                # ultrawide | wide | normal | short_tele | telephoto
  focal_mm: null            # exact focal length hint (integer mm)
  dof: null                 # shallow | deep
  bokeh: false              # true implies dof=shallow automatically
  notes: ""                 # free-text appended verbatim to prompt
  move:                     # CameraMove (or list of CameraMove)
    type: "static"          # static | pan | tilt | dolly | push_in | pull_out | truck | track
                            # pedestal | zoom | crane | jib | orbit | arc | handheld | steadicam
    direction: null         # left | right | in | out | up | down
    magnitude: null         # 0.0–1.0, or "small" (0.25) | "medium" (0.5) | "large" (0.85)
    speed: "medium"         # slow | medium | fast
```

**Camera size vocabulary** (wide → tight):
`EWS` > `WS` > `LS` > `MLS` > `MS` > `MCU` > `CU` > `ECU`

**Camera defaults** (when `camera: {}` is used):
size=`MS`, angle=`eye_level`, composition=`rule_of_thirds`, bokeh=`false`,
move.type=`static`, move.speed=`medium`.

### 5.7 Inheritance chain

Shot resolution priority (highest to lowest):

```
shot.overrides > shot.* fields > character.model > project.defaults
```

For seed: `overrides.seed` → shot position formula (`seed_base + index * seed_step`).

For video backend: `overrides.video.backend` → `project.defaults.video.backend`.

### 5.8 Validation and planning (offline, no GPU)

```bash
# Validate schema + cross-references (exits 0 if valid, 3 if errors)
uv run xgen project validate --json

# Preview resolved seeds, models, dimensions, cost estimate
uv run xgen project plan --json

# Show per-shot pipeline state
uv run xgen project status --json
```

Exit codes: 0=success, 2=no manifest, 3=validation errors, 4=not found, 5=backend/prerequisite unavailable, 6=render failed/RSS exceeded, 137=MemoryGuard hard kill.

---

## 6. Constraints and Gotchas

### Rendering is sequential — never concurrent

The `xgen run` executor always runs commands one at a time. MLX operates on
the Metal GPU and is process-global. Concurrent generation would corrupt the
GPU state. Never launch parallel `xgen` processes on the same machine.

### wan memory and cost

- Wan2.1 1.3B (T2V) can consume 50–70 GB RSS on M4 Max with large frame counts.
- **Always include `--max-rss 70` on wan commands.** The run executor injects it
  automatically, but explicit is safer.
- Each Wan clip takes ~12 minutes at safe resolution (480×272, 81 frames).
- At high resolution (832×480), use `--tiling` (compile stays ON). Do NOT add `--no-compile` at high resolution — it caused ~100 GB OOM in testing.
- I2V (`--image`) requires the Wan I2V-14B model (separate from T2V-1.3B);
  see `docs/video.md` for setup.

### Per-model prompt styles

| Model | Prompt style | What happens |
|---|---|---|
| All models except `ideogram` | passthrough | Prompt is sent verbatim |
| `ideogram` | ideogram JSON | Prompt auto-wrapped in structured JSON caption |

Write `ideogram` prompts as natural English. The wrapping is transparent.
Use `--raw-prompt` only if you need to supply the raw JSON yourself.

### Anatomy of good prompts

For image models (`dev`, `qwen`, `zimage-turbo`):
```
<subject>, <lighting>, <shot type/lens>, <mood/style>, <technical details>
```
Example: `"a red fox sitting upright in fresh snow, soft winter diffuse light, wide shot 35mm, cinematic, high contrast"`

For `ideogram` (text-in-image):
```
<text to render as a string>, <layout>, <visual style>
```
Example: `"a vintage poster reading 'GOLDEN HOUR', centered layout, letterpress texture, warm amber palette"`

### wan frame count constraint

Wan frame counts must satisfy `frames = 4n + 1`: 5, 9, 13, 17, 21, 25, 41, 81, ...
The default (81) produces ~5 s clips. Use 17 or 9 for faster iterations.
In manifests: `shot.frames` for wan shots must satisfy this rule.

---

## 7. Implemented Pipeline Commands

The following commands are **fully implemented** and safe to use:

| Feature | Command | Notes |
|---|---|---|
| Still rendering (content-hash skip-if-fresh) | `xgen project render [--json]` | GPU-required; acquires machine-global render lock |
| Video clip animation per shot | `xgen project render --video [--json]` | Renders stills first, then clips |
| Film assembly (concat clips in storyboard order) | `xgen project assemble [--json]` | Requires rendered clips; uses ffmpeg |
| Character variant generation | `xgen project character adjust` | Generates N candidate stills via qwen-edit; requires `--image` |
| Character variant approval | `xgen project character approve` | Picks best candidate from adjust |

The planning side (`validate`, `plan`, `status`) is offline-safe (no GPU, instant).
`render`, `render --video`, and `assemble` load models and may take minutes per shot.

---

## 8. Complete Example Manifests

### 8.1 Minimal manifest

Source: `tests/fixtures/manifest-minimal.yaml` — validated by `tests/test_llm_reference_examples.py`.

```yaml
version: 1

project:
  name: "hello-xgen"
  defaults:
    model: "zimage-turbo"
    width: 512
    height: 512

characters: []

scenes:
  - id: meadow
    setting: "sunlit meadow, rolling hills"
    lighting: "golden hour, warm side light"
    style: "cinematic, photorealistic"

storyboard:
  - id: s01
    scene: meadow
    action: "a lone traveller walks toward the horizon"
    camera: "wide shot, static"
```

### 8.2 Rich cinematic manifest

Source: `tests/fixtures/manifest-cinematic.yaml` — validated by `tests/test_llm_reference_examples.py`.

```yaml
version: 1

project:
  name: "snow-fox"
  description: "A short cinematic about a red fox in winter"
  defaults:
    model: "qwen"
    edit_model: "qwen-edit"
    width: 1152
    height: 1536
    seed_base: 1000
    seed_step: 100
    video:
      backend: "mflux"
      frames: 16
      fps: 12
    output:
      binary_dir: null
    preview:
      scale: 0.5
      steps: 4
      model: "zimage-turbo"

characters:
  - id: fox
    name: "Winter Fox"
    description: "a red fox with a white-tipped tail, amber eyes, alert posture"
    refs: []
    ref_strength: 0.75
    style_tokens: "highly detailed fur, photorealistic"
    variants:
      - id: sleeping
        kind: mood
        description_delta: "curled up asleep, eyes closed, tail wrapped around body"
        derived_from: base

scenes:
  - id: snowfield
    setting: "vast open snowfield, sparse pine trees at horizon"
    lighting: "overcast winter sky, soft diffuse light, blue-grey tones"
    composition: "rule of thirds, subject left, negative space right"
    style: "cinematic, muted palette, 35mm grain"

  - id: forest_edge
    setting: "edge of a dark pine forest, snow-laden branches overhead"
    lighting: "golden hour backlight, long shadows across snow"
    style: "cinematic, warm amber tones, anamorphic lens flare"

storyboard:
  - id: s01
    scene: snowfield
    characters:
      - fox
    action: "fox trots across the snowfield, leaving paw prints"
    camera:
      size: WS
      angle: low
      composition: rule_of_thirds
      move:
        type: push_in
        magnitude: 0.4
        speed: slow
    motion:
      method: kenburns
    frames: 16

  - id: s02
    scene: snowfield
    characters:
      - fox@sleeping
    action: "fox curls into a sleeping ball in the snow"
    camera:
      size: CU
      angle: eye_level
      lens: short_tele
      bokeh: true
    continuity_from: s01
    motion:
      method: none
    keyframes:
      start:
        pose: "mid-trot, head turned"
      end:
        pose: "fully curled, eyes closed"

  - id: s03
    scene: forest_edge
    characters:
      - fox
    action: "fox pauses at the tree line, looks back over shoulder"
    camera:
      size: MCU
      angle: eye_level
      lens: normal
      move:
        type: pan
        direction: right
        speed: slow
    overrides:
      width: 1024
      height: 1024
    motion:
      method: wan
    frames: 17
```

---

## Cross-References

- `docs/prompting-with-grok.md` — Grok system prompt + command-file examples
- `docs/manifest-reference.md` — detailed field-by-field manifest documentation
- `docs/agentic-usage.md` — exit codes, JSON envelopes, error recovery patterns
- `docs/pipeline.md` — narrative pipeline overview
- `docs/video.md` — Wan backend setup and advanced video options
