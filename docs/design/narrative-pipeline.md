# Design: Narrative Pipeline (character / scene / continuity)

- Status: DRAFT — design only, no implementation
- Branch: `design/narrative-pipeline`
- Author: research analyst (Claude)
- Date: 2026-06-26
- Scope: a new `xgen` subsystem that turns a versioned **project manifest** into a
  **storyboard → consistent stills → per-shot video → assembled film** pipeline,
  driven primarily by an **LLM/agent** through the CLI.
- Companion: **`docs/design/cinematography-and-character-dev.md`** extends this design
  with (A) cinematic camera language + a still→tween motion tier and (B) evolvable
  characters (variants/states + an iterative adjustment workflow). That extension is
  additive — it changes no decision here, only layers new manifest fields, the
  `project tween` / `project character …` verbs, and new orchestrator paths on top of
  the same manifest / lockfile / DAG / `--json` / error-code conventions.

---

## 1. Goals & non-goals

### 1.1 Goals

1. **Consistent multi-shot narratives.** Render a sequence of shots in which the
   same character(s) look recognisably the same across shots and scenes, by
   conditioning generation on **per-character reference image(s)** (not LoRA
   training, not seed-only tricks).
2. **Declarative, versionable project.** All state lives in a YAML **project
   manifest** under a project directory: characters, scenes, storyboard/shots.
   Re-running the same manifest reproduces the same artifacts (explicit seeds).
3. **Reuse the existing engine.** Build entirely on xgen's working generators —
   `qwen-edit` (Qwen-Image-Edit, image→image), the t2i models, the mflux
   keyframe video backend, and **Wan2.2 I2V-14B** (`xgen video --backend wan
   --image`). No new model frameworks.
4. **Agentic-first ergonomics (PRIMARY constraint).** Every command is
   non-interactive, deterministic, idempotent/resumable, emits machine-readable
   `--json`, supports `--dry-run`, returns stable error codes, and writes to
   predictable paths. An agent can plan, act, observe, and recover without a human.
5. **Build-system semantics.** A shot is an artifact with declared inputs; the
   pipeline is a dependency graph with content-hash caching (skip-if-unchanged),
   à la Make/DVC + Terraform `plan`/`apply`.
6. **Fully documented.** New `docs/` set + `--help` text for every command/flag.

### 1.2 Non-goals (YAGNI)

- **No LoRA / DreamBooth / fine-tuning** for character identity. Reference-image
  conditioning only. (LoRA paths remain available as a manual power-user knob via
  existing config, but are not part of the narrative consistency mechanism.)
- **No audio, no dialogue, no lip-sync, no music.** Silent video only (matches
  current Wan/keyframe output).
- **No new diffusion models.** Only models already in `MODEL_REGISTRY` + the Wan
  backends already wired in `WanVideoGenerator`.
- **No GUI, no web server, no daemon.** CLI + filesystem state only.
- **Local rendering.** Stills and video render on-device via MLX; the pipeline
  calls no network provider.
- **No automatic prompt rewriting / LLM calls inside xgen.** The *agent* composes
  prompts; xgen stays deterministic. (Prompt *templating* via string substitution
  is in scope; prompt *generation* is not.)
- **No editor/timeline UI.** Assembly is a deterministic ffmpeg concat of shot
  clips in storyboard order.

### 1.3 Agentic-first principles as first-class requirements

| Principle | Concrete mechanism in this design |
|---|---|
| Deterministic / reproducible | Every shot resolves an **explicit integer seed** (manifest or derived `base + index*step`); seeds are persisted to the lockfile and the JSON sidecar. |
| Idempotent + resumable | Each shot has an **input content-hash**; `render` skips shots whose hash matches the recorded state and whose output files exist. Re-running after a crash resumes. |
| Observable state | `xgen project status --json` reports per-shot state (`pending / stills-ready / video-ready / stale / error`) and the reason for staleness. |
| Plan before act | `--dry-run` prints the resolved DAG and the actions that *would* run, with no model load — like `terraform plan`. |
| Structured output | `--json` on every command emits a stable schema (results, absolute paths, seeds, hashes, error codes). Human Rich output is the default; `--json` switches to machine mode. |
| Structured errors | Stable string **error codes** (e.g. `E_MANIFEST_INVALID`, `E_REF_MISSING`, `E_SHOT_UNKNOWN`) + non-zero exit codes, never a bare traceback, in `--json` mode. |
| No interactivity | Zero prompts/confirmations. Destructive ops require an explicit `--force`. |
| Predictable paths | Deterministic, documented output layout keyed by project + shot id. |
| Inspectable plan/cost | `--dry-run --json` includes an **estimated cost** (per-shot still count, frame count, est. Wan minutes) so an agent can budget. |

---

## 2. Survey of similar tools (concise, decision-oriented)

| Tool / pattern | What it does well | What we adopt | What we avoid |
|---|---|---|---|
| **Midjourney `--cref` (character ref) / `--sref` (style ref)** | One-flag character + style continuity from a reference image; `--cw` weights how strongly identity is enforced. | The *mental model*: a character is a **reference image + a weight**; a scene contributes a **style reference**. We expose `ref_strength` per character. | Opaque cloud behaviour; no reproducibility. We make seeds + refs explicit. |
| **ComfyUI graphs** | Fully reproducible workflow graph; seeds pinned per node; deterministic re-runs. | DAG + per-node seed pinning + content-hash caching. | Graph-authoring UX. We use a flat declarative manifest, not a node graph — far easier for an agent to emit. |
| **IP-Adapter / reference-only conditioning** | Inject a reference image's identity/style into diffusion without training. | The *concept* is exactly our consistency mechanism; we approximate it with **Qwen-Image-Edit** (place character into scene) since that is what xgen already runs. | Adding IP-Adapter weights/models (out of scope; not in `MODEL_REGISTRY`). |
| **img2img / inpaint continuity** | Re-use a prior frame/still as the latent base to carry detail forward. | Use the **previous shot's still as an optional `continuity` seed image** for the next shot in the same scene. | Heavy compositing/inpainting masks (too much UX). |
| **Storyboard / animatic tooling** | Shots as ordered cards: subject + action + camera + duration. | The **shot schema**: characters + scene + action + camera + duration/frames. | Drawing tools, timelines. |
| **Terraform `plan`/`apply`** | Show the diff before mutating; converge to declared state. | `--dry-run` = plan; `render` = apply; **lockfile** records realised state. | Remote state backends. Local lockfile only. |
| **Make / DVC** | Artifacts with declared inputs; rebuild only what changed; content hashing. | Per-shot input hash → skip-if-fresh; `--force` to rebuild; dependency edges (ref → still → clip → film). | A full DSL. The manifest *is* the dependency declaration. |

**Net design stance:** a **declarative manifest** (Terraform/DVC ergonomics) +
**reference-image conditioning** (Midjourney `--cref` mental model, realised with
Qwen-Image-Edit) + **content-hash build graph** (Make/DVC) + **explicit seeds**
(ComfyUI reproducibility). Everything an agent needs to plan, act, and resume.

---

## 3. Manifest schema (YAML)

### 3.1 Files in a project directory

```
my-film/
  xgen-project.yaml        # the manifest (hand- or agent-authored; versioned)
  xgen-project.lock.json   # realised state: hashes, seeds, artifact paths (generated)
  refs/                    # character reference images committed with the project
    ada_face.png
    ada_full.png
    rust_bot.png
  output/                  # rendered artifacts (gitignored; reproducible)
    stills/  clips/  frames/  film/
```

The manifest is the **single source of truth**. The lockfile is **derived** and
records what was actually built (for idempotency/resumability). `refs/` are inputs;
`output/` is reproducible and disposable.

### 3.2 Top-level schema

```yaml
version: 1                      # manifest schema version (int, required)
project:
  name: "ada-and-the-rustbot"   # slug-safe; used in output paths
  description: "A short about a girl and her robot in a snowy town."
  # Global defaults inherited by every shot unless overridden.
  defaults:
    model: zimage-turbo         # default t2i model for stills
    edit_model: qwen-edit       # model used to place a character ref into a scene
    width: 1152
    height: 1536
    seed_base: 1000             # deterministic seed root for the whole project
    seed_step: 100              # per-shot seed = seed_base + shot_index*seed_step
    video:
      backend: wan              # wan (I2V) | mflux (keyframes)
      frames: 81                # wan: 4n+1; mflux: keyframe count
      fps: 16

characters:
  - id: ada                     # stable id, referenced by shots (required, unique)
    name: "Ada"
    description: >
      A 9-year-old girl with short dark hair, red wool coat, freckles.
    refs:                       # one or more reference images (paths relative to manifest)
      - refs/ada_face.png       # first ref is the PRIMARY identity anchor
      - refs/ada_full.png
    ref_strength: 0.75          # 0..1 — how strongly the edit preserves the ref (see §4)
    model: zimage-turbo         # optional per-character t2i override
    seed: 4242                  # optional fixed identity seed (overrides derived seed)
    style_tokens: "cinematic, soft rim light, 35mm"   # appended to every prompt for this character
    prompt_template: "{description}, {action}, {style}"  # optional; see §3.4

  - id: rustbot
    name: "Rust"
    description: "A boxy weathered copper robot, single round eye, antenna."
    refs: [refs/rust_bot.png]
    ref_strength: 0.7

scenes:
  - id: town_square            # stable id (required, unique)
    setting: "snowy european town square at dusk, string lights"
    lighting: "warm tungsten glow against blue dusk"
    composition: "wide establishing, low camera"
    style: "cinematic, muted teal-and-orange, film grain"
    # Optional scene-level style anchor image (used as --sref-like style hint).
    style_ref: refs/town_lookdev.png

  - id: workshop
    setting: "cluttered inventor's workshop, tools on pegboard"
    lighting: "single warm desk lamp, deep shadows"
    composition: "medium two-shot"
    style: "cinematic, warm amber, shallow depth of field"

storyboard:                    # ORDERED list — render + assembly order
  - id: s01                    # stable shot id (required, unique, used in paths)
    scene: town_square         # references scenes[].id (required)
    characters: [ada, rustbot] # references characters[].id (0..N)
    action: "Ada walks into the square, Rust trailing behind, snow falling"
    camera: "slow dolly-in, eye level"
    pose: "Ada mid-stride looking up; Rust head tilted"
    duration_s: 5              # informational; frames is authoritative
    frames: 81                 # overrides project.defaults.video.frames
    # Per-shot overrides (all optional) shadow scene/character/project defaults:
    overrides:
      model: dev
      width: 1280
      height: 720
      seed: 7777
      video:
        backend: wan
        fps: 16
    # Continuity: reuse the prior shot's still as an img2img base for cohesion.
    continuity_from: null      # e.g. "s00" to chain detail forward within a scene

  - id: s02
    scene: workshop
    characters: [ada]
    action: "Ada kneels to repair Rust's antenna"
    camera: "static medium, slight handheld"
    pose: "kneeling, concentrated"
    frames: 41
    continuity_from: s01
```

### 3.3 Inheritance / propagation rules (continuity)

Resolution order for any shot field (first non-null wins):

```
shot.overrides.<field>  →  character.<field>  →  scene.<field>  →  project.defaults.<field>  →  built-in default
```

Continuity propagation across shots:

- **Identity** propagates via each character's `refs` + `ref_strength` — *every*
  shot featuring `ada` is conditioned on the same reference image(s). This is the
  primary continuity guarantee.
- **Style** propagates via `character.style_tokens` + `scene.style` (+ optional
  `scene.style_ref`), concatenated into the prompt deterministically.
- **Seed** propagates via the deterministic derivation (`seed_base + index*seed_step`)
  unless a fixed `seed` is set at character or shot level — so re-rendering one shot
  never perturbs the others.
- **Detail/temporal cohesion** (optional) propagates via `continuity_from`, which
  uses the named prior shot's still as an img2img base for the next still.

### 3.4 Prompt template

`prompt_template` is a deterministic Python `str.format`-style template with a
fixed, documented variable set — **no LLM, no inference**:

```
{description}  {action}  {camera}  {pose}  {scene_setting}  {scene_lighting}
{scene_composition}  {scene_style}  {style}  {character_names}
```

Default template (when none supplied):

```
{scene_setting}, {scene_lighting}. {character_names}: {action}. {camera}, {pose}. {scene_style}, {style}
```

The resolved prompt string is what feeds the still render (after the existing
per-model `format_prompt`, e.g. Ideogram JSON). The agent can override the template
per character or rely on the default.

---

## 4. Consistency mechanics (the heart of the design)

Honest framing up front: **reference-only consistency on a local MLX stack is
"good, not perfect."** Qwen-Image-Edit preserves identity well for restyling/placing
a subject but will drift across large pose/scene changes. The design maximises what
the available models can do and is explicit about the limits.

### 4.1 Per-shot still: how a character reference conditions the image

Two strategies, selected by whether the shot has reference-backed characters:

**Strategy A — Edit-based placement (default when characters have refs).**
For a shot with one primary character:

1. Resolve the prompt string (§3.4) describing scene + action + camera + pose.
2. Take the character's **primary reference image** (`refs[0]`).
3. Call the existing **`qwen-edit`** path: `MFluxImageGenerator.generate()` with
   `model="qwen-edit"`, `image_path=<primary ref>`, `prompt=<resolved prompt>`.
   Qwen-Image-Edit re-renders the subject into the described scene/pose while
   retaining identity features from the reference.
4. `ref_strength` maps to edit fidelity. Qwen-Image-Edit identity preservation is
   governed by steps/guidance and prompt phrasing rather than a single "strength"
   slider, so the orchestrator translates `ref_strength` into a documented
   (steps, guidance, prompt-prefix) recipe — high strength → "keep the same
   character, only change the scene"; low strength → more scene freedom. The exact
   mapping is a tuning constant documented in `docs/pipeline.md` and validated in P2.

**Strategy B — t2i with descriptive anchoring (fallback when no refs / multiple
characters).** Render with a t2i model from the resolved prompt + `style_tokens` +
fixed identity seed. Weaker identity guarantee; used when a character has no ref or
when a shot has 2+ ref-backed characters (Qwen-Image-Edit edits one subject at a
time).

**Multi-character shots (limitation + chosen approach).** Qwen-Image-Edit conditions
on one subject. For 2+ ref-backed characters we offer two documented modes:

- `compose: sequential` (default) — edit the strongest/primary character into the
  t2i base, accepting weaker fidelity on secondary characters; OR
- `compose: t2i` — Strategy B for the whole frame.

True multi-subject reference compositing (separate masks per character) is **out of
scope** for P1–P3 and flagged as a known limitation / future work.

**Continuity base (optional).** When `continuity_from` is set, the prior shot's
still is passed as the img2img/edit base instead of (or blended with) the character
ref, improving temporal cohesion within a scene at some cost to identity lock. The
default is ref-anchored (identity first); `continuity_from` is opt-in per shot.

### 4.2 Per-shot video: still → motion

Once a shot's still is rendered and approved:

- **`backend: wan` (default, recommended).** Animate the still with **Wan2.2
  I2V-14B** via the existing `WanVideoGenerator` /
  `xgen video --backend wan --image <shot-still.png>`. The still *is* the first
  frame, so the character identity in the clip is exactly the approved still →
  this is the strongest consistency path xgen has. `frames` (4n+1) and `fps` come
  from the resolved shot config.
- **`backend: mflux` (fallback).** Keyframe video via `SimpleFrameVideoGenerator`.
  Cheaper, no I2V model needed, but identity drifts frame-to-frame (each keyframe is
  re-generated). Used for quick previews / animatics.

Because the Wan path seeds motion from the *approved still*, the realistic
consistency ceiling is: **identity is locked by the still; motion may introduce
mild drift over the clip.** That is the honest expectation we document.

### 4.3 Assembly

After all shot clips exist, assemble in `storyboard` order via a deterministic
ffmpeg concat (reusing the concat-demuxer technique already in
`SimpleFrameVideoGenerator`) into `output/film/<project>.mp4`. No transitions in P3
(hard cuts); cross-fades are future work.

### 4.4 Honest limits (documented in `docs/pipeline.md`)

- Identity drift grows with large pose/scene deltas from the reference.
- Multi-character fidelity is limited (single-subject edit model).
- Wan I2V is slow (~12 min/shot at safe resolution on M-series) and memory-heavy.
- No guaranteed wardrobe/prop continuity beyond what the prompt + ref encode.
- Recommended workflow: render **stills first**, let the agent/human gate on them
  (`status`/`--json`), and only then spend the Wan budget on video.

---

## 5. CLI surface

New Typer **sub-app** mounted as `xgen project` (keeps the existing top-level
commands untouched; `app.add_typer(project_app, name="project")`). Naming and flag
conventions mirror the existing CLI (Rich default output, `-m/--model`, `-o/--output`,
the memory flags). Two global narrative flags are added to **every** sub-command:

- `--json` — emit machine-readable JSON to stdout instead of Rich panels.
- `--dry-run` — resolve + plan only; never load a model or write artifacts.

### 5.1 Command list (one line each)

| Command | Purpose |
|---|---|
| `xgen project init PATH [--name N]` | Scaffold a new project dir + starter manifest + `refs/` + `.gitignore`. |
| `xgen project validate` | Parse + schema-check the manifest; report errors with stable codes. |
| `xgen project character add\|list\|show` | CRUD characters in the manifest (ids, refs, strength, style). |
| `xgen project scene add\|list\|show` | CRUD scenes (setting, lighting, composition, style). |
| `xgen project storyboard add\|list\|show` | CRUD shots (scene, characters, action, camera, frames, overrides). |
| `xgen project plan` | Resolve the DAG and print what would render (alias: `render --dry-run`). |
| `xgen project render [--shot ID... \| --all] [--stills-only \| --video] [--force] [--json] [--dry-run]` | Build stills and/or clips for shots (the "apply"). |
| `xgen project assemble [--json] [--dry-run] [--force]` | Concat shot clips into the final film in storyboard order. |
| `xgen project status [--shot ID...] [--json]` | Report per-shot state, hashes, seeds, artifact paths, staleness reasons. |

`add` commands take all fields as **flags** (non-interactive) and write the manifest
in place; an agent may also edit the YAML directly and call `validate`.

### 5.2 `--help` text (authoritative wording for the build)

**`xgen project` (group):**
```
Narrative pipeline: turn a versioned project manifest (characters, scenes,
storyboard) into consistent stills and per-shot video, then assemble a film.
Reference-image character consistency via qwen-edit + Wan I2V. Fully local.
Designed for agent use: --json output and --dry-run on every sub-command.
```

**`xgen project init`:**
```
Scaffold a new narrative project.

Creates PATH/ with a starter xgen-project.yaml, an empty refs/ directory for
character reference images, and a .gitignore that excludes output/. Idempotent:
refuses to overwrite an existing manifest unless --force is given.

  PATH            Directory to create the project in (required).
  --name TEXT     Project name (slug-safe). Default: directory name.
  --force         Overwrite an existing manifest. Default: off.
  --json          Emit the created paths as JSON.
```

**`xgen project validate`:**
```
Parse and schema-check the manifest without rendering.

Verifies: schema version, unique ids, every shot's scene/characters resolve,
every character ref file exists, frames is 4n+1 for the wan backend, dimensions
are even. Exit 0 if valid; non-zero with a stable error code otherwise.

  --json          Emit {valid, errors:[{code,message,path}]} as JSON.
```

**`xgen project character add`:**
```
Add or update a character in the manifest (non-interactive).

  --id TEXT          Stable character id (required, unique).
  --name TEXT        Display name.
  --description TEXT Identity description used in prompts.
  --ref PATH         Reference image (repeatable; first is the primary anchor).
  --ref-strength F   Identity-preservation strength 0..1 (default 0.75).
  --model TEXT       Per-character t2i model override.
  --seed INT         Fixed identity seed override.
  --style TEXT       Style tokens appended to every prompt for this character.
  --force            Overwrite an existing character with the same id.
  --json             Emit the resulting character record as JSON.
```

**`xgen project scene add`:**
```
Add or update a scene in the manifest (non-interactive).

  --id TEXT           Stable scene id (required, unique).
  --setting TEXT      Setting / location description.
  --lighting TEXT     Lighting description.
  --composition TEXT  Framing / composition notes.
  --style TEXT        Visual style tokens for the scene.
  --style-ref PATH    Optional style-anchor image.
  --force / --json    Overwrite existing id / emit JSON.
```

**`xgen project storyboard add`:**
```
Add or update a shot in the storyboard (ordered; non-interactive).

  --id TEXT            Stable shot id (required, unique).
  --scene TEXT         Scene id this shot belongs to (required).
  --character TEXT     Character id in this shot (repeatable).
  --action TEXT        What happens in the shot.
  --camera TEXT        Camera move / angle.
  --pose TEXT          Character pose notes.
  --frames INT         Frame count (wan: 4n+1; mflux: keyframes).
  --duration FLOAT     Informational duration in seconds.
  --backend TEXT       wan | mflux for this shot.
  --model TEXT         Still model override.
  --width/--height INT Dimension overrides (rounded to even).
  --seed INT           Shot seed override.
  --continuity-from ID Reuse a prior shot's still as the img2img base.
  --after ID           Insert after shot ID (ordering). Default: append.
  --force / --json     Overwrite existing id / emit JSON.
```

**`xgen project render`:**
```
Render stills and/or video for shots (the "apply" step).

Resolves each selected shot's effective config, computes its input hash, and
builds only what is missing or stale (unless --force). Stills are rendered with
qwen-edit (reference-conditioned) or a t2i model; video animates each approved
still with Wan I2V (or mflux keyframes). Writes artifacts to output/ and records
seeds + hashes in xgen-project.lock.json.

  --shot ID         Shot id to render (repeatable). Mutually exclusive with --all.
  --all             Render every shot in the storyboard.
  --stills-only     Render stills, skip video.
  --video           Render video (requires an up-to-date still; renders it if missing).
  --force           Rebuild even if the input hash is unchanged.
  --dry-run         Print the plan (resolved DAG + actions + cost estimate); render nothing.
  --json            Emit per-shot results {shot,state,still,clip,seed,hash} as JSON.
  --max-rss FLOAT   Hard RSS cap (GB) — forwarded to the engine (esp. Wan).
  --low-ram         Evict models between shots.
```

**`xgen project assemble`:**
```
Concatenate per-shot clips into the final film, in storyboard order.

Requires every shot to have an up-to-date clip (run render --video first). Uses a
deterministic ffmpeg concat. Writes output/film/<project>.mp4.

  --force / --dry-run / --json   Rebuild / plan-only / machine output.
```

**`xgen project status`:**
```
Report pipeline state for the project (read-only; never renders).

Per shot: state (pending | stills-ready | video-ready | stale | error),
resolved seed, input hash, artifact paths, and staleness reason. Use this to let
an agent observe progress and decide what to render next.

  --shot ID    Limit to specific shot(s) (repeatable).
  --json       Emit the full state table as JSON.
```

### 5.3 Example agent-driven session

```bash
# 1. Scaffold (machine-readable paths back to the agent)
xgen project init ./ada-film --name ada-and-the-rustbot --json

# 2. Declare characters with reference images
xgen project character add --id ada --name Ada \
  --description "9-year-old girl, short dark hair, red wool coat, freckles" \
  --ref refs/ada_face.png --ref refs/ada_full.png --ref-strength 0.8 --json
xgen project character add --id rustbot --name Rust \
  --description "boxy weathered copper robot, single round eye" \
  --ref refs/rust_bot.png --json

# 3. Declare scenes + shots
xgen project scene add --id town_square \
  --setting "snowy town square at dusk, string lights" \
  --lighting "warm tungsten against blue dusk" --style "cinematic, teal-orange" --json
xgen project storyboard add --id s01 --scene town_square \
  --character ada --character rustbot \
  --action "Ada walks in, Rust trailing, snow falling" \
  --camera "slow dolly-in" --frames 81 --backend wan --json

# 4. Validate, then PLAN before spending compute
xgen project validate --json
xgen project render --all --stills-only --dry-run --json   # cost estimate, no render

# 5. Render stills, observe, gate
xgen project render --all --stills-only --json
xgen project status --json        # agent inspects stills-ready state + paths

# 6. Spend the expensive Wan budget only after stills look right
xgen project render --shot s01 --video --max-rss 90 --json

# 7. Assemble
xgen project assemble --json
```

### 5.4 `--json` output schema (stable contract)

```json
{
  "ok": true,
  "command": "render",
  "project": "ada-and-the-rustbot",
  "results": [
    {
      "shot": "s01",
      "state": "video-ready",
      "still": "/abs/ada-film/output/stills/s01_<hash>.png",
      "clip":  "/abs/ada-film/output/clips/s01_<hash>.mp4",
      "seed": 1000,
      "input_hash": "sha256:ab12…",
      "cached": false,
      "elapsed_s": 731.4
    }
  ],
  "errors": []
}
```

Error shape (non-zero exit):

```json
{ "ok": false, "command": "render",
  "errors": [ { "code": "E_REF_MISSING", "shot": "s01",
                "message": "character 'ada' ref not found: refs/ada_face.png" } ] }
```

**Error codes (initial set):** `E_MANIFEST_NOT_FOUND`, `E_MANIFEST_INVALID`,
`E_SCHEMA_VERSION`, `E_DUPLICATE_ID`, `E_SHOT_UNKNOWN`, `E_SCENE_UNKNOWN`,
`E_CHARACTER_UNKNOWN`, `E_REF_MISSING`, `E_FRAMES_INVALID` (not 4n+1 for wan),
`E_DIM_INVALID`, `E_BACKEND_UNAVAILABLE` (wan venv missing),
`E_STILL_MISSING` (video requested with no still), `E_FFMPEG_MISSING`,
`E_RENDER_FAILED`, `E_RSS_EXCEEDED`. Codes are stable, documented, and unit-tested.

---

## 6. Pipeline execution & state

### 6.1 Dependency / build model

Per shot, the dependency chain is:

```
character.refs[] + resolved prompt + scene + shot config  ──▶  STILL  ──▶  CLIP  ──▶  (project) FILM
        (inputs)                                              (qwen-edit)   (Wan I2V)    (ffmpeg concat)
```

The orchestrator builds a DAG: each shot's STILL depends on its inputs; CLIP
depends on STILL; FILM depends on all CLIPs in order. `continuity_from` adds an edge
from a prior shot's STILL to this shot's STILL.

### 6.2 Input hashing & idempotency (skip-if-fresh)

For each artifact, compute a **content hash** over its inputs:

- **STILL hash** = sha256 of: resolved prompt string, model, width, height, steps,
  guidance, seed, `ref_strength`, and the **bytes of each character ref file**
  (so editing a ref invalidates the still), plus `continuity_from` still hash if set.
- **CLIP hash** = sha256 of: STILL hash + backend + frames + fps + (wan tiling/compile flags).
- **FILM hash** = sha256 of ordered CLIP hashes + fps.

`render` skips an artifact when **(a)** the recorded hash in the lockfile equals the
freshly computed hash **and (b)** the output file exists. `--force` bypasses the skip.
This gives Make/DVC semantics: change a ref, a prompt field, or a seed → only the
affected shots rebuild; everything else is reused. This is also what makes runs
**resumable**: a crash mid-batch leaves completed shots cached.

### 6.3 Lockfile (`xgen-project.lock.json`)

Generated, machine-owned record of realised state:

```json
{
  "version": 1,
  "shots": {
    "s01": {
      "still": { "path": "output/stills/s01_ab12.png", "hash": "sha256:ab12…", "seed": 1000 },
      "clip":  { "path": "output/clips/s01_cd34.mp4",  "hash": "sha256:cd34…" },
      "rendered_at": "2026-06-26T14:23:35Z"
    }
  },
  "film": { "path": "output/film/ada-and-the-rustbot.mp4", "hash": "sha256:ef56…" }
}
```

`status` diffs current resolved hashes against the lockfile to classify each shot
(`pending / stills-ready / video-ready / stale`) and explain *why* it is stale (e.g.
"ref bytes changed", "prompt field 'action' changed", "seed changed").

### 6.4 Output layout (predictable, per-project, per-shot)

All artifacts live **under the project directory** (not the global dated
`output/YYYY-MM-DD/`), so a project is self-contained and reproducible:

```
<project>/output/
  stills/  s01_<stillhash8>.png   s01_<stillhash8>.json   # sidecar mirrors existing scheme
  frames/  s01/ ...               # mflux keyframe intermediates (when backend=mflux)
  clips/   s01_<cliphash8>.mp4
  film/    <project>.mp4
```

Filenames embed the **shot id + short hash** → deterministic, collision-safe, and
self-documenting (the existing generators already produce JSON sidecars; we reuse
that). Note this deliberately *overrides* the global date-nesting for narrative
output via the request's `output_dir`, which the generators already honour.

---

## 7. Architecture

### 7.1 New modules (all pydantic, mypy --strict-friendly, lazy heavy imports)

```
src/xgen/project/
  __init__.py
  schema.py        # pydantic models: Manifest, ProjectDefaults, Character, Scene, Shot, ResolvedShot
  loader.py        # load/parse/dump YAML <-> Manifest; ruamel/pyyaml; schema-version check
  resolve.py       # inheritance resolution (§3.3) -> ResolvedShot; deterministic seed derivation
  prompt.py        # prompt_template expansion (str.format with the fixed variable set)
  hashing.py       # input content-hash functions (still/clip/film) over inputs + ref bytes
  lockfile.py      # read/write xgen-project.lock.json; state classification for `status`
  errors.py        # ProjectError(code, message, shot?) + the stable error-code constants
  orchestrator.py  # the build engine: DAG, skip-if-fresh, calls existing generators
  cli.py           # the `xgen project` Typer sub-app (mounted from xgen.cli)
```

- **`schema.py`** — pure pydantic v2 models mirroring `models.py` style. `Manifest`
  validates ids unique, frames 4n+1 when backend wan, even dimensions, refs are
  relative paths. No I/O, no heavy imports → unit-testable with no network/MLX.
- **`resolve.py`** — produces a `ResolvedShot` (a flat, fully-defaulted record) that
  carries everything needed to build a `GenerationRequest`. Deterministic; pure.
- **`orchestrator.py`** — the only module that touches generators. It:
  1. resolves shots, computes hashes, consults the lockfile;
  2. for stills: builds a `GenerationRequest` and calls **`MFluxImageGenerator`**
     (model `qwen-edit` with `image_path=ref` for Strategy A, or a t2i model);
  3. for clips: calls **`WanVideoGenerator`** (I2V from the still) or
     **`SimpleFrameVideoGenerator`**;
  4. for the film: deterministic ffmpeg concat;
  5. updates the lockfile and emits results.
  Imports of generators stay **inside methods** (lazy), matching the existing
  "mflux imports are lazy" convention so `--help`/validate/plan/status never load MLX.

### 7.2 Reuse of existing engine (no reinvention)

| Need | Reused component |
|---|---|
| Reference-conditioned still | `MFluxImageGenerator.generate()` + `qwen-edit` registry entry (`image_path`). |
| t2i still | `MFluxImageGenerator` + any `MODEL_REGISTRY` t2i model. |
| Per-model prompt shaping | `prompt_formatter.format_prompt` (already called inside the generator). |
| Still → video (I2V) | `WanVideoGenerator` (`--backend wan --image`), Wan2.2 I2V-14B path + preflight guard. |
| Keyframe video fallback | `SimpleFrameVideoGenerator`. |
| ffmpeg concat | The concat-demuxer technique already in `SimpleFrameVideoGenerator`. |
| Collision-safe naming + JSON sidecar | `_build_output_stem` pattern + the generator's sidecar writer (reused/extended). |
| Memory safety | `AppConfig`, `_ensure_mlx_configured`, `MemoryGuard`, `--max-rss` forwarded into requests/generators unchanged. |
| Request/result types | `GenerationRequest`, `ImageResult`, `VideoResult`. |

The orchestrator constructs the **same `GenerationRequest`** the existing CLI builds,
so memory guards, output naming, lazy imports, and per-model prompt formatting all
apply for free.

### 7.3 Config integration

Add a small number of `XGEN_*` fields to `AppConfig` (defaults only; no behaviour
change for existing commands):

- `narrative_default_edit_model: str = "qwen-edit"`
- `narrative_default_video_backend: str = "wan"`
- `narrative_manifest_name: str = "xgen-project.yaml"`

Project `defaults` in the manifest override these; CLI flags override the manifest.
The existing memory flags (`--max-rss`, `--low-ram`, `--max-memory`) are accepted on
`render`/`assemble` and forwarded via `_build_effective_config`.

### 7.4 New dependency

YAML parsing requires one dependency. **Recommendation: `ruamel.yaml`** (round-trip
preservation so `character add` edits don't reorder/destroy comments), or `pyyaml`
if round-trip fidelity is not required. Either is pure-Python and network-free. This
is the only stack addition and must be confirmed (CLAUDE.md: "Stack is fixed… do NOT
add new frameworks… without discussion").

---

## 8. Docs & help plan

### 8.1 New `docs/` files

| File | Contents |
|---|---|
| `docs/pipeline.md` | Concept overview; the still→video→assemble flow; consistency mechanics and **honest limits**; cost/time guidance (Wan ~12 min/shot); recommended stills-first workflow. |
| `docs/manifest-reference.md` | Full manifest schema: every field, types, defaults, inheritance rules (§3.3), prompt-template variables, worked example, lockfile description. |
| `docs/agentic-usage.md` | How an agent drives the pipeline: `--json` schemas, error-code table, `--dry-run`/plan semantics, idempotency/resumability, a full scripted session, exit codes. |

### 8.2 Updates to existing docs

- `docs/README.md` — add the three new docs to the table of contents + a one-line
  "Narrative pipeline" entry; add `xgen project --help` to the help list.
- `docs/usage.md` — new "## xgen project" section with the sub-command tables
  (mirroring the existing image/video/batch table format).
- `CLAUDE.md` — add a "Narrative pipeline" row to Key modules; note the new
  `xgen project` command group and the YAML dependency.
- `DEVELOPER.md` — "Adding a shot type / consistency strategy" note.

### 8.3 `--help` coverage

Every command and flag in §5.2 ships with the wording above. `--help` tests
(CliRunner, no model load) assert each sub-command name and its agentic flags
(`--json`, `--dry-run`, `--force`) appear — same pattern as the existing CLI tests.

---

## 9. Phased implementation plan

Effort estimates assume one engineer familiar with the codebase. Each phase is
independently shippable and passes `make check` (ruff + mypy --strict + pytest,
no network).

### Phase 1 — Manifest + CRUD + state (foundation). ~3–4 days

- **Deliverables:** `project/schema.py`, `loader.py`, `resolve.py`, `prompt.py`,
  `errors.py`, `lockfile.py`; `xgen project` sub-app with `init`, `validate`,
  `character/scene/storyboard add|list|show`, `status`; `--json` everywhere; YAML
  dependency added.
- **Tests:** schema validation (unique ids, 4n+1, even dims, ref-exists), inheritance
  resolution, deterministic seed derivation, prompt-template expansion, lockfile
  read/write + state classification, `--json` schema, all `--help`. **No MLX/network.**
- **Acceptance:** an agent can scaffold a project, declare characters/scenes/shots,
  `validate`, and read `status --json` — with zero model loads and a green `make check`.

### Phase 2 — Still rendering with reference conditioning + caching. ~4–6 days

- **Deliverables:** `orchestrator.py` still path; `hashing.py`; `render
  --stills-only [--shot|--all] [--force] [--dry-run] [--json]`; Strategy A
  (qwen-edit ref placement) + Strategy B (t2i fallback) + `ref_strength` recipe;
  content-hash skip-if-fresh; lockfile updates; per-shot JSON sidecars.
- **Tests:** unit — hashing stability + invalidation (ref bytes / prompt / seed),
  skip-if-fresh logic, request construction (mock generator), `--dry-run` renders
  nothing, error codes. Integration (`@pytest.mark.integration`, skipped by default):
  one real qwen-edit still.
- **Acceptance:** `render --all --stills-only` produces one still per shot; re-running
  is a no-op (cached); editing a ref or prompt rebuilds only affected shots; `--force`
  always rebuilds; `--dry-run` prints a plan + cost estimate with no model load.
- **Risk gate:** evaluate real reference-consistency quality here and tune the
  `ref_strength`→(steps,guidance,prompt) mapping before investing in video.

### Phase 3 — Shot → video + assembly. ~3–5 days

- **Deliverables:** orchestrator clip path (Wan I2V from still; mflux keyframe
  fallback); `render --video`; `assemble`; CLIP/FILM hashing; `--max-rss`/`--low-ram`
  forwarding; `E_BACKEND_UNAVAILABLE` preflight reuse.
- **Tests:** unit — clip request construction (mock `WanVideoGenerator`), assemble
  concat command, video requested without still → `E_STILL_MISSING`, hash
  invalidation. Integration: one real Wan I2V clip + assemble (skipped by default).
- **Acceptance:** `render --shot s01 --video` animates the approved still; `assemble`
  concatenates clips in storyboard order into `output/film/<project>.mp4`; caching
  applies; RSS guard active for Wan.

### Phase 4 — Docs, help polish, end-to-end tests. ~2–3 days

- **Deliverables:** `docs/pipeline.md`, `docs/manifest-reference.md`,
  `docs/agentic-usage.md`; updates to `README`/`usage.md`/`CLAUDE.md`/`DEVELOPER.md`;
  a tiny example project under `examples/` (no committed weights/outputs).
- **Tests:** `--help` coverage for every command/flag; a no-network end-to-end test
  that runs init → add → validate → status → `render --dry-run` with mocked generators.
- **Acceptance:** every flag in §5.2 documented + in `--help`; `make check` green;
  an agent can follow `docs/agentic-usage.md` start-to-finish.

### 9.1 Risks & mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Reference-only consistency may underwhelm** (the core promise). | High | Gate at end of P2 on real qwen-edit output; document honest limits; stills-first workflow so quality is judged before spending video budget; keep `ref_strength` recipe tunable. |
| **Wan I2V cost/time** (~12 min/shot, memory-heavy). | High | Default to stills-first; `--dry-run` cost estimate; aggressive caching (never re-render a fresh clip); forward `--max-rss`; mflux keyframe fallback for previews. |
| **Memory / OOM during Wan** (the 100 GB incident). | High | Reuse existing `WanVideoGenerator` RSS watchdog + preflight; surface `E_RSS_EXCEEDED`; document safe resolutions. |
| **Multi-character fidelity** (single-subject edit model). | Medium | Documented limitation; `compose: sequential\|t2i` modes; true multi-ref compositing is future work. |
| **New YAML dependency** vs "stack is fixed". | Medium | Flag for explicit approval (§7.4); single pure-Python dep; isolated to `loader.py`. |
| **Manifest/lockfile drift or corruption.** | Low | Lockfile is regenerable; `status` explains staleness; `--force` rebuilds; manifest is the source of truth. |

---

## 10. Open decisions to confirm before build

1. **YAML library:** approve adding `ruamel.yaml` (round-trip, comment-preserving)
   vs `pyyaml` (simpler, lossy on `add` edits)? (Only stack addition.)
2. **Command namespace:** `xgen project …` (chosen) vs `xgen narrative …` vs a flat
   `xgen storyboard/render`? `project` reads well and groups cleanly.
3. **Output location:** artifacts **under the project dir** (chosen, self-contained)
   vs the global `output/YYYY-MM-DD/`? Confirm the override is acceptable.
4. **`ref_strength` semantics:** approve mapping it to a documented
   (steps, guidance, prompt-prefix) recipe for qwen-edit rather than a literal
   denoise-strength slider (which mflux's Qwen-Image-Edit path does not expose).
5. **Multi-character default:** `compose: sequential` (primary char edited in,
   others weaker) vs `compose: t2i` (whole-frame t2i) as the default?
6. **Phase 2 quality bar:** what is "good enough" identity consistency to greenlight
   Phase 3 — a subjective human/agent gate, or a defined check?
```
