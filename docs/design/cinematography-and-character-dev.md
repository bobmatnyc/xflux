# Design: Cinematic Camera, Tweening & Character Development

- Status: DRAFT — design only, no implementation
- Branch: `design/pipeline-cinematography`
- Author: research analyst (Claude)
- Date: 2026-06-26
- Scope: an **extension** to `docs/design/narrative-pipeline.md` adding two capability
  areas: (A) **cinematic camera language + a still→tween motion workflow**, and
  (B) **evolvable characters** (variants/states + an iterative adjustment workflow).
- Relationship to the base design: this document is **additive**. It does not change
  any decision in `narrative-pipeline.md`; it layers new manifest fields, two new
  CLI verbs (`project tween`, `project character …`), and new orchestrator paths on
  top of the existing manifest / lockfile / DAG / `--json` / error-code conventions.
  Cross-references use the form *NP §x* for `narrative-pipeline.md`.

> **Read NP first.** This extension assumes the reference-image consistency model
> (NP §4), the inheritance/propagation rules (NP §3.3), the build/hash/lockfile
> model (NP §6), the `xgen project` sub-app (NP §5), and the agentic-first contract
> (NP §1.3). Everything here obeys those same rules: deterministic, idempotent,
> `--json` everywhere, `--dry-run` everywhere, stable error codes, no interactivity.

---

## Part A — Cinematic camera language & the still→tween workflow

### A1. Goal & honest framing

Make **camera and framing first-class** in the Shot schema (so an agent can specify
a shot the way a DP/storyboard artist would), and define a **"tween" (in-betweening)
motion tier** that develops movement from stills *cheaply and deterministically*
before (or instead of) spending the expensive Wan I2V budget.

Honest framing up front (expanded in A7):

- **Camera-move tweens are 2.5-D, not real parallax.** A Ken-Burns pan/zoom/crop on a
  single flat still moves the *frame* over the image; it cannot reveal occluded
  geometry or produce true depth parallax. Orbit/arc/crane-with-rotation **cannot** be
  faked this way and are routed to Wan I2V.
- **Frame interpolation (`minterpolate`) artifacts** on large pose/framing deltas
  (ghosting, warping, edge tearing). It is honest only for *small* deltas.
- **Wan I2V is the only true generative motion**, and it costs ~12 min/shot and is
  memory-heavy (NP §4.4). The whole point of the tween tier is to avoid spending it
  until the agent has cheaply previewed the motion intent.

### A2. New Shot schema: cinematic shot attributes

A new optional `shot.camera` **object** replaces (and supersedes) the free-text
`camera:` string from NP §3.2. For backward compatibility the loader accepts the old
`camera: "<text>"` form and treats it as `camera.notes`. All fields are optional;
every field has a documented default and an enum (agent-friendly + human-readable).

```yaml
storyboard:
  - id: s01
    scene: town_square
    characters: [ada@winter_coat, rustbot]   # @variant — see Part B
    action: "Ada walks into the square, Rust trailing, snow falling"
    camera:
      size: WS            # shot SIZE  (see A2.1)
      angle: low          # camera ANGLE (see A2.2)
      dutch_deg: 0        # canted-angle roll in degrees (only meaningful for angle: dutch or any tilt)
      composition: rule_of_thirds   # FRAMING (see A2.3)
      headroom: normal              # tight | normal | loose
      lead_room: right              # none | left | right | up | down  (a.k.a. nose/look room)
      lens: wide          # LENS / focal hint (see A2.4)
      focal_mm: 24        # optional explicit focal length (overrides `lens` enum in the prompt)
      dof: deep           # depth of field: shallow | deep
      bokeh: false        # creamy-background hint (implies dof: shallow when true)
      move:               # camera MOVEMENT (see A2.5) — single move or a list of moves
        type: push_in
        direction: in
        magnitude: 0.6    # 0..1 normalized travel (or small|medium|large → 0.25|0.5|0.85)
        speed: slow       # slow | medium | fast  → maps to easing + per-frame increment
      notes: "string lights bokeh in background"   # free-text escape hatch, appended verbatim
    keyframes:            # optional start/end development (see A4)
      start: { pose: "mid-stride, looking up" }
      end:   { pose: "stopped, gazing at the tower", camera: { size: MCU } }
    motion:
      method: kenburns    # none | kenburns | interpolate | wan  (see A3 / A5)
```

#### A2.1 Shot SIZE — `camera.size`

Enum (wide→tight ordering documented): `EWS` (extreme wide / establishing),
`WS`/`LS` (wide / long), `MLS` (medium long / "cowboy"), `MS` (medium),
`MCU` (medium close-up), `CU` (close-up), `ECU` (extreme close-up).
Default: `MS`.

#### A2.2 Camera ANGLE — `camera.angle`

Enum: `eye_level` (default), `low` (looking up — power/heroism), `high` (looking
down — vulnerability), `dutch` (canted/roll; magnitude in `dutch_deg`),
`birds_eye` (top-down), `worms_eye` (ground-up extreme), `ots`
(over-the-shoulder — pairs with a foreground character; see A2.6).

#### A2.3 FRAMING / composition — `camera.composition` + modifiers

`composition` enum: `rule_of_thirds` (default), `centered` (symmetry),
`golden` (golden-ratio), `frame_in_frame`, `leading_lines`.
Modifiers: `headroom` (`tight|normal|loose`) and `lead_room`/nose-room
(`none|left|right|up|down`) — the empty space the subject looks/moves *into*.

#### A2.4 LENS / depth — `camera.lens`, `focal_mm`, `dof`, `bokeh`

`lens` enum: `ultrawide` (~16mm), `wide` (~24–35mm), `normal` (~50mm),
`short_tele` (~85mm), `telephoto` (~135mm+). Optional `focal_mm:int` gives an
explicit hint that overrides the enum in prompt text. `dof`: `shallow|deep`
(default `deep` for wide, `shallow` for tele — resolved, not hard-coded).
`bokeh:bool` (true implies `dof: shallow`).

#### A2.5 Camera MOVEMENT — `camera.move` (object or list)

`type` enum with documented direction semantics:

| `type` | `direction` values | Real-world meaning |
|---|---|---|
| `static` | — | locked-off, no movement (default) |
| `pan` | `left` \| `right` | rotate horizontally about the tripod |
| `tilt` | `up` \| `down` | rotate vertically about the tripod |
| `dolly` / `push_in` / `pull_out` | `in` \| `out` | camera body moves toward/away |
| `truck` / `track` | `left` \| `right` | camera body slides laterally |
| `pedestal` | `up` \| `down` | camera body moves vertically |
| `zoom` | `in` \| `out` | focal-length change (no body move) |
| `crane` / `jib` | `up` \| `down` (+ optional `in`/`out`) | boom arm raises/lowers |
| `orbit` / `arc` | `left` \| `right` | camera circles the subject |
| `handheld` | — | organic jitter |
| `steadicam` | `left`\|`right`\|`in`\|`out` | smooth gliding move |

`magnitude` (0..1 or `small|medium|large`) = how far; `speed`
(`slow|medium|fast`) = easing curve + per-frame increment (A5.3). `move` may be a
**list** for compound moves (e.g. push-in + slight pan); the synthesizer composes
them (A5.4), and any move that requires true 3-D (`orbit`/`arc`, `crane` with
rotation) forces `motion.method: wan` (A5.5).

#### A2.6 `ots` (over-the-shoulder) note

`angle: ots` is a *composition intent*, not a transform. In Strategy A/B (NP §4.1)
it is rendered as a prompt cue ("over-the-shoulder framing, foreground shoulder
soft"); true OTS compositing of a second character is out of scope (same single-
subject-edit limitation as NP §4.1 multi-character).

### A3. How each attribute maps to BOTH stages

Every cinematic attribute resolves into **two deterministic artifacts**: a phrase
appended to the **still prompt** (the t2i / `qwen-edit` step, NP §4.1) **and** a
parameter for the **motion** stage (A5). A pure function
`render_camera(camera) -> (prompt_fragment, transform_params)` lives in a new
`project/camera.py` (pure, no MLX, unit-testable — same discipline as NP §7.1).

| Attribute | (a) STILL prompt fragment (composition/lens described to t2i/qwen-edit) | (b) MOTION parameter (video stage) |
|---|---|---|
| `size` | "extreme wide establishing shot" … "extreme close-up" + target subject scale | sets the **base crop rectangle** for Ken-Burns (tighter size = smaller start crop) |
| `angle` | "low-angle shot, camera looking up" etc. | informs Wan motion-cue prompt; `dutch_deg` → **post-render roll** (A5.6) |
| `composition` + `headroom` + `lead_room` | "rule-of-thirds, subject on left third, generous lead room to the right" | lead-room direction biases the **default pan direction** if `move` is omitted |
| `lens`/`focal_mm`/`dof`/`bokeh` | "shot on 24mm wide lens, deep focus" / "85mm, shallow depth of field, creamy bokeh" | `dof: shallow` slightly **reduces** Ken-Burns zoom range (bokeh hides parallax absence); Wan motion-cue prompt inherits lens language |
| `move` | usually **no** still effect (motion lives in the video stage); `orbit` start framing influences the still | the **primary** driver of the Ken-Burns transform (A5.2) and the Wan motion-cue prompt (A5.5) |
| `notes` | appended verbatim to the prompt | appended verbatim to the Wan motion-cue prompt |

The still prompt fragment is concatenated into the existing prompt template (NP §3.4)
via two new template variables `{camera}` (already present) and `{lens}` — so the
per-model `format_prompt` (Ideogram JSON etc., NP §7.2) still applies unchanged.

### A4. Keyframes: start framing/pose and optional end

A shot may declare `keyframes.start` and optional `keyframes.end`, each an override
bag for `{pose, camera, action}`. Semantics by `motion.method`:

- **`none`** — render only the `start` still (or the shot's base framing). No motion.
- **`kenburns`** — render **one** still (start), then synthesize the *end framing*
  purely as a camera transform computed from `camera.move` (A5.2). `keyframes.end`
  may override the move target but renders **no** second still. Cheapest.
- **`interpolate`** — render **two** stills (start and end), then optically
  interpolate between them (A5.7). Use for pose A→B or framing A→B with **small**
  deltas. Both stills are reference-anchored (NP §4.1) so identity is held at both ends.
- **`wan`** — render **one** still (start) and animate it generatively, with the
  end pose/camera expressed as a **motion-cue prompt** (A5.5). True motion; expensive.

### A5. The tween motion tier (concrete, honest, Apple-Silicon-local)

The base design has two video backends (NP §4.2): `wan` (I2V) and `mflux`
(keyframes). This extension adds a **tween tier** of two *cheap, deterministic,
ffmpeg-only* methods that need **no diffusion model**: `kenburns` and `interpolate`.
The full `motion.method` enum is therefore `none | kenburns | interpolate | wan`
(and `mflux` keyframes remains available as the legacy preview backend). These slot
into the existing CLIP build step (NP §6.1): a shot's CLIP is produced by whichever
method `motion.method` selects.

#### A5.1 Method (i) — camera-move synthesis (Ken-Burns) — `kenburns`

Single still → MP4 via an ffmpeg `zoompan`/`crop` transform computed from
`camera.move`. Cost: **seconds**, CPU-only, fully deterministic, no model load.

- **Quality/limits (honest):** 2.5-D only. Pans/tilts/trucks/pedestals are frame
  translations over a flat image; push-in/pull-out/zoom are scale ramps. There is
  **no parallax, no disocclusion, no subject-internal motion** (the character does
  not actually move — only the camera does). Great for establishing shots, slow
  pushes, animatics, and "alive but static" coverage. Bad for anything needing the
  subject to *act*.
- **Implementation sketch (no code):** over-render or up-scale the still to leave
  crop margin, then drive `zoompan` with `z`, `x`, `y` expressions whose endpoints
  come from `transform_params` (A5.2) and whose per-frame step is `1/frames`.

#### A5.2 Deterministic parameterization of the Ken-Burns transform

`camera.move` → exact transform endpoints (documented constants, reproducible byte
-for-byte given the same move + `frames` + dimensions):

| `move.type` (direction) | Transform | Endpoint formula (m = `magnitude`) |
|---|---|---|
| `push_in` / `dolly in` / `zoom in` | scale ramp | `z: 1.0 → 1.0 + 0.18*m` |
| `pull_out` / `dolly out` / `zoom out` | scale ramp | `z: 1.0 + 0.18*m → 1.0` |
| `pan right` / `truck right` | x translate | `x: 0 → MARGIN_X*m` |
| `pan left` / `truck left` | x translate | `x: MARGIN_X*m → 0` |
| `tilt up` / `pedestal up` | y translate | `y: MARGIN_Y*m → 0` |
| `tilt down` / `pedestal down` | y translate | `y: 0 → MARGIN_Y*m` |
| `crane up`/`down` | y translate (+ optional z) | as pedestal, plus push if `in`/`out` set |
| `handheld` | seeded jitter overlay | small sinusoidal x/y from `seed` (A5.3) |
| `steadicam` | eased translate/scale | as pan/push with a smoother easing curve |
| `orbit`/`arc`, `crane`+rotate | **unsupported in 2.5-D** | → forces `motion.method: wan` (A5.5) |

`MARGIN_X`/`MARGIN_Y` are the crop margins reserved by the over-render. `size`
sets the base crop rectangle (A3). `dof: shallow`/`bokeh` multiplies the scale
range by 0.8 (less travel reads better when the background is already soft).
Compound `move` lists sum their x/y/z contributions (clamped to the margin).

#### A5.3 Speed → easing & frame count

`speed` maps to an easing curve and the per-frame increment: `slow` → ease-in-out
over `frames`; `medium` → linear; `fast` → ease-out over fewer effective frames.
`frames`/`fps` come from the resolved shot config (NP §3.2). `handheld` jitter is
derived from the shot's resolved **seed** (NP §1.3) so it is reproducible.

#### A5.4 Determinism guarantee

Given `(camera.move, size, dof, frames, fps, width, height, seed)`, the emitted
ffmpeg filter string is a pure function — the same inputs always produce the same
filtergraph, hence the same MP4. This filter string is folded into the **CLIP input
hash** (NP §6.2) so changing a move/magnitude/speed invalidates only that shot's clip.

#### A5.5 Method (iii) — Wan I2V generative motion — `wan`

The start still + a **motion-cue prompt** drive Wan2.2 I2V-14B (existing
`WanVideoGenerator`, NP §7.2). This is the only tier with **true** generative
motion (subject acts, cloth/snow/hair move, real-ish camera moves including
`orbit`/`arc`). The motion-cue prompt is assembled deterministically from
`camera.move` + `keyframes.end` + `notes` (e.g. "slow push-in, snow falling, she
turns to look up") by `render_camera`. Cost/limits per NP §4.4 (~12 min/shot,
memory-heavy, RSS-guarded). Camera moves that Ken-Burns cannot fake are **only**
available here.

#### A5.6 Dutch angle / roll post-process

`dutch_deg != 0` is applied as a deterministic post-render rotation+crop (ffmpeg
`rotate`/`crop`) on the still **and** carried into the Wan motion-cue prompt. Because
rotation introduces empty corners, the still is over-rendered (or the crop tightened)
so no black wedges remain — documented as a fixed recipe.

#### A5.7 Method (ii) — frame interpolation — `interpolate`

Two stills (start, end from A4) → ffmpeg `minterpolate` (motion-compensated optical
flow, `mi_mode=mci`) to synthesize in-between frames at the target `fps`. Cost:
**tens of seconds**, CPU-only, deterministic.

- **Quality/limits (honest):** optical-flow interpolation **artifacts** on large
  deltas — ghosting, rubber-warping, edge tearing — because it has no semantic model
  of the subject. Honest only for *small* pose/framing changes (a blink, a slight
  head turn, a small push where both ends are rendered). For large changes prefer Wan.
- **Optional higher quality:** if a **local** RIFE/FILM implementation is present, it
  can replace `minterpolate` for better results. We **do not assume** one exists; it
  is an optional, detected enhancement (a new `E_INTERP_BACKEND_UNAVAILABLE` only if a
  user explicitly selects `--interp rife` without it installed). Default is
  `minterpolate` (always available with ffmpeg).

#### A5.8 When to use which (recommendation)

| Situation | Method | Why |
|---|---|---|
| Establishing/transitional shot, no subject acting | `kenburns` | seconds, deterministic, "alive" without Wan cost |
| Quick animatic / cost-free motion preview of the whole film | `kenburns` (all shots) | budget the storyboard before any diffusion |
| Two rendered stills, **small** pose/framing delta | `interpolate` | cheap A→B without a model |
| Subject must act; cloth/snow/hair; orbit/arc; hero shots | `wan` | only true generative motion |
| Large pose change, or `interpolate` artifacts unacceptably | `wan` | flow interpolation breaks down |

Layering on the existing backends: `kenburns`/`interpolate` are a **cheap tier that
sits in front of** Wan. Recommended agent loop: render stills → `kenburns` preview of
every shot (cheap) → gate on motion intent → promote only hero shots to `wan`. This
mirrors NP's stills-first discipline (NP §4.4) one level deeper: **motion-preview-first**.

### A6. CLI / manifest impact (Part A)

**New manifest fields:** `shot.camera` (object, A2), `shot.keyframes` (A4),
`shot.motion.method` (A5). Backward-compatible: old `camera: "<text>"` →
`camera.notes`; absent `motion` → defaults to `wan` if a still has refs (preserving NP
behavior) unless overridden.

**New / extended commands** (all inherit `--json` + `--dry-run`, NP §5):

- `xgen project storyboard add` gains camera/keyframe/motion flags:
  `--size`, `--angle`, `--dutch-deg`, `--composition`, `--headroom`, `--lead-room`,
  `--lens`, `--focal-mm`, `--dof/--no-dof-shallow`, `--bokeh`, `--move`,
  `--move-direction`, `--move-magnitude`, `--move-speed`, `--motion {none|kenburns|interpolate|wan}`,
  `--kf-start-pose`, `--kf-end-pose`.
- `xgen project render` gains `--motion {…}` to **override** the per-shot method for a
  run (e.g. force `--motion kenburns` for a cheap pass over `--all`).
- **`xgen project tween`** — new convenience step: build CLIPs using only the cheap
  tier (`kenburns`/`interpolate`) for the selected shots, regardless of each shot's
  declared `motion.method`. Exactly `render --video` constrained to the no-model
  methods, so an agent can cheaply produce a full motion preview without touching
  Wan. Flags: `[--shot ID… | --all] [--method kenburns|interpolate] [--force] [--json] [--dry-run]`.

`xgen project tween` **`--help`** (authoritative wording):
```
Develop motion from stills using the cheap, deterministic tween tier
(Ken-Burns camera moves or optical-flow interpolation) — no diffusion model,
no Wan budget. Produces per-shot preview clips so an agent can review motion
intent before promoting hero shots to Wan I2V via `render --video`.

  --shot ID     Shot id to tween (repeatable). Mutually exclusive with --all.
  --all         Tween every shot in the storyboard.
  --method      kenburns (camera move on one still) | interpolate (between two stills).
                Default: per-shot motion.method, falling back to kenburns.
  --force       Rebuild even if the clip input hash is unchanged.
  --dry-run     Print the plan (filtergraph + cost) ; render nothing.
  --json        Emit per-shot results {shot, method, clip, hash, elapsed_s}.
```

**`plan` / `status` show camera + tween work and cost.** The `--dry-run` cost
estimate (NP §1.3) is extended so each shot reports its **motion tier** and an honest
cost class:

```json
{ "shot": "s01", "size": "WS", "move": "push_in",
  "motion": "kenburns", "cost_class": "tween_cheap",
  "est_seconds": 6, "needs_model": false }
```

Cost classes: `tween_cheap` (kenburns/interpolate, seconds, `needs_model:false`),
`wan_expensive` (~720 s, `needs_model:true`). `status` reports per-shot
`motion_method` and, when a shot was previewed with `kenburns` but its declared
method is `wan`, a `motion_state: "preview-only"` flag so the agent knows the hero
render is still pending.

### A7. Risks & honesty (Part A) — stated plainly

- **Ken-Burns is not real parallax.** It is a 2.5-D frame move over a flat image; it
  cannot reveal hidden geometry, cannot move the subject, and cannot do
  orbit/arc/true-crane. Those are forced to Wan.
- **`minterpolate` artifacts.** Optical-flow tweening ghosts/warps on large deltas;
  honest only for small A→B changes. RIFE/FILM is an *optional* local enhancement we
  do not assume exists.
- **Wan I2V cost stands.** ~12 min/shot, memory-heavy (NP §4.4). The tween tier exists
  precisely to defer that spend; it does not replace Wan for real motion.
- **Dutch/roll crops the frame.** Post-rotation needs over-render to avoid black
  corners; extreme `dutch_deg` loses image area.
- **Camera fields are hints, not guarantees.** `size`/`angle`/`lens` steer the t2i /
  qwen-edit prompt; the model approximates them — there is no real virtual camera.

---

## Part B — Character development & adjustment (evolvable characters)

### B1. Goal

Characters must be **refinable** (iterate a reference until it is right) and **able to
change over a story** (wardrobe, age, mood, injuries, lighting) while preserving the
continuity guarantees of NP §3.3/§4. We add **variants/states** layered on a base
character, an **iterative, stills-first, reference-image adjustment workflow** built
on `qwen-edit` (NP §4.1), and **versioned, reproducible** approval into the manifest.

### B2. Schema: `Character.variants` layered on a base

```yaml
characters:
  - id: ada
    name: "Ada"
    description: "9-year-old girl, short dark hair, freckles, red wool coat"
    refs: [refs/ada_face.png, refs/ada_full.png]   # BASE identity anchor (NP §3.2)
    ref_strength: 0.75
    variants:
      - id: winter_coat
        version: 2                 # bumped each re-approval (B5)
        kind: wardrobe             # wardrobe | age | mood | injury | lighting | other
        description_delta: "wearing a heavy snow-dusted parka and a knitted scarf"
        refs: [refs/ada__winter_coat__v2.png]   # variant's OWN anchor (saved on approval)
        ref_strength: 0.8          # optional override of base
        derived_from: base         # base | <other variant id>  (lineage)
        derived_via: qwen-edit     # qwen-edit | wan | i2i  (how it was produced)
        seed: 4242                 # seed used to GENERATE this variant (reproducible)
        instruction: "give her a red winter parka and a knitted scarf"  # the edit prompt
        approved_at: "2026-06-26T15:10:02Z"
      - id: injured
        version: 1
        kind: injury
        description_delta: "a bandage over the left eyebrow, dirt smudges on cheeks"
        refs: [refs/ada__injured__v1.png]
        derived_from: winter_coat  # variants can stack (honest drift caveat, B7)
        derived_via: qwen-edit
        seed: 4310
        instruction: "add a small bandage over her left eyebrow and dirt smudges"
        approved_at: "2026-06-26T15:22:40Z"
```

**Key points.** Each variant carries its **own** `description_delta` (overlaid on the
base description, not replacing it), its **own** reference image(s)/anchor (saved into
`refs/` on approval), an optional `ref_strength` override, `kind` (semantic category),
and full **lineage/versioning** (`version`, `derived_from`, `derived_via`, `seed`,
`instruction`, `approved_at`) so any variant is reproducible and continuity records
exactly which one a shot used.

### B3. Shots reference a character AND optionally a variant/state

Two equivalent forms in `storyboard[].characters`:

- **Shorthand:** `ada@winter_coat` (id `@` variant). Bare `ada` = base.
- **Canonical (loader expands shorthand to this):**
  `{ id: ada, variant: winter_coat }`.

`xgen project storyboard add` gains `--character ada@winter_coat` (repeatable) and an
explicit `--character-variant ada=winter_coat` form. Validation adds
`E_VARIANT_UNKNOWN` (variant id not declared on that character).

### B4. Inheritance / resolution (extends NP §3.3)

For a shot featuring `ada@winter_coat`, fields resolve **first non-null wins**:

```
shot.overrides.<field>
  → character.variant.<field>          (winter_coat)
    → character (base ada)
      → scene.<field>
        → project.defaults.<field>
          → built-in default
```

Specifics:

- **Description (prompt):** `base.description` **+** `variant.description_delta`
  (concatenated/overlaid, base first) → the `{description}` template variable
  (NP §3.4). Stacked variants overlay their deltas in lineage order.
- **Reference anchor:** `variant.refs` **override** `base.refs` (the variant has its
  own approved anchor — that is the whole point). `ref_strength`:
  variant → base → defaults.
- **Style:** `scene.style` / `project.defaults` still apply on top (unchanged).
- **Identity mechanism** is still NP §4.1 Strategy A (`qwen-edit` placement) — it
  simply conditions on the **variant's** reference instead of the base's.

### B5. Adjustment workflow (iterative, reference-image based, stills-first)

Three verbs under `xgen project character …`, all non-interactive, `--json`,
`--dry-run`, idempotent, seed-recorded:

1. **`adjust`** (a.k.a. develop) — *propose, do not commit.* Generate one or more
   **candidate** stills by editing an existing anchor (base or a named variant) via
   `qwen-edit` with an instruction prompt. Writes candidates to a **staging area**
   (`output/character/<id>/candidates/<candN>_<seed>.png` + JSON sidecar) and records
   the seed/instruction/source. **Does not mutate the manifest.** This is the
   stills-first review gate. `--count N` produces N seed-varied candidates
   (the "develop"/explore mode). Optional `--via wan` extracts a frame from a short
   Wan clip, or `--via i2i` uses a t2i+continuity pass (NP §4.1 Strategy B) instead
   of `qwen-edit` — `qwen-edit` is the default and recommended path.

2. **`variant approve`** (a.k.a. `variant add --from-candidate`) — *promote a reviewed
   candidate to a named variant.* Copies the chosen candidate into `refs/` with a
   deterministic name `refs/<char>__<variant>__v<N>.png`, appends/updates the variant
   record in the manifest with `version` (bumped if the variant already existed),
   `derived_from`, `derived_via`, `seed`, `instruction`, `approved_at`, and the
   `description_delta` (from `--description` or the instruction). Reproducible: the
   recorded `seed`+`instruction`+source anchor regenerates the same candidate.

3. **`variant list` / `variant show`** — read-only inspection (ids, versions, lineage,
   ref paths, which shots reference each).

Flow (stills-first, mirrors NP §4.4): `adjust` → review candidate still(s) via the
returned `--json` paths → `variant approve` the winner → it becomes a manifest variant
with a committed `refs/` anchor. No diffusion model is loaded for `list`/`show`/
`--dry-run`/approve-copy (approve is pure file + manifest I/O); only `adjust` loads
`qwen-edit`.

### B6. Interaction with lockfile, state & continuity

- **Candidates are transient** (live in `output/`, gitignored, regenerable from the
  recorded seed) — they are **not** in the manifest or lockfile. Only an **approved
  variant** is manifest state (the source of truth, NP §3.1).
- **Variant ref bytes + `version` feed the STILL input hash** (NP §6.2). Therefore
  approving a *new version* of a variant (re-running `adjust`+`approve`) invalidates
  exactly the shots that use that variant — Make/DVC semantics (NP §6.2), nothing else
  rebuilds.
- **Continuity record:** the lockfile records, per shot, the **variant id + version**
  used (e.g. `"character_state": {"ada": "winter_coat@v2"}`). `status` surfaces it and
  explains staleness precisely: `"variant 'ada/winter_coat' updated v1→v2"`.
- **Reproducibility:** every variant carries the `seed`/`instruction`/source anchor;
  re-running `adjust` with the recorded values regenerates the identical candidate
  (deterministic, NP §1.3).
- **New error codes:** `E_VARIANT_UNKNOWN`, `E_CANDIDATE_NOT_FOUND` (approve references
  a missing candidate), `E_VARIANT_EXISTS` (approve without `--force` over an existing
  id+version), `E_VARIANT_CYCLE` (`derived_from` lineage loops).

### B7. Risks & honesty (Part B) — stated plainly

- **Reference-only consistency limits multi-variant fidelity.** Each variant is a
  `qwen-edit` of an anchor; it will drift from the base on large changes (NP §4
  "good, not perfect"). **Stacking** variants (e.g. `injured` derived from
  `winter_coat`) **compounds drift** — each generation is one more lossy hop from the
  original identity. Recommendation: derive variants from `base` where possible, and
  treat deep lineage chains as lower-fidelity.
- **Wardrobe/prop continuity is not guaranteed** beyond what the variant ref +
  description_delta encode (same caveat as NP §4.4). A scarf may change knit pattern
  shot-to-shot.
- **Stills-first is mandatory, not optional.** Because identity can drift, the
  `adjust`→review→`approve` gate exists so a human/agent vets the anchor *before* it
  propagates to every shot using that variant.
- **Age/large-morphology changes are the weakest.** `qwen-edit` is strong at wardrobe/
  lighting/mood, weaker at convincing age changes; document as a known limit and prefer
  a fresh base character for very large changes rather than an age variant.

### B8. CLI surface & agent-driven `--json` examples (Part B)

Command list (one line each; all inherit `--json`/`--dry-run`):

| Command | Purpose |
|---|---|
| `xgen project character adjust --id ID --instruction TEXT [--from base\|VARIANT] [--count N] [--seed INT] [--via qwen-edit\|wan\|i2i]` | Generate candidate still(s); no manifest change. |
| `xgen project character variant approve --id ID --variant VID --from-candidate PATH [--description TEXT] [--ref-strength F] [--kind K] [--force]` | Promote a candidate to a versioned manifest variant; copy anchor into `refs/`. |
| `xgen project character variant list --id ID` | List a character's variants (versions, lineage, refs). |
| `xgen project character variant show --id ID --variant VID` | Show one variant + the shots that use it. |

Agent-driven session (machine-readable throughout):

```bash
# 1. Propose 3 wardrobe candidates from Ada's base anchor (no manifest mutation)
xgen project character adjust --id ada \
  --instruction "give her a red winter parka and a knitted scarf" \
  --from base --count 3 --seed 4242 --json
#   → {"ok":true,"candidates":[
#        {"id":"cand1","path":"/abs/.../candidates/cand1_4242.png","seed":4242},
#        {"id":"cand2","path":".../cand2_4243.png","seed":4243},
#        {"id":"cand3","path":".../cand3_4244.png","seed":4244}]}

# 2. (Agent/human reviews the stills) Approve the winner as a named variant
xgen project character variant approve --id ada --variant winter_coat \
  --from-candidate /abs/.../candidates/cand1_4242.png \
  --description "heavy snow-dusted parka and knitted scarf" \
  --ref-strength 0.8 --kind wardrobe --json
#   → {"ok":true,"variant":{"id":"winter_coat","version":1,
#        "ref":"refs/ada__winter_coat__v1.png","seed":4242,"derived_from":"base"}}

# 3. A shot selects the variant
xgen project storyboard add --id s01 --scene town_square \
  --character ada@winter_coat --character rustbot \
  --action "Ada walks in, snow falling" --size WS --move push_in \
  --motion kenburns --json

# 4. State shows which variant version the shot is pinned to
xgen project status --shot s01 --json
#   → {... "character_state":{"ada":"winter_coat@v1"}, "motion_method":"kenburns" ...}

# 5. Later: refine the variant → v2; only s01 (and siblings) go stale
xgen project character adjust --id ada --from winter_coat \
  --instruction "make the scarf deep green, add frost on the shoulders" --seed 4500 --json
xgen project character variant approve --id ada --variant winter_coat \
  --from-candidate /abs/.../candidates/cand1_4500.png --force --json   # version → 2
xgen project status --shot s01 --json
#   → {... "state":"stale","reason":"variant 'ada/winter_coat' updated v1→v2" ...}
```

---

## Part C — Updated phased plan (slots into NP §9)

These deliverables **extend** the existing four phases (NP §9); they do not create a
parallel track. Schema work lands with the P1 foundation; camera-composed stills in
P2; tween/camera-motion + Wan camera cues in P3; the character adjust/variant workflow
spans P2–P3.

### P1 (foundation/extension) — schema only, no MLX

- `Shot.camera` object + enums (A2), `Shot.keyframes` (A4), `Shot.motion.method`
  (A5); `Character.variants` + lineage/versioning (B2); `ada@variant` shorthand parse
  + canonical expansion (B3); inheritance resolution for variants & camera (A3/B4).
- `project/camera.py` `render_camera()` **pure function** (prompt fragment + transform
  params) — unit-tested with no MLX.
- New validation + error codes: `E_VARIANT_UNKNOWN`, `E_VARIANT_EXISTS`,
  `E_VARIANT_CYCLE`, `E_CANDIDATE_NOT_FOUND`, `E_MOVE_INVALID`,
  `E_INTERP_BACKEND_UNAVAILABLE` (declared; enforced in later phases).
- `storyboard add` / `character` flags wired (write-through to manifest only).
- **Acceptance:** an agent can declare camera/keyframes/motion and character variants,
  `validate`, and read `status --json` — zero model loads, green `make check`.

### P2 — camera-composed stills + character adjust/approve (stills tier)

- Orchestrator still path consumes `render_camera` prompt fragments so `size`/`angle`/
  `lens`/`composition` actually steer the t2i / `qwen-edit` render (A3); `dutch_deg`
  post-roll (A5.6).
- **Character `adjust` + `variant approve`** built on `qwen-edit` (B5): candidate
  staging, seed-recorded reproducibility, ref copy-on-approve, version bump, lockfile/
  continuity wiring (B6). `list`/`show` read-only.
- Hashing extended: variant ref bytes + version in the STILL hash (B6).
- **Risk gate (extends NP §9 P2 gate):** judge real variant fidelity (incl. stacked-
  variant drift, B7) before investing in motion.
- **Acceptance:** `adjust`→`approve`→shot-selects-variant→`render --stills-only`
  produces variant-correct stills; re-approving a variant rebuilds only dependent shots.

### P3 — tween/camera-motion + Wan camera cues + assembly

- Tween tier: `kenburns` (A5.1/A5.2) and `interpolate` (A5.7) CLIP builders
  (ffmpeg-only, deterministic), CLIP-hash includes the filtergraph (A5.4);
  **`xgen project tween`** step (A6); `render --motion` override.
- Wan motion-cue prompt assembly from `camera.move`/`keyframes.end`/`notes` (A5.5);
  `orbit`/`arc`/`crane-rotate` forced to Wan; `dutch` carried into the cue.
- Optional `adjust --via wan` (extract a frame) lands here (depends on the Wan path);
  the qwen-edit adjust path from P2 is unaffected.
- `plan`/`status` cost classes + `motion_state: preview-only` (A6).
- **Acceptance:** `tween --all` cheaply previews motion for every shot; `render
  --shot s01 --video` promotes a hero shot to Wan; `assemble` concats in order
  (NP §4.3); caching applies across all tiers.

### P4 — docs (extends NP §8/§9 P4)

- New `docs/cinematography.md` (camera language + tween tier + honest limits, A7) and
  `docs/character-development.md` (variants + adjust workflow + honest limits, B7);
  update `docs/manifest-reference.md` (camera/keyframes/motion/variants fields),
  `docs/agentic-usage.md` (the two `--json` sessions above), and `docs/pipeline.md`
  (motion-preview-first guidance). `--help` coverage tests for every new command/flag.

### C1. Risk register additions (extends NP §9.1)

| Risk | Severity | Mitigation |
|---|---|---|
| Ken-Burns mistaken for real parallax/motion | Medium | Doc it as 2.5-D; `cost_class`/`motion_state` flags; orbit/crane forced to Wan. |
| `minterpolate` artifacts on large deltas | Medium | Restrict to small A→B; recommend Wan for large change; optional RIFE/FILM if locally present. |
| Multi-variant / stacked-variant identity drift | High | Stills-first `adjust`→`approve` gate; prefer `derived_from: base`; doc deep-lineage fidelity loss. |
| Variant ref sprawl in `refs/` | Low | Deterministic `<char>__<variant>__v<N>.png` naming; `variant list` inventory; `output/` candidates gitignored. |
| Camera fields over-promise a real virtual camera | Medium | Doc them as prompt hints; no guarantee; agent budgets via `plan`. |

---

## Part D — Open decisions to confirm before build (extends NP §10)

1. **`camera` object vs keeping free-text `camera:`** — adopt the structured object
   (A2) with back-compat string→`notes`? (Recommended.)
2. **`motion.method` default** — when unset and the still has refs, default to `wan`
   (current NP behavior) or to `kenburns` (cheaper, motion-preview-first)?
   Recommendation: keep `wan` as the *render* default but make `tween`/`kenburns` the
   *first* step an agent runs.
3. **Variant selection syntax** — `ada@winter_coat` shorthand (recommended) vs
   structured-only `{id, variant}`? (Loader supports both; confirm shorthand is the
   documented primary.)
4. **Stacked variants** — allow `derived_from: <variant>` chains (with the drift
   caveat, B7) or restrict approval to `derived_from: base` only? Recommendation:
   allow but warn.
5. **RIFE/FILM** — ship `interpolate` as `minterpolate`-only (recommended), treating
   any local RIFE/FILM as an optional detected backend, not a dependency?
6. **`adjust --via wan`/`i2i`** — include the non-`qwen-edit` candidate sources in
   scope, or P3-only / future work? Recommendation: `qwen-edit` in P2; `wan`/`i2i` P3+.
7. **Dutch/roll** — apply as a real post-render rotation+crop (recommended,
   deterministic) vs prompt-only "canted angle" hint?
```
