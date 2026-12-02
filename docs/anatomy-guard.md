# Anatomy Guard

## Overview

The anatomy guard is a two-layer defence against anatomical defects in generated
images — extra fingers, malformed hands, distorted limbs, duplicated features, and
similar artifacts that diffusion models commonly produce. It runs automatically on
image generation and requires no changes to your prompt.

The guard exists because anatomical errors are one of the most frequent and most
noticeable failure modes in text-to-image output. Rather than forcing you to
hand-tune negative prompts or manually re-roll bad images, the guard steers models
away from these defects up front and, when a defect still slips through, detects it
and re-renders automatically.

The guard is enabled by default (`XGEN_ANATOMY_GUARD=true`).

---

## Two-layer architecture

The guard applies two independent layers. Each addresses the problem at a different
stage of generation.

### Layer 1 — anatomy negative prompts

Layer 1 injects a set of built-in `ANATOMY_NEGATIVE_PROMPTS` into the request's
negative prompt. These terms steer the sampler away from common anatomical defects
during generation itself.

Layer 1 only applies to **guidance models** — models that use classifier-free
guidance with `guidance > 1.0`. Negative prompts have no effect on guidance-free
models (models with `guidance = None`, such as the guidance-free distilled models),
so Layer 1 is skipped for them. You can extend the built-in list with your own terms
via `XGEN_ANATOMY_NEGATIVES_EXTRA`.

### Layer 2 — VLM detector + auto-retry

Layer 2 runs a vision-language model (VLM) over the finished image to detect
anatomical defects. By default it uses [Ollama](https://ollama.com) with the
`moondream` model (~829 MB). If the detector flags a defect, the guard re-renders
the image up to `anatomy_retries` additional times, keeping the first clean result.

Layer 2 is active for **all models**, including guidance-free ones — those models
skip Layer 1 (no guidance to steer) but still benefit from Layer 2 detection and
retry.

Layer 2 is skipped entirely if `anatomy_detector` is set to anything other than
`ollama`. This lets you keep Layer 1 while turning off the VLM pass.

---

## Prerequisites

Layer 1 has no prerequisites — it is pure prompt manipulation.

Layer 2 requires a running Ollama server with the `moondream` model pulled:

```bash
# Install Ollama (see https://ollama.com for platform instructions), then:
ollama serve                 # start the Ollama server
ollama pull moondream        # download the detector model (~829 MB)
```

If Ollama is not running or the model is not available, Layer 2 cannot perform
detection. Layer 1 continues to function regardless.

---

## Configuration

All knobs are exposed as `AppConfig` fields with `XGEN_ANATOMY_*` environment
variable overrides.

| Env var | Field | Type | Default | Purpose |
|---|---|---|---|---|
| `XGEN_ANATOMY_GUARD` | `anatomy_guard` | bool | `true` | Master switch for the whole guard |
| `XGEN_ANATOMY_RETRIES` | `anatomy_retries` | int | `3` | Max additional re-renders when a defect is detected |
| `XGEN_ANATOMY_DETECTOR` | `anatomy_detector` | str | `ollama` | Detector backend; anything other than `ollama` skips Layer 2 |
| `XGEN_ANATOMY_DETECTOR_MODEL` | `anatomy_detector_model` | str | `moondream` | VLM model name for the detector |
| `XGEN_ANATOMY_NEGATIVES_EXTRA` | `anatomy_negatives_extra` | list[str] | `[]` | Extra negative-prompt terms appended to the built-in list (Layer 1) |

Example — raise the retry budget and add a custom negative term:

```bash
XGEN_ANATOMY_RETRIES=5 \
XGEN_ANATOMY_NEGATIVES_EXTRA='["six fingers","fused limbs"]' \
xflux image "a portrait of a violinist mid-performance" --model dev
```

---

## CLI flags

Two flags on `xflux image` control the guard directly:

| Flag | Effect |
|---|---|
| `--anatomy-guard` / `--no-anatomy-guard` | Enable or disable the guard (overrides `XGEN_ANATOMY_GUARD`) |
| `--anatomy-retries INT` | Max additional attempts when a defect is detected (default `3`) |

Examples:

```bash
# Default behaviour — guard on
xflux image "a knight raising both hands" --model dev

# Disable the guard for this run
xflux image "abstract geometric pattern" --model dev --no-anatomy-guard

# Allow up to 5 extra re-renders
xflux image "a crowd of dancers" --model dev --anatomy-retries 5
```

---

## Python API usage

The guard is controlled through `AppConfig`. Construct a config with the desired
settings and pass it to the generator as usual.

```python
from xgen.config import AppConfig
from xgen.generators.image import MFluxImageGenerator
from xgen.models import GenerationRequest

config = AppConfig(
    anatomy_guard=True,
    anatomy_retries=5,
    anatomy_detector="ollama",
    anatomy_detector_model="moondream",
    anatomy_negatives_extra=["six fingers", "fused limbs"],
)

generator = MFluxImageGenerator(config)
req = GenerationRequest(prompt="a portrait of a violinist", model="dev")
result = generator.generate(req)

print(result.anatomy_guard)  # detector result string, or None
```

To turn off just Layer 2 while keeping Layer 1, set a non-`ollama` detector:

```python
config = AppConfig(anatomy_detector="none")  # Layer 1 only
```

---

## Disabling the guard

Disable the guard when it is not helping — for example on non-figurative subjects
(abstract art, landscapes, product shots, diagrams) where anatomical defects are not
a concern, or when you want the fastest possible generation with no VLM pass.

You can disable at three levels:

```bash
# Per-run, via CLI flag
xflux image "a mountain landscape" --model dev --no-anatomy-guard

# Per-shell / per-session, via env var
export XGEN_ANATOMY_GUARD=false

# In Python
config = AppConfig(anatomy_guard=False)
```

To keep the up-front steering (Layer 1) but skip the VLM detection/retry loop
(Layer 2), leave the guard enabled and set the detector to something other than
`ollama`:

```bash
XGEN_ANATOMY_DETECTOR=none xflux image "a portrait" --model dev
```

---

## Performance notes

- **Layer 1 (negative prompts): zero cost.** It only adds tokens to the negative
  prompt and does not change generation time.
- **Layer 2 (VLM detector): one VLM inference per attempt (~1–5 s via Ollama).** The
  detector runs after each render. A retry only fires when a defect is detected, so
  clean generations pay just the single detection pass; images with defects pay one
  detection plus one full re-render per retry, up to `anatomy_retries`.
- Ollama must be running (`ollama serve`) with `moondream` pulled (~829 MB) for Layer
  2 to operate. When Ollama is unavailable, Layer 1 still applies.

---

## Output: the `anatomy_guard` field

Every image result carries an `anatomy_guard` field, surfaced both on the
`ImageResult` object and in the JSON sidecar written alongside the image.

- Type: string or `null`
- Holds the detector result string, or `null` when Layer 2 did not run (guard
  disabled, non-`ollama` detector, or detector unavailable).

Example JSON sidecar excerpt:

```json
{
  "prompt": "a portrait of a violinist mid-performance",
  "model": "dev",
  "seed": 42,
  "anatomy_guard": "clean"
}
```

Inspect this field to confirm whether the detector ran and what it reported for a
given generation.
