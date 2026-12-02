# Model Registry Reference

xgen supports sixteen model variants, all dispatched through a central registry
(`src/xgen/model_registry.py`). Add a model there — nowhere else needs to change.

All performance figures are **measured on Apple M4 Max, 512x512 resolution**
(approximate; your hardware will differ).

---

## Model Table

| CLI name | mflux class | Kind | Default steps | Prompt style | Quantize | Cached? |
|---|---|---|---|---|---|---|
| `zimage-turbo` | `ZImage` | t2i | 4 | passthrough | 8-bit | yes |
| `dev` | `Flux1` | t2i | 20 | passthrough | 8-bit | yes |
| `schnell` | `Flux1` | t2i | 4 | passthrough | 8-bit | not in local cache |
| `qwen` | `QwenImage` | t2i | 4 | passthrough | 8-bit | yes |
| `ideogram` | `Ideogram4` | t2i | 28 | ideogram JSON | 8-bit | yes |
| `qwen-edit` | `QwenImageEdit` | edit | 4 | passthrough | 8-bit | yes |
| `qwen-2512` | `QwenImage` | t2i | 4 | passthrough | 8-bit | download on first use |
| `flux2-klein-4b` | `Flux2Klein` | t2i | 20 | passthrough | 8-bit | download on first use |
| `flux2-klein-9b` | `Flux2Klein` | t2i | 20 | passthrough | 8-bit | download on first use |
| `ernie-image` | `ErnieImage` | t2i | 20 | passthrough | 8-bit | download on first use |
| `ernie-image-turbo` | `ErnieImage` | t2i | 8 | passthrough | 8-bit | download on first use |
| `dev-controlnet-canny` | `Flux1Controlnet` | t2i | 20 | passthrough | 8-bit | download on first use (~3.6 GB adapter) |
| `schnell-controlnet-canny` | `Flux1Controlnet` | t2i | 4 | passthrough | 8-bit | download on first use (~3.6 GB adapter) |
| `dev-controlnet-upscaler` | `Flux1Controlnet` | t2i | 20 | passthrough | 8-bit | download on first use (~3.6 GB adapter) |
| `dev-fill` | `Flux1Fill` | edit | 50 | passthrough | 8-bit | download on first use (~34 GB) |
| `dev-kontext` | `Flux1Kontext` | edit | 28 | passthrough | 8-bit | download on first use (~34 GB) |

**Kind legend:**
- `t2i` — text-to-image (no input image required; `--image` flag rejected)
- `edit` — image editing (`--image` required; raises error without it)

**Cached?** — whether the model weights are present in the local HuggingFace cache at
`~/.cache/huggingface`. `schnell` would download on first use.

---

## Per-Model Details

### zimage-turbo

```
CLI name:    zimage-turbo
mflux class: ZImage (mflux.models.z_image.variants.z_image)
Kind:        t2i (text-to-image)
Steps:       4 (default; guidance-free, steps value is a soft cap)
Guidance:    None (guidance-free — model ignores guidance scale)
Quantize:    8-bit
Weights:     ~local cache
```

**Best for:** Fast prototyping, keyframe video generation, any task where speed
matters more than maximum quality.

**Notes:** `ZImage` returns a PIL image directly (not a `GeneratedImage` wrapper).
The generator handles this transparently.

**Measured performance (M4 Max, 512x512):**
- Image: ~43 s/image, ~10.5 GB peak memory
- Video (4 frames @ 8 fps): ~49 s, ~10.5 GB peak

---

### dev

```
CLI name:    dev
mflux class: Flux1 (mflux.models.flux.variants.txt2img.flux)
Kind:        t2i
Steps:       20 (default; 4-10 also produces good results quickly)
Guidance:    3.5 (default)
Quantize:    8-bit
Weights:     ~24 GB download on first use if not cached
```

**Best for:** High-quality images where you want guidance control. The workhorse
Flux.1-dev model.

**Measured performance (M4 Max, 512x512, 4 steps):**
- Image: ~73 s, ~20 GB peak memory

---

### schnell

```
CLI name:    schnell
mflux class: Flux1
Kind:        t2i
Steps:       4 (default; distilled — few steps sufficient)
Guidance:    None (guidance-free distilled model)
Quantize:    8-bit
Weights:     NOT in local cache — would download on first use
```

**Best for:** Fast generation similar to `zimage-turbo`. Would download on
first use (~12 GB).

**Note:** Not available offline if not pre-downloaded.

---

### qwen

```
CLI name:    qwen
mflux class: QwenImage (mflux.models.qwen.variants.txt2img.qwen_image)
Kind:        t2i
Steps:       4 (default)
Guidance:    4.0 (default)
Quantize:    8-bit
Weights:     ~101 GB — very large; requires ample storage
```

**Best for:** Long, detailed text prompts (Qwen2.5 VL language backbone handles
them well). Slower due to model size.

**Measured performance (M4 Max, 512x512):**
- Image: ~2m 35s (including ~143s first load), ~38 GB peak memory

---

### ideogram

```
CLI name:    ideogram
mflux class: Ideogram4 (mflux.models.ideogram4)
Kind:        t2i
Steps:       28 (default)
Guidance:    None (Ideogram4 manages guidance internally)
Quantize:    8-bit
Weights:     in local cache
Prompt style: ideogram (structured JSON caption)
```

**Best for:** Images where text legibility, layout, and design matter. Ideogram 4
produces high-quality text rendering and structured compositions.

**Important:** Ideogram was trained on structured JSON captions. Plain prompts
work but may reduce quality. xgen wraps prompts automatically — use `--raw-prompt`
to send verbatim. See [prompt-formatting.md](prompt-formatting.md).

**Measured performance (M4 Max, 512x512, 28 steps):**
- Image: ~3m 37s, ~29 GB peak memory

---

### qwen-edit

```
CLI name:    qwen-edit
mflux class: QwenImageEdit (mflux.models.qwen.variants.edit.qwen_image_edit)
Kind:        edit (requires --image)
Steps:       4 (default)
Guidance:    4.0 (default)
Quantize:    8-bit
Weights:     ~101 GB (shared with qwen — one download covers both)
```

**Best for:** Image editing — change style, add/remove elements, modify scene.
Requires an existing image as input via `--image`.

**Measured performance (M4 Max, 512x512):**
- Image edit: ~2m 22s, ~39 GB peak memory

---

### qwen-2512

```
CLI name:    qwen-2512
mflux class: QwenImage (mflux.models.qwen.variants.txt2img.qwen_image)
Kind:        t2i
Steps:       4 (default; same architecture as qwen)
Guidance:    4.0 (default)
Quantize:    8-bit
Weights:     mlx-community/Qwen-Image-2512-8bit (community 8-bit build, ~39 GB)
```

**Best for:** Long, detailed prompts — same architecture as `qwen` but with updated
2512-series weights. Uses `model_path_override` to download from the mlx-community
8-bit quantised repo.

**Note:** The community repo id `mlx-community/Qwen-Image-2512-8bit` should be
verified on Hugging Face before first use. Fallback to `Qwen/Qwen-Image-2512`
(official repo) if the community build is unavailable.

**⚠️ Disabled by default (opt-in required).** `qwen-2512` has been observed to
trigger a **native MLX crash** (SIGSEGV inside `libmlx` during eval) that aborts
the whole process. In the desktop app — where the API server, the generation
worker, and the GUI all run in a *single* process — that native abort takes the
entire app down (a native crash cannot be caught and turned into a failed job the
way an ordinary Python error can). To protect the app, requesting `qwen-2512`
fails fast with a clear error (a **FAILED job**, app stays alive) *before* any
native weight load. To attempt it anyway (e.g. on a machine where it is known to
work), set:

```bash
XGEN_ENABLE_UNVERIFIED_MODELS=1 xflux image "your prompt" --model qwen-2512
```

or set `enable_unverified_models: true` in your config. Even opted in, a native
MLX crash is uncatchable in-process — the robust long-term fix is running MLX
generation in a separate subprocess (tracked as follow-up).

---

### flux2-klein-4b

```
CLI name:    flux2-klein-4b
mflux class: Flux2Klein (mflux.models.flux2.variants.txt2img.flux2_klein)
Kind:        t2i
Steps:       20 (default)
Guidance:    3.5 (default; enables CFG — guidance > 1.0 activates it)
Quantize:    8-bit
Weights:     black-forest-labs/FLUX.2-klein-4B (~16 GB peak)
License:     Apache-2.0
```

**Best for:** High-quality generation at ~16 GB peak memory. FLUX.2 Klein 4B is
a newer BFL architecture with a different transformer size and Qwen3 text encoder.

**Note:** `generate_image` has no `negative_prompt` parameter; CFG uses a hardcoded
empty-string negative internally. xgen skips the negative prompt kwarg automatically.

---

### flux2-klein-9b

```
CLI name:    flux2-klein-9b
mflux class: Flux2Klein (mflux.models.flux2.variants.txt2img.flux2_klein)
Kind:        t2i
Steps:       20 (default)
Guidance:    3.5 (default)
Quantize:    8-bit
Weights:     black-forest-labs/FLUX.2-klein-9B (~32 GB peak)
License:     Apache-2.0
```

**Best for:** Maximum quality in the Klein family. The 9B variant has a larger
transformer (8 layers, 24 single layers) vs 4B (5 layers, 20 single layers).
mflux 0.18.0 also supports a KV-cache variant (`flux2-klein-9b-kv`) — that is a
separate model not yet registered in xgen.

---

### ernie-image

```
CLI name:    ernie-image
mflux class: ErnieImage (mflux.models.ernie_image.variants.txt2img.ernie_image)
Kind:        t2i
Steps:       20 (default)
Guidance:    4.0 (default; enables CFG — guidance <= 1.0 uses single-pass mode)
Quantize:    8-bit
Weights:     baidu/ERNIE-Image (~32 GB peak)
License:     Apache-2.0
```

**Best for:** High-quality generation with the ERNIE architecture. Supports
negative prompts. The full model benefits from CFG at guidance=4.0.

**Note:** `generate_image` returns `PIL.Image` directly (not a `GeneratedImage`
wrapper). xgen handles this transparently via `returns_pil_directly=True`.

---

### ernie-image-turbo

```
CLI name:    ernie-image-turbo
mflux class: ErnieImage (mflux.models.ernie_image.variants.txt2img.ernie_image)
Kind:        t2i
Steps:       8 (default; distilled fast model)
Guidance:    1.0 (default; single-pass mode — no CFG)
Quantize:    8-bit
Weights:     baidu/ERNIE-Image-Turbo (~32 GB peak)
License:     Apache-2.0
```

**Best for:** Fast generation at ~8 inference steps. Trained at guidance=1.0
(no CFG); increasing `--guidance` above 1.0 will enable CFG but may reduce
quality on a model not trained for it. Supports negative prompts (used when
guidance > 1.0).

---

### dev-controlnet-canny

```
CLI name:    dev-controlnet-canny
mflux class: Flux1Controlnet (mflux.models.flux.variants.controlnet.flux_controlnet)
Kind:        t2i (requires --control-image)
Steps:       20 (default)
Guidance:    4.0 (default; CFG enabled)
Quantize:    8-bit
Weights:     ~20 GB Flux dev base + ~3.6 GB Canny ControlNet adapter (download on first use)
```

**Best for:** Edge-structure guided generation — the output follows the Canny edge
map extracted from the control image. Good for architectural, line-art, and structural
composition control.

**Notes:**
- Canny preprocessing (cv2.Canny 100/200 thresholds) is internal to mflux.
- Does **not** accept `--negative-prompt` (not in the mflux 0.18.0 API).
- Use `--controlnet-strength` (0.0–1.0) to tune adherence; default 1.0.

---

### schnell-controlnet-canny

```
CLI name:    schnell-controlnet-canny
mflux class: Flux1Controlnet (mflux.models.flux.variants.controlnet.flux_controlnet)
Kind:        t2i (requires --control-image)
Steps:       4 (default; distilled, guidance-free)
Guidance:    None (guidance-free — ignored even if --guidance is passed)
Quantize:    8-bit
Weights:     ~10 GB Flux schnell base + ~3.6 GB Canny ControlNet adapter (download on first use)
```

**Best for:** Fast ControlNet Canny conditioning when generation speed matters more
than maximum quality (4-step distilled model).

**Notes:**
- Guidance-free: the `--guidance` flag has no effect on this model.
- Same Canny edge preprocessing as `dev-controlnet-canny`.

---

### dev-controlnet-upscaler

```
CLI name:    dev-controlnet-upscaler
mflux class: Flux1Controlnet (mflux.models.flux.variants.controlnet.flux_controlnet)
Kind:        t2i (requires --control-image)
Steps:       20 (default)
Guidance:    4.0 (default)
Quantize:    8-bit
Weights:     ~20 GB Flux dev base + ~3.6 GB upscaler ControlNet adapter (download on first use)
```

**Best for:** Adding fine detail and upscaling texture, guided by a low-resolution or
rough source image. The upscaler adapter conditions on the full control image (not just
edges) and hallucinates high-frequency detail consistent with the prompt.

**Notes:**
- Does **not** accept `--negative-prompt`.
- The adapter download (~3.6 GB) is shared with the Canny variants if you have already
  downloaded one of them (same adapter repository on HuggingFace).

---

### dev-fill

```
CLI name:    dev-fill
mflux class: Flux1Fill (mflux.models.flux.variants.fill.flux_fill)
Kind:        edit (requires --image AND --mask)
Steps:       50 (default; more steps improve boundary blending)
Guidance:    30.0 (default; high CFG keeps fill coherent at mask edges)
Quantize:    8-bit
Weights:     black-forest-labs/FLUX.1-Fill-dev (~34 GB download on first use)
```

**Best for:** Inpainting — regenerating masked regions of an image while preserving
unmasked areas.  Provide a source image (`--image`) and a mask (`--mask`); white
pixels (1.0) are regenerated by the model, black pixels (0.0) are preserved.

**Required flags:** `--image <source.png>` and `--mask <mask.png>`.
Both flags are required; omitting either is a CLI error.

**Notes:**
- Does **not** accept `--negative-prompt` (not in the mflux 0.18.0 Flux1Fill API).
- `--strength` (`image_strength`) affects how strongly the unmasked regions are
  preserved — lower values allow the model more freedom outside the mask.
- Mutually exclusive with `--style-ref` (Redux) and `--control-image` (ControlNet).

**Example:**
```bash
xflux image "replace the worn carpet with polished hardwood floor" \
  --model dev-fill --image room.png --mask carpet_mask.png
```

---

### dev-kontext

```
CLI name:    dev-kontext
mflux class: Flux1Kontext (mflux.models.flux.variants.kontext.flux_kontext)
Kind:        edit (requires --image; no mask needed)
Steps:       28 (default)
Guidance:    2.5 (default; lower guidance preserves source fidelity)
Quantize:    8-bit
Weights:     black-forest-labs/FLUX.1-Kontext-dev (~34 GB download on first use)
```

**Best for:** Instruction-based image editing — describe what to change and the
model edits the source image accordingly.  Unlike `qwen-edit` (which is a full
image editing model), Kontext is trained specifically on instruction-following
edits and preserves non-edited regions better at lower guidance.

**Required flags:** `--image <source.png>`.  No mask required — the model uses
the instruction prompt to determine what to edit.

**Notes:**
- Does **not** accept `--negative-prompt` (not in the mflux 0.18.0 Flux1Kontext API).
- `--strength` (`image_strength`) controls how much the source influences the output.
- Guidance 2.5 is lower than most models; increase with `--guidance` for stronger
  prompt adherence at the cost of more deviation from the source image.
- Contrast with `qwen-edit`: Kontext has no mask, lower guidance, and is optimised
  for localised instruction-following edits.
- Mutually exclusive with `--style-ref`, `--control-image`, and `--mask`.

**Example:**
```bash
xflux image "make the sky purple and stormy" \
  --model dev-kontext --image landscape.png
```

---

## Prompt Length Limits

Every model truncates a prompt that does not fit its text encoder. This is a
property of how the model was trained, not a tunable — there is no flag to raise
it. What xflux guarantees is that the cut is never silent.

| Model family | Primary encoder | Limit | Second encoder |
|---|---|---|---|
| `dev`, `dev-fill`, `dev-kontext`, `dev-controlnet-*` | T5 | 512 tokens | CLIP, 77 tokens |
| `schnell`, `schnell-controlnet-canny` | T5 | 256 tokens | CLIP, 77 tokens |
| `flux2-klein-4b`, `flux2-klein-9b` | Qwen2 | 512 tokens | — |
| `ernie-image`, `ernie-image-turbo` | Mistral | 2048 tokens | — |
| `qwen`, `qwen-2512`, `qwen-edit` | Qwen2.5-VL | long-prompt capable | — |

A token is roughly ¾ of a word for ordinary English, so 512 T5 tokens is around
330–400 words — but the ratio varies enough that xflux never estimates it. The
count comes from the model's own tokenizer, read off the loaded model, so it is
exact for the prompt you actually sent.

**The tail is what gets dropped.** If you build a prompt from blocks, anything
placed at the end — style instructions, colour direction, "no text in the image"
— is the first thing to go. Put what matters most first.

When a prompt is over the limit, xflux prints a warning to stderr before
generation starts:

```
xflux: warning: prompt is 1578 t5 tokens; model 'dev' encodes at most 512.
  1066 tokens (68%) were discarded — text at the END of the prompt had no effect on the image.
  The prompt was cut just after: "…flat solid colour fills, hard black outlines"
  Also: clip encodes only the first 77 tokens (1243 discarded).
```

and the JSON sidecar records both prompts:

```json
{
  "prompt": "the full prompt you submitted",
  "prompt_truncated": true,
  "prompt_tokens": {
    "t5":   {"tokens": 1578, "limit": 512, "truncated": true, "discarded": 1066},
    "clip": {"tokens": 1320, "limit": 77,  "truncated": true, "discarded": 1243}
  },
  "prompt_encoded": "the text the encoder actually saw"
}
```

`prompt` is always the prompt you asked for. `prompt_encoded` is set only when
something was cut. `prompt_truncated` is `null` — not `false` — when the model
exposes no inspectable tokenizer, because "we could not measure" and "it fitted"
are different facts.

Note that FLUX's CLIP branch contributes a single pooled vector rather than a
token sequence, so its 77-token limit is coarse global conditioning only; T5
carries the compositional detail. A CLIP-only cut matters much less than a T5 cut.

---

## Model Caching Behaviour

All models **load once per process** and are cached in-process:

- First `generate()` call: loads weights (~seconds to minutes depending on size)
- Subsequent `generate()` calls: reuses loaded weights (fast, sub-second overhead)
- Cache key: `(model_name, quantize_bits, frozenset(lora_paths))`
- `--low-ram` flag evicts the cache after each generation (trades speed for memory)

---

## Changing the Default Model

```bash
# Per-run
uv run xgen image "..." --model zimage-turbo

# Per-session (env var)
XGEN_DEFAULT_MODEL=zimage-turbo uv run xgen image "..."

# Persistent (in .env file)
echo "XGEN_DEFAULT_MODEL=zimage-turbo" >> .env
```
