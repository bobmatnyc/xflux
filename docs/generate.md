# Generate page & image providers

The **Generate** page (`/generate` in the Lightbox UI) is a no-build client for
`POST /v1/generate`. It writes a prompt, picks a **provider** and model, tunes
the controls, optionally supplies an img2img source (local only), and shows the
result — which is saved into the normal gallery output folder.

## Providers (adapter pattern)

Image generation is dispatched through a small adapter layer
(`src/xgen/providers/`). Each backend is one `ImageProvider` subclass plus one
entry in the registry:

| Provider | Key | Backend | img2img | Notes |
|---|---|---|---|---|
| Local MLX | `local` | on-device MFLUX/MLX (the existing dispatch chain) | ✅ | The default, fully local, verified-working path. |
| Together | `together` | Together.ai cloud REST (synchronous `/v1/images/generations`) | ❌ (v1) | Cloud text-to-image only. 14 live-verified models across FLUX.1/FLUX.2/Imagen/Gemini/GPT-Image/Ideogram/Seedream/Wan/Qwen/Juggernaut/SDXL. **See retention note below.** |
| AtlasCloud | `atlascloud` | AtlasCloud cloud REST (synchronous `generateImage`) | ❌ (v1) | Cloud text-to-image only. Verified-working (FLUX.1). **See retention note below.** |
| Fireworks | `fireworks` | Fireworks.ai cloud REST (synchronous FLUX workflows) | ❌ (v1) | Cloud text-to-image only. **See the status warning below.** |

Adding a provider is deliberately cheap:

1. Write a class in `src/xgen/providers/<name>.py` subclassing `ImageProvider`
   (set `name`, `supports_img2img`, implement `generate`).
2. Add one entry to `PROVIDERS` in `src/xgen/providers/registry.py`.

Nothing else changes — the job queue, the `/v1/generate` route, `/v1/jobs/{id}`,
and the result download are all provider-agnostic. The provider is resolved at
the generate seam (`xgen.api.jobs._generate_image_seam`) from the request's
`provider` field, before any local dispatch.

`GET /v1/models` returns a unified list; every entry carries a `provider` field
(`"local"` for the MLX registry, `"fireworks"`/`"together"`/`"atlascloud"` for the
cloud FLUX models), a `supports_img2img` flag, and a `moderated` flag (see
"Provider-moderated badge" below), so the Generate page can filter models by
the selected provider.

## img2img via the local provider

img2img is delivered by the **local** provider (MLX already supports
`image_path`/`image_strength`). The Generate page uploads a source image; the
`POST /v1/generate` route accepts an optional multipart `file` alongside the
JSON `spec` (mirroring `POST /v1/develop`), streams it to the scratch dir, and
sets it as the img2img source. The **Open in Generate** button in the gallery
detail view deep-links a gallery image as that source (`/generate?image=...`).

The cloud providers (Fireworks, Together, AtlasCloud) are text-to-image only in
v1 — combining any of them with a source image is rejected with a clear error.

## Together setup

The Together API key is loaded exactly like the OpenRouter key — from the
`TOGETHER_API_KEY` (or `XGEN_TOGETHER_API_KEY`) environment variable and from a
**git-ignored** project-root `.env.local`:

```
# .env.local  (NEVER commit this file)
TOGETHER_API_KEY=your_together_key_here
```

The key is never logged and never written to any tracked file. When it is unset,
selecting the Together provider fails with an actionable "set TOGETHER_API_KEY in
.env.local" message. Configuration:

| Env var | Config field | Default | Meaning |
|---|---|---|---|
| `TOGETHER_API_KEY` / `XGEN_TOGETHER_API_KEY` | `together_api_key` | `None` | Cloud API key (unconfigured = feature off). |
| `XGEN_TOGETHER_MODEL` | `together_model` | `black-forest-labs/FLUX.1-schnell` | Default cloud model surfaced to the UI. |
| `XGEN_DISABLE_MODERATION` | `disable_moderation` | `True` | Provider-side safety filter toggle (see below). |

Together takes `width`/`height` (not an aspect enum), `steps`, `seed`, and
requests base64 output synchronously — one call, no polling. Moderation maps to
Together's `disable_safety_checker` (moderation off → `disable_safety_checker:
true`). **Data/retention:** this project's Together account has **Zero Data
Retention (ZDR) enabled** (verified 2026-07-12) — Together does not retain your
prompts or generated images, and your data is not used to train Together's
models. If you use a different Together account, enable ZDR in the account
settings (Privacy & Security) to get the same guarantee.

### Together models (live-verified 2026-07-14)

One flagship text-to-image model was picked per Together family from the
authenticated `GET /v1/models` catalogue (filtered to `type == "image"`), and
each was smoke-tested end-to-end through the real provider path (HTTP 200 + a
decodable image). Editing/img2img-only families (FLUX.1 Kontext) are excluded
until image hosting exists. The exact model ids:

| Family | Model id | Notes |
|---|---|---|
| FLUX.1 | `black-forest-labs/FLUX.1-schnell` | 4-step distilled (default). 1024². |
| FLUX.1 | `black-forest-labs/FLUX.1-dev` | Full dev. 1024². |
| FLUX.1 | `black-forest-labs/FLUX.1.1-pro` | FLUX1.1 [pro] flagship. 1024². |
| FLUX.2 | `black-forest-labs/FLUX.2-max` | FLUX.2 [max] flagship. 1024². |
| Juggernaut | `RunDiffusion/Juggernaut-pro-flux` | RunDiffusion Juggernaut Pro. 1024². |
| Stable Diffusion | `stabilityai/stable-diffusion-xl-base-1.0` | SDXL base. 1024². |
| Qwen | `Qwen/Qwen-Image-2.0-Pro` | Rejects `steps` (omitted). 1024². |
| Imagen | `google/imagen-4.0-ultra` | Rejects `steps` (omitted). 1024². |
| Gemini Flash (Nano Banana 2) | `google/flash-image-3.1` | Rejects `steps`. 1024². |
| Gemini Pro (Nano Banana Pro) | `google/gemini-3-pro-image` | Rejects `steps` + `n`. 1024². |
| OpenAI GPT-Image | `openai/gpt-image-2` | Rejects `steps` + `seed`. 1024². |
| Wan | `Wan-AI/Wan2.6-image` | Rejects `steps`; needs a fixed larger area → forced 1280². |
| Seedream | `ByteDance/Seedream-5.0-lite` | Rejects `steps`; forced 2048². |
| Ideogram | `ideogram/ideogram-4.0` | Rejects `width`/`height` — uses an `image_size` aspect enum; also rejects `steps`. Returns 2048². |

Together's models do not all accept the same optional fields. A small
declarative per-model quirks table (`_MODEL_QUIRKS` in
`src/xgen/providers/together.py`) omits or forces exactly the fields each model
needs — several reject `steps`, GPT-Image also rejects `seed`, Gemini Pro also
rejects `n`, Wan/Seedream require a larger fixed square, and Ideogram takes a
named `image_size` aspect enum instead of `width`/`height`. All return
`data[0].b64_json`, so response decoding is uniform.

## AtlasCloud setup

The AtlasCloud API key is loaded exactly like the OpenRouter/Together keys — from
the `ATLASCLOUD_API_KEY` (or `XGEN_ATLASCLOUD_API_KEY`) environment variable and
from a **git-ignored** project-root `.env.local`:

```
# .env.local  (NEVER commit this file)
ATLASCLOUD_API_KEY=your_atlascloud_key_here
```

The key (an `apikey-…` token used as a raw Bearer credential) is never logged and
never written to any tracked file. When it is unset, selecting the AtlasCloud
provider fails with an actionable "set ATLASCLOUD_API_KEY in .env.local" message.
Configuration:

| Env var | Config field | Default | Meaning |
|---|---|---|---|
| `ATLASCLOUD_API_KEY` / `XGEN_ATLASCLOUD_API_KEY` | `atlascloud_api_key` | `None` | Cloud API key (unconfigured = feature off). |
| `XGEN_ATLASCLOUD_MODEL` | `atlascloud_model` | `black-forest-labs/flux-schnell` | Default cloud model surfaced to the UI. |
| `XGEN_DISABLE_MODERATION` | `disable_moderation` | `True` | Provider-side safety filter toggle (see below). |

AtlasCloud's `generateImage` endpoint returns the image bytes **synchronously**
as a base64 data-URI when called with `enable_sync_mode: true` +
`enable_base64_output: true` — one call, no submit→poll loop. Moderation maps to
AtlasCloud's `enable_safety_checker` (moderation off → `enable_safety_checker:
false`). The saved file and sidecar always record the **actual** decoded
dimensions, never the requested ones — most of these cloud models ignore a
requested `width`/`height` and return their own default size.

Verified-working model ids (one flagship per AtlasCloud family, live-tested
2026-07-14 against a real key — see the `atlascloud.py` module docstring for
full notes):

| Model id | Family | Default steps | Honors width/height? |
|---|---|---|---|
| `black-forest-labs/flux-schnell` | FLUX.1 | 4 | No (always 1024×1024) |
| `black-forest-labs/flux-dev` | FLUX.1 | 28 | No (always 1024×1024) |
| `black-forest-labs/flux-2-pro/text-to-image` | FLUX.2 | 20 | No (always 1024×1024) |
| `bytedance/seedream-v5.0-lite` | Seedream | 20 | No (always 2048×2048) |
| `google/imagen4-ultra` | Imagen | 20 | No (always 1024×1024) |
| `google/nano-banana-2/text-to-image` | Nano Banana | 4 | Strict — rejects unsupported sizes with HTTP 400 rather than coercing; the default 1024×1024 is a supported preset |
| `z-image/turbo` | Z-Image | 4 | No (always 1024×1536) |
| `ideogram/v4/quality/text-to-image` | Ideogram | 20 | Per-model body — maps aspect to an `image_size` enum (see below) |
| `openai/gpt-image-1/text-to-image` | GPT-Image | 20 | Per-model body — maps aspect to an OpenAI `size` string (see below) |

### Per-model request bodies (Ideogram v4 + GPT-Image)

Most AtlasCloud models accept ONE uniform request body (`width`/`height` + the
`enable_*` booleans). Two do **not**, so the provider builds a differently-shaped
body for each while every other model keeps the default (live-verified
2026-07-14). The **response** envelope is identical for all of them
(`data.outputs[0]` base64 data-URI), so response parsing is unchanged.

- **Ideogram v4** (`ideogram/v4/quality/text-to-image`) takes a named
  `image_size` aspect enum — `square_hd` (1024×1024), `landscape_16_9`
  (1024×576), `landscape_4_3`, `portrait_9_16`, `portrait_3_4` — **not**
  `width`/`height`. Sending `width`/`height` 400s with a pricing-expression error
  naming `image_size_obj`; that object form is not the real API parameter,
  `image_size` (the enum) is. The provider maps the requested aspect ratio to the
  nearest preset. Ideogram honours `enable_safety_checker`, so provider-side
  moderation still applies.
- **GPT-Image** (`openai/gpt-image-1/text-to-image`) is OpenAI-shaped — a `size`
  string (`1024x1024` / `1024x1536` / `1536x1024`) plus `n`. It **rejects**
  `enable_safety_checker` and `width`/`height` with HTTP 400 "Unknown parameter",
  so the safety flag is omitted entirely (there is no provider-side moderation
  toggle for this model). The provider maps the requested aspect to one of the
  three OpenAI sizes.

- Note: the public AtlasCloud docs/blog pages advertise a stale
  `ideogram/ideogram-v3/text-to-image` id — it 404s. The live authenticated
  `GET /api/v1/models` catalogue is the source of truth for exact ids, not the
  marketing pages.

**⚠️ Data/retention:** AtlasCloud retains generated content for **up to 7 days**
on non-enterprise plans — it is **not** Zero Data Retention (ZDR) by default.
Request an **Enterprise / ZDR** agreement with AtlasCloud if prompt/image
retention matters to you. A single benign prompt is fine for smoke-testing.

## Fireworks setup

The Fireworks API key is loaded exactly like the OpenRouter key — from the
`FIREWORKS_API_KEY` (or `XGEN_FIREWORKS_API_KEY`) environment variable and from
a **git-ignored** project-root `.env.local`:

```
# .env.local  (NEVER commit this file)
FIREWORKS_API_KEY=fw_your_key_here
```

The key is never logged and never written to any tracked file. When it is unset,
selecting the Fireworks provider fails with an actionable "set FIREWORKS_API_KEY
in .env.local" message. Configuration:

| Env var | Config field | Default | Meaning |
|---|---|---|---|
| `FIREWORKS_API_KEY` / `XGEN_FIREWORKS_API_KEY` | `fireworks_api_key` | `None` | Cloud API key (unconfigured = feature off). |
| `XGEN_FIREWORKS_MODEL` | `fireworks_model` | `flux-1-schnell-fp8` | Default cloud model surfaced to the UI. |
| `XGEN_DISABLE_MODERATION` | `disable_moderation` | `True` | Provider-side safety filter toggle (see below). |

Fireworks is one of four optional network providers (with OpenRouter,
Together and AtlasCloud) — it runs only when a request explicitly
selects `provider="fireworks"`, and only sends the prompt + parameters to
Fireworks.ai.

## Moderation toggle (honest framing)

The Generate page's moderation toggle (default **off**) and the
`disable_moderation` config control **provider-side** safety filters only. When
moderation is disabled the Fireworks request sends the documented
`safety_check: false` flag, the Together request sends `disable_safety_checker:
true`, and the AtlasCloud request sends `enable_safety_checker: false`. This does
**not** exempt you from any provider's Terms of Service, which each provider
enforces independently, and it does not affect the local provider. A per-request
`disable_moderation` override on `POST /v1/generate` takes precedence over the
server default.

## Provider-moderated badge

Some cloud models are backed by the OpenAI or Google API under the hood, and
that vendor's own server-side content policy applies **in addition to**, and
independently of, this project's moderation toggle — it cannot be turned off
by `disable_moderation`/`disable_safety_checker`/`enable_safety_checker`, ours
or the aggregator's. Confirmed 2026-07-14: `openai/gpt-image-2` on Together
rejects a filtered prompt via OpenAI's own server-side safety
(`safety_violations=[sexual]`) even with the Together moderation toggle
disabled.

Each `ProviderModelSpec` (`src/xgen/providers/base.py`) carries a `moderated:
bool` flag (default `False`), set `True` for the OpenAI-/Google-vendored model
ids (those starting `openai/` or `google/`) in the Together and AtlasCloud
catalogues:

- Together: `openai/gpt-image-2`, `google/imagen-4.0-ultra`,
  `google/flash-image-3.1`, `google/gemini-3-pro-image`.
- AtlasCloud: `openai/gpt-image-1/text-to-image`, `google/imagen4-ultra`,
  `google/nano-banana-2/text-to-image`.

Every other model (local MLX, FLUX/black-forest-labs, Qwen, StabilityAI,
RunDiffusion, ByteDance/Seedream, Z-Image, Wan, and Ideogram) stays
`moderated: false` — either they have no such hard provider-side block, or (for
Ideogram specifically) it is deliberately left unmarked because its moderation
behaviour is softer and unconfirmed.

The flag is surfaced through `GET /v1/models` (`ModelInfo.moderated`) and shown
in the Generate page as a small "🛡 moderated" badge next to the model
`<select>` (and inline on each moderated option in the dropdown), with a
tooltip: *"This model enforces the provider's content policy, which can't be
disabled."* The badge is purely informational — it never blocks model
selection or generation.

## ⚠️ Fireworks status — unverified / possibly deprecated

Live verification (2026-07-11) could **not** obtain a successful Fireworks image
generation. The synchronous FLUX workflow endpoint returned **HTTP 401
Unauthorized** for a key whose control-plane calls (`GET /inference/v1/models`,
`/v1/accounts`) succeeded and still list `flux-1-schnell-fp8` as available. A
separate Fireworks changelog entry (2026-06-10) states image generation is
deprecated. Whether the 401 reflects deprecation-gating or a new account lacking
image-inference entitlement could not be disambiguated.

Consequence: the Fireworks adapter is built to the documented response shape but
has **not** been observed producing a real image. It **fails cleanly** —
selecting Fireworks surfaces the real HTTP status/body as a clear failed-job
error (never a fabricated result). **The local MLX provider is the
verified-working path.** If Fireworks image generation is confirmed removed,
drop a different cloud provider into the same adapter pattern (one class + one
registry entry).
