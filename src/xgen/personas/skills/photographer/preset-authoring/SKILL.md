---
name: Preset Authoring
description: >
  How to write a custom preset YAML (the real PresetSpec schema), the three-tier
  search path, precedence rules, and how to embed a theme. Use when you want to
  encode a photographer's signature look as a reusable --preset bundle.
---

# Preset Authoring

## When to use

You have a combination of model, steps, guidance, dimensions, style fragment,
and negative fragment that you reach for repeatedly — a personal golden-hour
recipe, a preferred street-photography look, a product-photography baseline.
Encode it as a preset and invoke it with a single `--preset` flag.

## Preset anatomy

A preset is a directory named after the preset + a `preset.yaml` file inside it.

```
presets/
  my-warm-portrait/
    preset.yaml          ← the only required file
```

Minimal `preset.yaml` (must contain at least one meaningful field):

```yaml
name: my-warm-portrait     # required; should match directory name
description: >
  Warm portrait look: soft golden light, 85mm, dev model.

persona: photographer      # optional metadata tag

# --- Generation overrides (applied only when user did NOT set the flag) ---
model: dev
steps: 25
guidance: 3.5
width: 1152
height: 1536

# --- Style fragments ---
style_prompt_fragment: >-
  warm golden backlight, 85mm portrait lens, shallow depth of field,
  soft bokeh, cinematic

negative_prompt_fragment: >-
  harsh flash, flat lighting, overexposed

# --- Optional: LoRA (paths relative to the preset directory) ---
lora_paths: []
lora_scales: []

# --- Optional: Redux reference images (relative to preset directory) ---
redux_reference_images: []
redux_strength: null

# --- Optional: Embed a theme ---
# Applies automatically when --theme is NOT passed explicitly.
theme: null
```

## Full PresetSpec field reference

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | str | required | Must match directory name |
| `description` | str | `""` | Human-readable summary |
| `persona` | str \| None | `None` | Metadata tag; not enforced |
| `model` | str \| None | `None` | Must be a valid MODEL_REGISTRY key |
| `steps` | int \| None | `None` | Integer, `> 0` |
| `guidance` | float \| None | `None` | Float, `> 0.0` |
| `width` | int \| None | `None` | Pixels, `> 0` |
| `height` | int \| None | `None` | Pixels, `> 0` |
| `style_prompt_fragment` | str | `""` | Appended to user prompt |
| `negative_prompt_fragment` | str | `""` | Appended to negative prompt (models that support it) |
| `lora_paths` | list[str] | `[]` | Relative to preset directory |
| `lora_scales` | list[float] | `[]` | Must match `lora_paths` length |
| `redux_reference_images` | list[str] | `[]` | Relative to preset directory |
| `redux_strength` | float \| None | `None` | 0.0–1.0 |
| `theme` | str \| None | `None` | Theme name; auto-applied if `--theme` not explicit |

Validated by `src/xgen/presets/schema.py` — a `ValidationError` is raised if
none of the meaningful fields are set, or if `lora_paths` and `lora_scales`
have different lengths, or if `redux_strength` is outside [0.0, 1.0].

## Search path (first match wins)

1. `./presets/<name>/preset.yaml` — project-local (relative to cwd / project root)
2. `~/.xgen/presets/<name>/preset.yaml` — global user presets
3. `{xgen_package}/presets/builtin/<name>/preset.yaml` — shipped built-in presets

Create a project-local preset for per-project looks; create a global preset
for your go-to style across all projects.

```bash
# Project-local
mkdir -p presets/my-warm-portrait
# write preset.yaml here
xflux image "portrait prompt" --preset my-warm-portrait

# Global user
mkdir -p ~/.xgen/presets/my-warm-portrait
# write preset.yaml here
xflux image "portrait prompt" --preset my-warm-portrait

# Inspect what's available (shows all three tiers)
xflux preset list
```

## Precedence rules

```
Defaults
  ← theme numeric overrides (model, steps, guidance)
    ← preset numeric overrides (model, steps, guidance, width, height)
      ← explicit CLI flags (always win)
```

Style fragments **accumulate** in this order:
`[user prompt], [theme style_prompt_fragment], [preset style_prompt_fragment]`

LoRAs **accumulate**: theme LoRAs + preset LoRAs are both applied.
Redux refs: explicit `--style-ref` wins; then theme refs; then preset refs.

## Embedding a theme

A preset can auto-apply a theme when `--theme` is not explicit:

```yaml
name: storyboard-noir
description: Cinematic noir storyboard, widescreen.
width: 1920
height: 816
theme: example-noir    # auto-applies themes/example-noir/ style
style_prompt_fragment: "widescreen storyboard panel, sharp establishing shot"
```

Explicit `--theme foo` always beats the preset's embedded theme.

## Built-in photographer presets

| Preset | Model | Steps | Dims | Style |
|---|---|---|---|---|
| `photographer-golden-hour` | `dev` | 25 | 1152×1536 | Warm backlight, rim glow |
| `photographer-studio-portrait` | `dev` | 20 | 1152×1536 | Three-point studio |
| `photographer-street` | `zimage-turbo` | 4 | 1024×1024 | Candid, square |
| `photographer-product` | `dev` | 20 | 1536×1536 | Clean neutral background |

Inspect a preset's full resolved spec:

```bash
xflux preset show photographer-golden-hour
xflux preset validate my-warm-portrait
```

## Source-verified references

- `PresetSpec` schema — `src/xgen/presets/schema.py`
- Search path logic — `src/xgen/presets/loader.py` (`_preset_search_roots`)
- Precedence implementation — `src/xgen/request_builder.py`
- CLI commands `preset list / show / validate` — `src/xgen/presets/cli.py`
- Built-in presets — `src/xgen/presets/builtin/photographer-*/preset.yaml`
- `--preset` flag — `src/xgen/cli.py` (image command, `preset_name` parameter)
