---
name: Preset Authoring (Illustrator)
description: >
  Write a custom preset YAML (the real PresetSpec schema) to bottle an
  illustration signature look as a reusable --preset, with the three-tier
  search path, precedence rules, and embedded themes. Use to encode a style.
---

# Preset Authoring (Illustrator)

## When to use

You keep reaching for the same model, steps, guidance, dimensions, and style
phrasing for a recognisable look — an anime bundle, a dark-fantasy recipe,
a house illustration style. Encode it once and invoke it with `--preset`.

## Preset anatomy

A preset is a directory named after the preset + a `preset.yaml` inside it.

```
presets/
  my-anime-bundle/
    preset.yaml          ← the only required file
```

Minimal `preset.yaml` (must set at least one meaningful field):

```yaml
name: my-anime-bundle      # required; should match directory name
description: >
  Anime cel look: qwen, cel shading, vibrant key-frame styling.

persona: illustrator       # optional metadata tag

# --- Generation overrides (applied only when user did NOT set the flag) ---
model: qwen
steps: 4
guidance: 4.0
width: 1024
height: 1024

# --- Style fragments ---
style_prompt_fragment: >-
  cel shading, crisp lineart, vibrant colours, anime key frame,
  dynamic composition

negative_prompt_fragment: >-
  photorealistic, muddy colours, blurry

# --- Optional: LoRA (paths relative to the preset directory) ---
lora_paths: []
lora_scales: []

# --- Optional: Redux reference images (relative to preset directory) ---
redux_reference_images: []
redux_strength: null

# --- Optional: Embed a theme (auto-applies if --theme not passed) ---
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

## Search path (first match wins)

1. `./presets/<name>/preset.yaml` — project-local (relative to cwd / project root)
2. `~/.xgen/presets/<name>/preset.yaml` — global user presets
3. `{xgen_package}/presets/builtin/<name>/preset.yaml` — shipped built-in presets

```bash
mkdir -p presets/my-anime-bundle      # write preset.yaml inside
xflux image "magical girl mid-transformation" --preset my-anime-bundle
xflux preset list                     # shows all three tiers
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

## Illustrator example — dark-fantasy with LoRA

```yaml
name: dark-fantasy-ink
description: Moody dark-fantasy concept art with a custom ink LoRA.
model: flux2-klein-9b
steps: 20
guidance: 3.5
width: 1152
height: 1536
style_prompt_fragment: >-
  dark fantasy concept art, dramatic chiaroscuro, intricate inkwork,
  ominous atmosphere
lora_paths: ["ink-style.safetensors"]
lora_scales: [0.8]
```

## Embedding a theme

```yaml
name: storybook-spread
description: Warm picture-book illustration, landscape spread.
width: 1536
height: 1024
theme: example-warm          # auto-applies when --theme not explicit
style_prompt_fragment: "soft storybook illustration, gentle gouache texture"
```

Explicit `--theme foo` always beats the preset's embedded theme.

## Inspecting presets

```bash
xflux preset show illustrator-anime
xflux preset validate my-anime-bundle
```

## Source-verified references

- `PresetSpec` schema — `src/xgen/presets/schema.py`
- Search path logic — `src/xgen/presets/loader.py`
- Precedence implementation — `src/xgen/request_builder.py`
- Built-in presets — `src/xgen/presets/builtin/illustrator-*/preset.yaml`
- `--preset` flag — `src/xgen/cli.py` (image command, `preset` parameter)
