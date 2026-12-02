# Presets

A **preset** is a named, persona-aware *generation bundle* — a YAML file that
encodes a complete creative starting point: not just style, but also the model,
step count, guidance, output dimensions, and an optional embedded theme
reference. Where a [theme](themes.md) is a style layer only, a preset is the
whole recipe.

Use a preset when you want one command to reproduce a full look-and-technique
combination (for example, a "classic studio portrait" that pins the model,
dimensions, and style all at once).

---

## YAML format

A preset lives in a directory containing a `preset.yaml` file. The directory name
is the preset's name (and should match the `name:` field).

```yaml
name: "portrait"
description: "Classic portrait photography preset"
persona: "photographer"   # photographer | illustrator | storyboarder

# Generation parameter overrides (optional)
model: "dev"
steps: 20
guidance: 3.5
width: 1024
height: 1024

# Style content
style_prompt_fragment: "portrait photography, shallow depth of field, professional studio"
negative_prompt_fragment: "blurry, distorted"

# LoRAs (paths relative to the preset directory)
lora_paths: []
lora_scales: []

# Redux reference images (paths relative to the preset directory)
redux_reference_images: []
redux_strength: null       # 0.0–1.0 when provided

# Embedded theme reference (auto-applied unless --theme is passed explicitly)
theme: "warm-tones"
```

### Field reference

| Field | Type | Default | Purpose |
|---|---|---|---|
| `name` | `str` | required (min length 1) | Preset name; should match the directory name. |
| `description` | `str` | `""` | Human-readable summary. |
| `persona` | `str \| null` | `null` | Persona metadata tag: `photographer`, `illustrator`, or `storyboarder`. |
| `model` | `str \| null` | `null` | Base model override. |
| `steps` | `int \| null` | `null` | Inference steps override (`> 0`). |
| `guidance` | `float \| null` | `null` | Guidance scale override (`> 0.0`). |
| `width` | `int \| null` | `null` | Output width in pixels (`> 0`). |
| `height` | `int \| null` | `null` | Output height in pixels (`> 0`). |
| `style_prompt_fragment` | `str` | `""` | Appended to the user prompt at generate time. |
| `negative_prompt_fragment` | `str` | `""` | Appended to the negative prompt when the model supports it. |
| `lora_paths` | `list[str]` | `[]` | LoRA file paths, **relative to the preset directory**; resolved to absolute on load. |
| `lora_scales` | `list[float]` | `[]` | LoRA scales; must have the same length as `lora_paths`. |
| `redux_reference_images` | `list[str]` | `[]` | Redux reference image paths, **relative to the preset directory**. |
| `redux_strength` | `float \| null` | `null` | Redux embedding strength, `0.0`–`1.0` when provided. |
| `theme` | `str \| null` | `null` | Embedded theme name, auto-applied alongside the preset (overridden by an explicit `--theme`). |

---

## Validation rules

A preset is validated when it is loaded. It must satisfy all of the following, or
loading raises a validation error:

1. **Must do something.** At least one of `model`, `steps`, `guidance`, `width`,
   `height`, `style_prompt_fragment`, `negative_prompt_fragment`, `lora_paths`,
   `redux_reference_images`, or `theme` must be set. A preset that does nothing is
   treated as a configuration mistake.
2. **LoRA lengths agree.** `lora_paths` and `lora_scales` must have equal length.
3. **Redux range.** `redux_strength`, when provided, must be in `0.0`–`1.0`.

---

## Resolution order

When a preset is active, values are applied in the following priority, from
highest to lowest. A value set at a higher level always wins.

1. **Explicit CLI kwargs** — e.g. `--steps 10` overrides the preset's `steps`.
2. **Preset fields** — `model`, `steps`, `guidance`, `width`, `height`,
   `style_prompt_fragment`, etc.
3. **Embedded theme** — the preset's `theme` field, if set and not overridden by
   an explicit `--theme`.
4. **Model registry defaults** — the per-model defaults from `MODEL_REGISTRY`.
5. **AppConfig global defaults** — the `XGEN_*` config defaults.

A preset can embed a theme via its `theme` field. That embedded theme is applied
automatically unless you pass an explicit `--theme` on the command line, in which
case your `--theme` wins.

---

## Source roots

When you pass `--preset <name>`, the preset is looked up by directory name across
three source roots, in order (first match wins):

1. **`project`** — `./presets/` (relative to the current directory).
2. **`global`** — `~/.xgen/presets/` (per-user presets).
3. **`builtin`** — the presets bundled with xgen.

You can also pass an **absolute path** directly to a `preset.yaml` file to bypass
the source-root search entirely (see below).

---

## CLI usage

```bash
# Load a preset by name from the source roots
xflux image "a woman by a window, soft light" --preset portrait

# Load a preset from an explicit absolute path
xflux image "a woman by a window, soft light" --preset /path/to/preset.yaml

# Explicit flags override preset fields (here --steps beats the preset's steps)
xflux image "a woman by a window, soft light" --preset portrait --steps 10

# An explicit --theme overrides the preset's embedded theme
xflux image "a woman by a window, soft light" --preset portrait --theme noir
```

The preset name is the name of the directory that contains `preset.yaml`.

---

## Python API usage

The preset is applied through the same resolution logic as the CLI. Pass the
preset name (or an absolute path to a `preset.yaml`) via the `preset` keyword:

```python
from xgen import generate_image

result = generate_image(
    "a woman by a window, soft light",
    preset="portrait",
)
print(result.path)

# Explicit kwargs still override preset fields
result = generate_image(
    "a woman by a window, soft light",
    preset="portrait",
    steps=10,   # overrides the preset's steps
)

# An explicit theme overrides the preset's embedded theme
result = generate_image(
    "a woman by a window, soft light",
    preset="portrait",
    theme="noir",
)
```

Precedence in the Python API is identical to the CLI: explicit kwargs > preset >
embedded theme > model-registry defaults > global config defaults.

---

## Presets vs. themes

| | Theme | Preset |
|---|---|---|
| **Role** | Style layer only | Complete generation bundle |
| **Carries style content** | Yes | Yes |
| **Carries model / steps / guidance** | Overrides only | Yes |
| **Carries output dimensions** | No | Yes (`width`, `height`) |
| **Carries a persona tag** | No | Yes (`persona`) |
| **Can embed the other** | No | Yes — a preset can reference a `theme` |
| **File** | `theme.yaml` | `preset.yaml` |

Rule of thumb: reach for a **theme** when you only want to reuse a *look*, and a
**preset** when you want to reproduce a full *recipe* — model, size, technique,
and style together. Because a preset can embed a theme, the two compose cleanly:
build your reusable looks as themes, then reference them from presets that add
the technical settings.
