# Themes

A **theme** is a named, reusable *style layer* — a small YAML file that bundles a
style prompt fragment, optional LoRAs, optional Redux reference images, and
optional model/step/guidance overrides. Applying a theme lets you keep a
consistent look across many generations and share it across projects without
retyping long style prompts.

Themes are a **style layer only**. They do not carry output dimensions, personas,
or a complete generation recipe — for that, see [Presets](presets.md).

---

## YAML format

A theme lives in a directory containing a `theme.yaml` file. The directory name
is the theme's name (and should match the `name:` field).

```yaml
name: "noir"
description: "High-contrast black and white cinematic style"

# Model / generation overrides (optional)
model: "dev"          # base model override
steps: 20             # inference steps override
guidance: 3.5         # guidance scale override

# Style content
style_prompt_fragment: "high contrast, black and white, cinematic noir, deep shadows, 1940s atmosphere"
negative_prompt_fragment: "color, bright, cheerful"

# LoRAs (paths relative to the theme directory)
lora_paths: []
lora_scales: []

# Redux reference images (paths relative to the theme directory)
redux_reference_images: []
redux_strength: null   # 0.0–1.0 when provided
```

### Field reference

| Field | Type | Default | Purpose |
|---|---|---|---|
| `name` | `str` | required (min length 1) | Theme name; should match the directory name. |
| `description` | `str` | `""` | Human-readable summary. |
| `model` | `str \| null` | `null` | Base model override. |
| `steps` | `int \| null` | `null` | Inference steps override (`> 0`). |
| `guidance` | `float \| null` | `null` | Guidance scale override (`> 0.0`). |
| `style_prompt_fragment` | `str` | `""` | Appended to the user prompt at generate time. |
| `negative_prompt_fragment` | `str` | `""` | Appended to the negative prompt when the model supports it. |
| `lora_paths` | `list[str]` | `[]` | LoRA file paths, **relative to the theme directory**; resolved to absolute on load. |
| `lora_scales` | `list[float]` | `[]` | LoRA scales; must have the same length as `lora_paths`. |
| `redux_reference_images` | `list[str]` | `[]` | Redux reference image paths, **relative to the theme directory**. |
| `redux_strength` | `float \| null` | `null` | Redux embedding strength, `0.0`–`1.0` when provided. |

---

## Validation rules

A theme is validated when it is loaded. It must satisfy all of the following, or
loading raises a validation error:

1. **Must do something.** At least one of `style_prompt_fragment`, `lora_paths`,
   or `redux_reference_images` must be set. A theme that does nothing is treated
   as a configuration mistake.
2. **LoRA lengths agree.** `lora_paths` and `lora_scales` must have equal length.
3. **Redux range.** `redux_strength`, when provided, must be in `0.0`–`1.0`.

---

## Resolution order

When a theme is active, values are applied in the following priority, from
highest to lowest. A value set at a higher level always wins.

1. **Explicit CLI flag** — e.g. `--steps 10` overrides the theme's `steps`.
2. **Theme values** — `model`, `steps`, `guidance`, `style_prompt_fragment`, etc.
3. **Model registry defaults** — the per-model defaults from `MODEL_REGISTRY`.
4. **AppConfig global defaults** — the `XGEN_*` config defaults.

In other words: anything you pass explicitly on the command line always wins over
the theme; anything the theme sets wins over the model registry and global
defaults.

---

## Search paths

When you pass `--theme <name>`, the theme is looked up by directory name in the
following locations, in order (first match wins):

1. `./themes/` — project-local themes (relative to the current directory).
2. `~/.xgen/themes/` — global user themes.

You can also pass an **absolute path** directly to a `theme.yaml` file to bypass
the search entirely (see below).

---

## CLI usage

```bash
# Load a theme by name from the search paths
xflux image "a lone detective on a rainy street" --theme noir

# Load a theme from an explicit absolute path
xflux image "a lone detective on a rainy street" --theme /absolute/path/to/theme.yaml

# Explicit flags override theme values (here --steps beats the theme's steps)
xflux image "a lone detective on a rainy street" --theme noir --steps 10
```

The theme name is the name of the directory that contains `theme.yaml`.

---

## Python API usage

The theme is applied through the same resolution logic as the CLI. Pass the
theme name (or an absolute path to a `theme.yaml`) via the `theme` keyword:

```python
from xgen import generate_image

result = generate_image(
    "a lone detective on a rainy street",
    theme="noir",
)
print(result.path)

# Explicit kwargs still override theme values
result = generate_image(
    "a lone detective on a rainy street",
    theme="noir",
    steps=10,   # overrides the theme's steps
)
```

Precedence in the Python API is identical to the CLI: explicit kwargs > theme >
model-registry defaults > global config defaults.
