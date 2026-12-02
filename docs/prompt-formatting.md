# Prompt Formatting

Different models were trained on different prompt formats. xgen applies per-model
formatting automatically so you get the best results without needing to know the
internal representation.

Implemented in `src/xgen/prompt_formatter.py`.

---

## Prompt Styles

### passthrough (all models except ideogram)

For `dev`, `schnell`, `zimage-turbo`, `qwen`, and `qwen-edit`, the prompt is sent
verbatim — no transformation applied.

```python
# What happens internally (identity)
format_prompt("a red fox in snow", "passthrough")
# => "a red fox in snow"
```

These models accept natural language prompts directly. Write what you want to see.

---

### ideogram (Ideogram-4 model)

Ideogram 4 was trained on **structured JSON captions** rather than plain text. Passing
plain text still works but triggers a warning from mflux and can reduce output quality
and increase safety-filter false positives.

xgen wraps plain prompts automatically in the minimal valid caption schema:

```python
format_prompt("a red fox in snow", "ideogram")
# => {
#   "high_level_description": "a red fox in snow",
#   "compositional_deconstruction": {
#     "background": "a red fox in snow",
#     "elements": [
#       {
#         "type": "obj",
#         "bbox": [100, 100, 900, 900],
#         "desc": "a red fox in snow"
#       }
#     ]
#   }
# }
```

**Schema notes:**
- `high_level_description`: the full prompt, verbatim
- `compositional_deconstruction.background`: scene context (prompt verbatim)
- `compositional_deconstruction.elements[0]`: a single "obj" element
  - `bbox`: `[y_min, x_min, y_max, x_max]` in `[0, 1000]` units — the `[100, 100, 900, 900]` value covers ~80% of the canvas, appropriate for a main subject
  - `desc`: element description (prompt verbatim)

This is the **minimal valid schema** — it satisfies Ideogram 4's training
distribution with no inference or rewriting of the user's words. The same prompt
string appears three times in the structure, so the transformation is fully
deterministic and reversible.

---

## Image system prompt (positive append + gated negative)

Before per-model formatting, `build_image_request` (the single GENERATE choke
point shared by the CLI `image` command and the `/v1/generate` API) injects a
persisted, editable **image system prompt**:

- **Positive** — `image_system_prompt` is appended to your prompt for **every**
  model (exactly like a theme/preset style fragment: `"<your prompt>, <system
  prompt>"`).
- **Negative** — `image_negative_prompt` is merged into the negative prompt
  **only** for models that both accept a negative prompt and run
  classifier-free guidance (`default_guidance` is not `None`). It is skipped for
  guidance-free models (`schnell`, `zimage-turbo`) and models without a negative
  prompt (`ideogram`, Fill/Kontext/ControlNet, Klein) — where a negative never
  runs and would be a silent no-op.

The persisted defaults (and the master enable switch) live in the Settings store
— see [docs/configuration.md](configuration.md#image-system-prompt-settings-only--no-xgen_-env).
Override or disable them per request with `--system-prompt` / `--system-negative-prompt`
(CLI) or `system_prompt` / `system_negative_prompt` (API); an empty string
disables the directive for that run. **Develop's internal generative stages
(object removal, AI-enhance) are out of scope** and never receive the system
prompt.

**Ideogram 3×-duplication caveat.** Because the positive directive is appended
*before* ideogram's JSON wrapping, it becomes part of the plain caption that gets
embedded into the structured JSON — and the ideogram formatter repeats the
caption text across several JSON fields (`high_level_description`,
`compositional_deconstruction`, …). The system-prompt text therefore appears
multiple times in the final ideogram caption. This is harmless (it mirrors how
the base prompt itself is duplicated) but if you want a clean, single-mention
ideogram caption, disable the positive for that run
(`--system-prompt ""`) or use `--raw-prompt`.

The positive append also applies under `--raw-prompt` (consistent with the
theme/preset fragments, which likewise append under raw mode) — `--raw-prompt`
only bypasses the per-model *formatting*, not the request-level system prompt.
Pass `--system-prompt ""` alongside `--raw-prompt` for a truly verbatim prompt.

---

## Bypassing Formatting: --raw-prompt

To send a prompt verbatim regardless of model:

```bash
# Send raw text to ideogram (skips JSON wrapping)
uv run xgen image "a cat on a roof" --model ideogram --raw-prompt

# Or via the --no-raw-prompt flag (the default)
uv run xgen image "a cat on a roof" --model ideogram --no-raw-prompt
```

**When to use `--raw-prompt`:**
- You have already formatted the ideogram JSON caption yourself
- You want to test the raw model behaviour
- Debugging prompt-quality issues

**When NOT to use `--raw-prompt` with ideogram:**
- For normal use — the automatic wrapping silences the mflux warning and
  ensures the model sees the expected caption format

---

## Video Keyframes

The `xgen video` command (mflux backend) generates keyframes using the same image
model. Per-model prompt formatting applies to each keyframe. Pass `--raw-prompt` on
the video command to bypass formatting for all keyframes:

```bash
uv run xgen video "a fox in snow" --model ideogram --raw-prompt
```

---

## PromptStyle Registry

The prompt style is set per model in `model_registry.py`:

| Model | PromptStyle |
|---|---|
| `dev` | `passthrough` |
| `schnell` | `passthrough` |
| `zimage-turbo` | `passthrough` |
| `qwen` | `passthrough` |
| `qwen-edit` | `passthrough` |
| `ideogram` | `ideogram` |

Adding a new model? Assign `prompt_style="passthrough"` (default) or
`prompt_style="ideogram"` in its `ModelSpec`.
