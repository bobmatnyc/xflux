---
name: Batch Exploration
description: >
  Grid-style concept exploration using xflux batch (prompt variations) and
  xflux run (seed sweeps with full command control). Covers the exact flags
  available on each command and when to use which.
---

# Batch Exploration

## When to use

Before committing to a full `dev` render, explore the concept space cheaply:
- **Prompt variations**: different descriptions of the same subject
- **Seed sweeps**: same prompt, different random compositions
- **Model comparison**: same prompt across `zimage-turbo` and `dev`

Two commands support this:

| Command | Input | Seed control | Steps/guidance | Use for |
|---|---|---|---|---|
| `xflux batch prompts.txt` | One prompt per line | Random per prompt | Model defaults only | Prompt variation sweep |
| `xflux run commands.txt` | One full xflux command per line | Explicit `--seed` per line | Full flag control | Seed sweeps + parameterised grids |

## xflux batch — prompt variation

`batch` reads a text file with **one prompt per line** and generates one
image per prompt using the model's default steps, guidance, and random seeds.

**Available flags on `batch`:** `--model`, `--output`, `--max-memory`,
`--mlx-cache-limit`, `--low-ram`, `--max-rss`, `--mem-report`.

**Not available on `batch`:** `--steps`, `--guidance`, `--seed`, `--width`,
`--height`, `--preset`, `--theme`. Use `xflux run` when you need those.

```bash
# prompts.txt — one prompt per line, blank lines ignored
# woman in park at golden hour, warm light
# woman in park at golden hour, overcast diffuse light
# woman in park at golden hour, blue hour dusk

xflux batch prompts.txt \
  --model zimage-turbo \
  --output ./drafts/
```

Output filenames follow the standard pattern:
`{slug}_{model}_{seed}_{timestamp}.png` — seeds are random; note the seed
from the sidecar JSON if you want to reproduce a specific result.

## xflux run — seed sweeps and parameterised grids

`xflux run` reads a file of full `xflux image` (or `image`) commands and
executes them sequentially in-process. This enables full flag control per
line, including `--seed`, `--steps`, `--guidance`, `--width`, and `--height`.

```bash
# commands.txt — full xflux image commands, one per line
# xflux image "golden hour portrait" --model zimage-turbo --seed 100 --width 512 --height 512
# xflux image "golden hour portrait" --model zimage-turbo --seed 200 --width 512 --height 512
# xflux image "golden hour portrait" --model zimage-turbo --seed 300 --width 512 --height 512
# xflux image "golden hour portrait" --model zimage-turbo --seed 400 --width 512 --height 512

xflux run commands.txt
```

Or strip the `xflux` prefix (both are normalised by `run`):

```
image "golden hour portrait" --model zimage-turbo --seed 100 --width 512 --height 512
image "golden hour portrait" --model zimage-turbo --seed 200 --width 512 --height 512
```

**Flags on `xflux run`:** `--dry-run`, `--json`, `--continue-on-error`,
`--max-rss` (auto-injected into wan lines).

## Shell loop for quick seed sweeps

For small sweeps without creating a commands file:

```bash
for seed in 100 200 300 400 500 600; do
  xflux image "studio portrait, Rembrandt lighting" \
    --model zimage-turbo \
    --width 512 --height 512 \
    --seed "$seed"
done
```

## Typical exploration workflow

1. **Prompt grid** with `xflux batch` — discover which prompt direction works
2. **Seed sweep** on the winning prompt with a `for` loop or `xflux run` — lock a composition
3. **Full render** of the best seed with `dev` — maximum quality

```bash
# Step 1: prompt variations
xflux batch prompts.txt --model zimage-turbo --output ./step1/

# Step 2: seed sweep on best prompt (seed 300 won in step 1)
for seed in 50 75 100 125 150 175; do
  xflux image "golden hour portrait, warm backlight" \
    --model zimage-turbo --width 512 --height 512 --seed "$seed"
done

# Step 3: full render with dev
xflux image "golden hour portrait, warm backlight, 85mm lens, bokeh" \
  --preset photographer-golden-hour \
  --seed 125
```

## Source-verified commands

- `xflux batch` — `src/xgen/cli.py` lines 787–897 (`batch` command)
  - Required argument: `prompts_file` (Path to text file)
  - Flags: `--model`/`-m`, `--output`/`-o`, `--max-memory`, `--mlx-cache-limit`, `--low-ram/--no-low-ram`, `--max-rss`, `--mem-report`
  - NO `--steps`, `--guidance`, `--seed`, `--width`, `--height`, `--preset`, `--theme`
- `xflux run` — `src/xgen/cli.py` lines 898–1088 (`run` command)
  - Required argument: `command_file` (text file of full xflux image command lines)
  - Flags: `--dry-run`, `--json`, `--continue-on-error/--stop-on-error`, `--max-rss`
- `--model zimage-turbo` — `src/xgen/model_registry.py` line 124 ("zimage-turbo")
- `--preset photographer-golden-hour` — `src/xgen/presets/builtin/photographer-golden-hour/preset.yaml`
