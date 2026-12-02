# Developer Guide

## Requirements

- Apple Silicon Mac (M1 or later; M4 Max recommended)
- macOS 13+
- [uv](https://docs.astral.sh/uv/) installed (`brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Python 3.13 (managed by uv — no manual install needed)
- ffmpeg (for video assembly): `brew install ffmpeg`

---

## Setup

```bash
# Clone / navigate to the project
git clone https://github.com/bobmatnyc/xflux.git
cd xflux

# Install all deps and create the venv (single command, always idempotent)
make install

# Verify the CLI works
uv run xgen --help

# Run the quality gate
make check
```

---

## Dev workflow

```bash
# Format code (ruff format + import sort + auto-fixable lint)
make format

# Lint + type-check only
make lint

# Tests only (no type-check)
make test

# Everything: lint + types + tests
make check

# The Linux CI gate (lint + types + tests that need no MLX or model volume)
make ci
```

CI runs on Linux and deselects Apple-only tests by marker; see
[docs/testing.md](docs/testing.md).

Tests run `pytest` with `addopts = "-m 'not integration'"`, so model-download tests
are always skipped by default. To run integration tests explicitly:

```bash
uv run pytest -m integration
```

---

## Project structure

See CODE_STRUCTURE.md for the full module map.

The key invariant: the CLI (`cli.py`) depends on generators, generators depend on
models. The dependency arrow is one-way — models know nothing about generators or CLI.

---

## Adding a new model

1. Add an entry to `MODEL_REGISTRY` in `src/xgen/model_registry.py` with the
   correct `ModelSpec` (class_module, class_name, config_method, kind, default_steps,
   default_guidance, default_quantize, prompt_style, etc.).
2. No other files need to change — the CLI, generator, and test suite all dispatch
   through the registry.
3. Write a smoke test asserting the new name appears in `SUPPORTED_MODELS`.
4. Run `make check`.

---

## Adding a new generator

1. **Create** `src/xgen/generators/<name>.py`.
2. **Subclass** `BaseGenerator[ImageResult]` or `BaseGenerator[VideoResult]`.
3. **Implement** `generate(self, req: GenerationRequest) -> ResultT`.
4. **Lazy-import** any heavy backend inside `generate()` — never at module top-level.
5. **Wire** the new generator into `cli.py` (new sub-command or new `--backend` value).
6. **Write tests** in `tests/test_<name>.py`. Unit tests mock the backend; heavy tests
   go in a separate file and are decorated `@pytest.mark.integration`.
7. **Run** `make check` until green.

### Minimal generator skeleton

```python
from xgen.generators.base import BaseGenerator
from xgen.models import GenerationRequest, ImageResult


class MyGenerator(BaseGenerator[ImageResult]):
    def generate(self, req: GenerationRequest) -> ImageResult:
        # Lazy-import any heavy dependency here:
        # from somelib import SomeModel  # noqa: PLC0415

        ...  # your implementation

        return ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model=req.model,
            steps=req.steps,
            guidance=req.guidance,
            width=req.width,
            height=req.height,
        )
```

---

## Setting up the Wan2.7 backend (optional)

The `--backend wan` path uses `mlx-video`, which has librosa/numba deps that
conflict with Python 3.13. The solution is a separate Python 3.11 or 3.12 venv.

> **Fast-fail**: If the venv Python does not exist, `xgen video --backend wan`
> raises a `RuntimeError` immediately with actionable setup instructions — it
> will not hang or attempt model downloads.

```bash
# 1. Create a dedicated wan venv (Python 3.12 recommended)
uv venv .venv-wan --python 3.12

# 2. Install mlx-video into it
.venv-wan/bin/pip install git+https://github.com/Blaizzy/mlx-video.git

# 3. Download Wan2.7 weights from the Wan-AI org on Hugging Face:
#      https://huggingface.co/Wan-AI/Wan2.7-T2V-14B (text-to-video)
#    Convert to MLX format following the mlx-video repo README under wan_2/.
#    Place the converted directory at the path in XGEN_WAN_MODEL_DIR.

# 4. Point xgen at the venv and weights directory
export XGEN_WAN_MODEL_DIR=~/.cache/huggingface/wan-t2v-1.3b
export XGEN_WAN_PYTHON_VENV=/path/to/xflux/.venv-wan/bin/python

# 5. Verify the setup (should print the mlx-video help, no errors)
/path/to/xflux/.venv-wan/bin/python -m mlx_video.models.wan_2.generate --help

# 6. Generate
uv run xgen video "your prompt" --backend wan
```

### Wan backend requirements

- Python 3.12 venv at `XGEN_WAN_PYTHON_VENV` (default: `.venv-wan/bin/python`)
- `mlx-video` package installed in that venv
- Wan2.7 MLX weights directory at `XGEN_WAN_MODEL_DIR`
  (default: `~/.cache/huggingface/wan-t2v-1.3b`)
- At least 32 GB of unified memory recommended (14B model)

See `docs/video.md` for full setup instructions.

---

## Configuration reference

All `AppConfig` fields can be overridden by env vars with the `XGEN_` prefix.
See `docs/configuration.md` for the full reference. Key fields:

| Field | Env var | Default |
|---|---|---|
| `default_model` | `XGEN_DEFAULT_MODEL` | `dev` |
| `default_steps` | `XGEN_DEFAULT_STEPS` | `30` |
| `default_guidance` | `XGEN_DEFAULT_GUIDANCE` | `3.5` |
| `default_width` | `XGEN_DEFAULT_WIDTH` | `1152` |
| `default_height` | `XGEN_DEFAULT_HEIGHT` | `1536` |
| `default_quantize` | `XGEN_DEFAULT_QUANTIZE` | `8` |
| `output_dir` | `XGEN_OUTPUT_DIR` | `~/xflux/output` |
| `organize_by_date` | `XGEN_ORGANIZE_BY_DATE` | `true` |
| `max_memory_gb` | `XGEN_MAX_MEMORY_GB` | `None` |
| `mlx_cache_limit_gb` | `XGEN_MLX_CACHE_LIMIT_GB` | `None` |
| `max_rss_gb` | `XGEN_MAX_RSS_GB` | `None` |
| `low_ram` | `XGEN_LOW_RAM` | `false` |
| `video_fps` | `XGEN_VIDEO_FPS` | `12` |
| `video_num_frames` | `XGEN_VIDEO_NUM_FRAMES` | `16` |
| `hf_home` | `XGEN_HF_HOME` | `~/.cache/huggingface` |
| `wan_model_dir` | `XGEN_WAN_MODEL_DIR` | `~/.cache/huggingface/wan-t2v-1.3b` |
| `wan_python_venv` | `XGEN_WAN_PYTHON_VENV` | `<project>/.venv-wan/bin/python` |

You can also create a `.env` file in the project root:

```dotenv
XGEN_DEFAULT_MODEL=zimage-turbo
XGEN_DEFAULT_WIDTH=512
XGEN_DEFAULT_HEIGHT=512
XGEN_OUTPUT_DIR=/Volumes/External/outputs
XGEN_MAX_MEMORY_GB=20
XGEN_MLX_CACHE_LIMIT_GB=4
```
