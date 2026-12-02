# Code Structure

```
xflux/
├── src/
│   └── xgen/                           # Main package (installed as "xgen")
│       ├── __init__.py                 # Package marker; exports __version__
│       ├── cli.py                      # Typer app: image, video, batch sub-commands
│       │                               # Epilog points to docs/ directory
│       ├── config.py                   # AppConfig (pydantic-settings, XGEN_* env vars)
│       │                               # apply_memory_limits(), _maybe_start_rss_watchdog()
│       ├── model_registry.py           # MODEL_REGISTRY: ModelSpec per model
│       │                               # Single source of truth for all model variants
│       ├── prompt_formatter.py         # Per-model prompt formatting
│       │                               # PromptStyle: "passthrough" | "ideogram"
│       │                               # format_prompt() dispatches to correct formatter
│       ├── memory_guard.py             # MemoryGuard daemon thread (RSS watchdog)
│       │                               # os._exit(137) when RSS > limit_bytes
│       ├── models.py                   # Pydantic models: GenerationRequest, ImageResult, VideoResult
│       ├── _mlx_shim.py               # MLX shim: no-op safely when MLX absent (tests/CI)
│       └── generators/                 # Generation backend package
│           ├── __init__.py             # Re-exports BaseGenerator
│           ├── base.py                 # BaseGenerator[T] — abstract ABC interface
│           ├── image.py                # MFluxImageGenerator — lazy mflux import, in-process cache
│           └── video.py                # SimpleFrameVideoGenerator (mflux keyframes + ffmpeg)
│                                       # WanVideoGenerator (Wan2.7 via mlx-video subprocess)
│
├── tests/
│   ├── __init__.py
│   ├── test_smoke.py                   # CLI --help, imports, ABC, model validation (offline)
│   ├── test_config.py                  # AppConfig defaults + env-var override + get_output_dir
│   ├── test_models.py                  # GenerationRequest / ImageResult / VideoResult validation
│   ├── test_generators.py              # Regression tests: model cache, falsy-zero seed, ffmpeg, etc.
│   ├── test_video_part_b.py            # Video path hardening: frame count, fps, concat list, etc.
│   ├── test_video_seed.py              # --seed option on xgen video: help text + value threading
│   ├── test_memory_guard.py            # MemoryGuard daemon thread: RSS polling, on_exceed callback
│   ├── test_memory.py                  # apply_memory_limits(), _maybe_start_rss_watchdog()
│   ├── test_model_registry.py          # MODEL_REGISTRY completeness and ModelSpec invariants
│   ├── test_prompt_formatter.py        # format_prompt(): passthrough identity, ideogram JSON schema
│   ├── test_filename_collision.py      # _build_output_stem() collision-safe scheme
│   └── test_model_paths.py             # Lazy mflux import path smoke tests
│
├── docs/
│   ├── README.md                       # Documentation index and quickstart
│   ├── usage.md                        # Full CLI reference: image, video, batch (every flag)
│   ├── models.md                       # Model registry reference with measured performance
│   ├── prompt-formatting.md            # Per-model prompt formatting (passthrough vs ideogram JSON)
│   ├── memory.md                       # Memory management guide: flags, env vars, Apple Silicon tips
│   ├── video.md                        # Video generation: mflux keyframes, ffmpeg, Wan2.7 setup
│   ├── configuration.md                # All XGEN_* env vars, output dir, filename scheme
│   └── troubleshooting.md              # Common issues and fixes
│
├── .github/
│   └── workflows/
│       └── ci.yml                      # GitHub Actions: lint + typecheck + test on macos-14
│
├── pyproject.toml                      # Project metadata, deps, ruff/mypy/pytest config
├── Makefile                            # install / build / format / lint / test / check / clean
├── .gitignore                          # Ignores .venv, outputs, model weights, media files
├── CLAUDE.md                           # Priority-ranked project instructions for AI assistants
├── DEVELOPER.md                        # Human dev guide: setup, workflow, add-generator howto
├── CODE_STRUCTURE.md                   # This file
└── README.md                           # User-facing quickstart and model table
```

## Dependency graph (no cycles)

```
cli.py
  └── config.py           (AppConfig, apply_model_env)
  └── model_registry.py   (MODEL_REGISTRY, SUPPORTED_MODELS)
  └── generators/
        ├── image.py
        │     └── base.py
        │     └── models.py
        │     └── model_registry.py   (MODEL_REGISTRY dispatch)
        │     └── prompt_formatter.py (format_prompt)
        │     └── config.py           (_ensure_mlx_configured)
        └── video.py
              └── base.py
              └── models.py
              └── image.py  (SimpleFrameVideoGenerator uses MFluxImageGenerator)
              └── config.py (AppConfig)

config.py
  └── memory_guard.py     (MemoryGuard)
  └── _mlx_shim.py        (shim for set_memory_limit, set_cache_limit)

models.py                  (leaf — no xgen imports)
model_registry.py          (imports prompt_formatter.PromptStyle only)
prompt_formatter.py        (leaf — no xgen imports)
memory_guard.py            (leaf — no xgen imports; uses psutil, rich, os)
generators/base.py         (imports models only)
```

## Key design decisions

| Decision | Rationale |
|---|---|
| src/ layout | Prevents accidental import of development tree; forces install |
| Lazy mflux imports | `--help` and tests work without mflux installed (offline safe) |
| BaseGenerator[T] Generic ABC | CLI can be backend-agnostic; mypy enforces the contract |
| pydantic-settings config | Zero-boilerplate env-var overrides; type-safe at runtime |
| MODEL_REGISTRY | Single source of truth: adding a model requires only one entry here |
| prompt_formatter.py | Decouples prompt shaping from generation; testable in isolation |
| memory_guard.py | Separates RSS backstop logic from config; testable with fake RSS getter |
| SimpleFrameVideoGenerator | Delivers working video immediately after `uv sync` (no extra models) |
| WanVideoGenerator subprocess | Isolates mlx-video's Python 3.11/3.12 dep conflict from xgen's 3.13 venv |
| Seed threading to GenerationRequest | Seed=0 preserved via `is not None` check (not falsy-zero trap) |
