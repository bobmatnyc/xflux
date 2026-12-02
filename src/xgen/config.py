"""Centralised application configuration via pydantic-settings.

Why: All knobs live here so users can override via XGEN_* env vars or a .env
     file without touching source code — single-path configuration, zero magic.
What: AppConfig is a pydantic-settings BaseSettings class. On instantiation it
      merges field defaults with values from the environment (prefix XGEN_) and
      an optional .env file. get_output_dir() builds dated output paths.
      apply_model_env() exports hf_home as HF_HOME so model resolution is
      deterministic regardless of the ambient shell environment.
      apply_memory_limits() calls MLX setters to enforce the configured caps.
      _maybe_start_rss_watchdog() starts a MemoryGuard backstop thread when
      max_rss_gb or max_memory_gb is configured.
Test: Instantiate AppConfig() with no env vars; assert default_model == "dev";
      assert get_output_dir("images") ends with today's date segment when
      organize_by_date is True.
      Call apply_model_env(cfg); assert os.environ["HF_HOME"] == str(cfg.hf_home).
      Call apply_memory_limits(cfg with max_memory_gb=8); assert shim.set_memory_limit
      was called with 8 * 1024**3.
"""

from __future__ import annotations

import os
import tempfile
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from xgen._mlx_shim import shim as _mlx_shim

if TYPE_CHECKING:
    # Imported lazily in _maybe_start_rss_watchdog: memory_guard imports psutil,
    # and config is on the import path of xgen.vision (xflux tag), which never
    # starts the watchdog.
    from xgen.memory_guard import MemoryGuard


def _get_project_root() -> Path:
    """Return the xgen project root, evaluated at call time.

    Why: The .env files and the default Wan venv live in the project checkout.
         One resolver keeps their locations consistent.
    What: Returns ``Path(XGEN_HOME)`` when the ``XGEN_HOME`` env var is set (the
          launcher always exports it); otherwise the root derived from this
          module's location (``src/xgen/config.py`` → 3 parents up).
    Test: ``test_config.py`` dotenv-path tests; ``test_wan_python_venv_default_under_project``.
    """
    xgen_home = os.environ.get("XGEN_HOME", "")
    if xgen_home:
        return Path(xgen_home)
    # src/xgen/config.py → parent → src/xgen/ → parent → src/ → parent → project root
    return Path(__file__).resolve().parent.parent.parent


def _default_output_dir() -> Path:
    """Return the default output root: ``~/xflux/output``.

    Why: The output root must work on any machine without configuration;
         XGEN_OUTPUT_DIR overrides it.
    What: ``Path.home() / "xflux" / "output"``, evaluated at instantiation time.
    Test: ``test_default_output_dir_is_xgen_output``.
    """
    return Path.home() / "xflux" / "output"


def _default_hf_home() -> Path:
    """Return the default Hugging Face cache directory.

    Why: Matches the Hugging Face convention so an existing model cache is
         reused; XGEN_HF_HOME overrides it.
    What: ``Path(HF_HOME)`` when that env var is set, else
          ``~/.cache/huggingface``.
    Test: ``TestHfHomeConfig.test_default_hf_home`` in ``test_model_paths.py``.
    """
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        return Path(hf_home)
    return Path.home() / ".cache" / "huggingface"


def _default_wan_python() -> str:
    """Return the default Wan/mlx-video interpreter: ``<project>/.venv-wan/bin/python``.

    Why: ``xflux setup-wan`` creates the Wan venv inside the project checkout;
         XGEN_WAN_PYTHON_VENV overrides it.
    What: ``str(_get_project_root() / ".venv-wan" / "bin" / "python")``.
    Test: ``test_wan_python_venv_default_under_project``.
    """
    return str(_get_project_root() / ".venv-wan" / "bin" / "python")


def _get_dotenv_path() -> Path:
    """Return the absolute path to the project .env file, evaluated at call time.

    Why: pydantic-settings resolves a relative env_file against the process CWD.
         When xflux uses `uv run --project` (not `--directory`) the CWD is the
         user's directory, not the project root — so ".env" would look in the
         wrong place.  Deriving the path here (from XGEN_HOME or this module's
         location) makes .env load correctly regardless of where the user ran
         xflux.  Evaluated at call time (not import time) so that tests can set
         XGEN_HOME via monkeypatch before instantiating AppConfig.
    What: Returns ``Path(XGEN_HOME) / ".env"`` when the ``XGEN_HOME`` env var
          is set (the launcher always exports it).  Falls back to the path
          derived from this module's location: ``src/xgen/config.py`` → 3 parents
          up → project root → ``.env``.  This handles direct invocations like
          ``uv run --directory <project> xgen ...`` where XGEN_HOME may
          be absent but the module location is deterministic.
    Test: monkeypatch XGEN_HOME to a temp dir; assert the returned Path equals
          ``tmp_path / ".env"``.  With XGEN_HOME unset, assert the path equals
          ``Path(__file__).resolve().parent.parent.parent / ".env"``.
    """
    return _get_project_root() / ".env"


def _get_dotenv_local_path() -> Path:
    """Return the absolute path to the project ``.env.local`` file.

    Why: The infographic feature needs an OpenRouter API key that must never be
         committed. ``.env.local`` is the conventional git-ignored companion to
         ``.env`` for machine-local secrets. Resolving it with the SAME
         directory logic as ``_get_dotenv_path`` (XGEN_HOME, else module
         location) means the key loads regardless of where xflux was invoked
         from — exactly like ``.env`` — and a MISSING ``.env.local`` is never an
         error (pydantic-settings' DotEnvSettingsSource treats an absent
         env_file as an empty source).
    What: Returns ``Path(XGEN_HOME) / ".env.local"`` when ``XGEN_HOME`` is set,
          otherwise the project-root ``.env.local`` derived from this module's
          location. Sibling of ``_get_dotenv_path``'s result.
    Test: monkeypatch XGEN_HOME to a temp dir; assert the returned Path equals
          ``tmp_path / ".env.local"``. With XGEN_HOME unset, assert the path
          equals ``Path(__file__).resolve().parent.parent.parent / ".env.local"``.
    """
    return _get_project_root() / ".env.local"


class AppConfig(BaseSettings):
    """Runtime configuration for xgen, fully env-var-overridable.

    Why: Centralising config here avoids scattered constants and lets the same
         binary serve different machines and workflows by changing env vars only.
    What: Loads from env (prefix XGEN_) and optional .env file; provides typed
          accessors for all generation knobs, paths, and performance flags.
    Test: Set XGEN_DEFAULT_MODEL=schnell in env; assert AppConfig().default_model
          == "schnell". Assert get_output_dir returns a Path under output_dir.
    """

    model_config = SettingsConfigDict(
        env_prefix="XGEN_",
        env_file=".env",  # sentinel: non-None so _env_file=None callers are detectable
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Override dotenv source to resolve .env/.env.local from XGEN_HOME or module location.

        Why: The default dotenv source resolves env_file relative to CWD.  When
             xflux uses --project the CWD is the user's directory, not the
             project root, so ".env" would not be found.  Building a fresh
             DotEnvSettingsSource with _get_dotenv_path() (evaluated here, at
             instantiation time) picks up the absolute path instead.  A SECOND
             source for ``.env.local`` (higher precedence than ``.env``, lower
             than real environment variables) loads machine-local secrets such
             as OPENROUTER_API_KEY — see _get_dotenv_local_path.  A missing
             ``.env.local`` is not an error.
        What: If the caller explicitly suppressed dotenv loading by passing
              _env_file=None, pydantic-settings sets dotenv_settings.env_file to
              None — that intent is preserved unchanged (BOTH ``.env`` and
              ``.env.local`` stay suppressed, so tests passing _env_file=None
              never pick up an ambient secrets file).  Otherwise the default
              dotenv source is replaced with two sources pointing at the
              absolute paths returned by _get_dotenv_local_path() (first, wins)
              and _get_dotenv_path() (second).
        Test: Set XGEN_HOME, call AppConfig(); assert the value from XGEN_HOME/.env
              is loaded.  Write OPENROUTER_API_KEY into XGEN_HOME/.env.local and
              assert AppConfig().openrouter_api_key picks it up; a value in
              .env.local overrides the same key in .env.  Call
              AppConfig(_env_file=None); assert the .env value is absent
              (suppression still works and covers .env.local too).
        """
        # Honour an explicit _env_file=None from the caller (used in tests to
        # suppress dotenv loading without altering the filesystem).
        if isinstance(dotenv_settings, DotEnvSettingsSource) and dotenv_settings.env_file is None:
            return (init_settings, env_settings, dotenv_settings, file_secret_settings)

        return (
            init_settings,
            env_settings,
            DotEnvSettingsSource(
                settings_cls,
                env_file=_get_dotenv_local_path(),
                env_file_encoding="utf-8",
            ),
            DotEnvSettingsSource(
                settings_cls,
                env_file=_get_dotenv_path(),
                env_file_encoding="utf-8",
            ),
            file_secret_settings,
        )

    # --- Generation defaults ----------------------------------------------- #
    default_model: str = "dev"
    default_quantize: int | None = 8
    default_steps: int = 30
    default_guidance: float = 3.5
    default_width: int = 1152
    default_height: int = 1536

    # Opt-in gate for models flagged ModelSpec.requires_opt_in=True (currently
    # only "qwen-2512").  Such a model has been observed to trigger a NATIVE MLX
    # crash (SIGSEGV in libmlx during eval) that aborts the whole process — and
    # because the desktop app runs the API server, the generation worker, AND
    # the GUI in ONE process, that native abort takes the entire app down (it
    # cannot be caught as a failed job, unlike an ordinary Python exception).
    # Left False, requesting such a model fails fast with a clear, actionable
    # error BEFORE any native weight load — surfacing as a FAILED job while the
    # app stays alive.  Set True (XGEN_ENABLE_UNVERIFIED_MODELS=1) to opt in and
    # attempt the model anyway (e.g. on a machine where it is known to work).
    enable_unverified_models: bool = False

    # --- Output organisation ----------------------------------------------- #
    # Root directory for all generated outputs.  Sub-directories (images/,
    # videos/, batch/) are created automatically; date nesting is added when
    # organize_by_date=True.  Override via XGEN_OUTPUT_DIR env var or .env.
    output_dir: Path = Field(default_factory=_default_output_dir)
    organize_by_date: bool = True

    # --- Apple Silicon memory management ------------------------------------ #
    # Hard ceiling on total MLX process memory. When set, MLX raises before any
    # allocation that would exceed this limit, protecting system stability.
    # Enforced via mlx.core.set_memory_limit(bytes) before model weights load.
    # None = no explicit cap (MLX default — limited only by system RAM).
    max_memory_gb: float | None = None

    # Limit the MLX buffer cache (freed buffers retained for reuse). A smaller
    # cache reduces peak RAM at the cost of more frequent re-allocations.
    # Enforced via mlx.core.set_cache_limit(bytes). None = MLX default.
    mlx_cache_limit_gb: float | None = None

    # Low-memory mode: releases cached model weights and calls clear_cache()
    # after each generation, trading generation-to-generation latency for a
    # smaller memory footprint. Also applies a conservative 2 GB cache limit
    # automatically when mlx_cache_limit_gb is unset.
    low_ram: bool = False

    # Process-level RSS backstop (hard, OS-level memory cap).  The MLX soft
    # limit (max_memory_gb) may allow brief overruns via swap; this watchdog
    # polls real RSS via psutil and calls os._exit(137) if exceeded.
    # When None AND max_memory_gb is set, the backstop is auto-derived at
    # max_memory_gb * _RSS_HEADROOM_FACTOR (see _maybe_start_rss_watchdog).
    # Override via XGEN_MAX_RSS_GB env var.
    max_rss_gb: float | None = None

    # --- Video (mflux keyframe backend) ------------------------------------ #
    video_fps: int = 12
    video_num_frames: int = 16

    # --- HuggingFace cache & auth ------------------------------------------ #
    # Shared with mgen so no re-downloads are needed. The HF token stored under
    # this directory is also reused automatically (HF_HOME covers both the model
    # cache and ~/.cache/huggingface/token).
    # Default: $HF_HOME when set, else ~/.cache/huggingface.
    # Override via XGEN_HF_HOME env var or a .env file.
    hf_home: Path = Field(default_factory=_default_hf_home)

    # --- Video (Wan2.7 / mlx-video backend) -------------------------------- #
    # Phantom-Wan-1.3B (mlx-community) converted to MLX safetensors format.
    # Contains: t5_encoder.safetensors (11.4 GB), transformer-bf16.safetensors
    # (2.8 GB, symlinked as model.safetensors), vae-decoder.safetensors (155 MB,
    # symlinked as vae.safetensors).  This is the Wan2.1-T2V-1.3B architecture
    # fine-tuned by ByteDance Phantom, compatible with mlx-video wan_2 substrate.
    # Default: <hf_home>/wan-t2v-1.3b.
    # Override via XGEN_WAN_MODEL_DIR env var; see DEVELOPER.md and docs/video.md.
    wan_model_dir: Path = Field(default_factory=lambda data: data["hf_home"] / "wan-t2v-1.3b")
    # Wan2.1-I2V-14B model directory for image-to-video (I2V) generation.
    # Used when --backend wan is combined with --image; the T2V model (wan_model_dir)
    # has no VAE encoder and crashes when given an input image.  I2V generation
    # requires this separate model that includes both encoder and decoder paths.
    # Default: <hf_home>/wan-i2v-14b.
    # Override via XGEN_WAN_I2V_MODEL_DIR env var; see docs/video.md.
    wan_i2v_model_dir: Path = Field(default_factory=lambda data: data["hf_home"] / "wan-i2v-14b")
    # Reference venv with mlx-video installed (Python 3.12.13).
    # Default: <project>/.venv-wan/bin/python (created by `xflux setup-wan`) —
    # separate from xgen's Python 3.13 venv because mlx-video's librosa/numba
    # deps require ≤3.12.
    # Override via XGEN_WAN_PYTHON_VENV env var.
    wan_python_venv: str = Field(default_factory=_default_wan_python)

    # --- REST API server settings ------------------------------------------ #
    # Bind host for `xgen serve`. Defaults to loopback so the server is not
    # exposed on the network unless the user explicitly opts in.
    # Override via XGEN_API_HOST env var.
    api_host: str = "127.0.0.1"
    # Bind port for `xgen serve`. Override via XGEN_API_PORT env var.
    api_port: int = 8000
    # Maximum number of jobs (across all states) retained in the in-memory job
    # store before the oldest completed jobs are evicted. Bounds memory growth
    # in long-running server sessions. Override via XGEN_API_JOB_HISTORY.
    api_job_history: int = 100
    # Whether `xflux serve` also mounts the Lightbox UI at `/`.
    # When True (default), a GET / returns the SPA and /api/* routes serve the
    # image browser rooted at api_lightbox_root (or output_dir when None).
    # Set XGEN_API_SERVE_LIGHTBOX=0 or pass --no-lightbox to disable.
    # Override via XGEN_API_SERVE_LIGHTBOX env var.
    api_serve_lightbox: bool = True
    # Override the browse root for the lightbox when mounted inside `xflux serve`.
    # When None the server uses output_dir so generated images are immediately
    # browseable at http://host:port/ without additional configuration.
    # Override via XGEN_API_LIGHTBOX_ROOT env var.
    api_lightbox_root: Path | None = None
    # Whether POST /v1/develop accepts a trusted, server-readable absolute
    # path (spec.source_path / spec.remove_mask) instead of requiring a
    # multipart file upload for every input. Defaults to False (upload-only)
    # so a public-facing server never exposes arbitrary local-filesystem reads
    # to API clients; enable only when the API is trusted/internal (e.g. the
    # caller and server share a filesystem).
    # Override via XGEN_API_ALLOW_LOCAL_PATHS env var.
    api_allow_local_paths: bool = False
    # Maximum accepted size (in MiB) for a POST /v1/develop multipart file
    # upload. Enforced both from the Content-Length header (fast rejection
    # before reading the body) and during the actual read (so a missing or
    # understated Content-Length cannot bypass the cap). Bounds worst-case
    # memory/disk usage from a single request. Override via
    # XGEN_API_MAX_UPLOAD_MB env var.
    api_max_upload_mb: int = 512

    # --- Lightbox server settings ------------------------------------------ #
    # Browse root for `xgen lightbox`. All image files served are resolved
    # relative to this directory; paths outside it are rejected (403).
    # Default: output_dir. Override via XGEN_LIGHTBOX_ROOT env var.
    lightbox_root: Path = Field(default_factory=lambda data: data["output_dir"])
    # Bind host for `xgen lightbox`. Defaults to 0.0.0.0 so it is reachable
    # from other devices on your network (for example over a VPN) without
    # extra flags.
    # Override via XGEN_LIGHTBOX_HOST env var.
    lightbox_host: str = "0.0.0.0"
    # Bind port for `xgen lightbox`. Override via XGEN_LIGHTBOX_PORT env var.
    lightbox_port: int = 8080

    # --- LoRA defaults (optional) ------------------------------------------ #
    default_lora_paths: list[str] = Field(default_factory=list)
    default_lora_scales: list[float] = Field(default_factory=list)

    # --- Render lock (machine-global single-render guard) --------------------- #
    # Path to the advisory flock file. Machine-global on purpose — one lock file
    # for ALL xgen renders on this machine, regardless of CWD or project.
    # Override via XGEN_RENDER_LOCK_PATH env var.
    render_lock_path: Path = Path.home() / ".xgen" / "render.lock"
    # Set XGEN_RENDER_LOCK_ENABLED=false to bypass the render lock entirely
    # (safety valve; default is ENABLED). Useful when running under a supervisor
    # that already serialises renders, or in automated test environments.
    render_lock_enabled: bool = True

    # --- Anatomy/quality guard -------------------------------------------- #
    # When True (default), the guard activates Layer 1 (anatomy negative
    # prompts for guidance models) and Layer 2 (detector + auto-retry).
    # Disable via XGEN_ANATOMY_GUARD=false or --no-anatomy-guard.
    anatomy_guard: bool = True
    # Maximum number of additional generation attempts when a defect is detected.
    # Total attempts = 1 (initial) + anatomy_retries.
    anatomy_retries: int = 3
    # Detector backend to use for Layer 2. Currently only "ollama" is supported.
    # Setting this to any other value disables Layer 2 (graceful no-op).
    anatomy_detector: str = "ollama"
    # Vision-language model name to use with the Ollama detector backend.
    # "moondream" (~829 MB) is the default — pull once with: ollama pull moondream
    anatomy_detector_model: str = "moondream"
    # Socket timeout (seconds) for each HTTP call to the Ollama detector backend.
    # Bounds the worst-case wait when the backend is down or hung so the anatomy
    # guard fast-fails to its graceful skip instead of stalling every generation
    # (issue #112): a ~110 s generation plus a slow-failing probe otherwise pushes
    # a single call past common 120 s automation timeouts. The default (5 s) is a
    # deliberate trade-off — a healthy, warm moondream answers well within it;
    # raise this if your backend has slow cold starts.
    # Override via XGEN_ANATOMY_DETECTOR_TIMEOUT env var.
    anatomy_detector_timeout: float = 5.0
    # Extra negative-prompt tokens appended in addition to the built-in
    # ANATOMY_NEGATIVE_PROMPTS constant.  Extend via XGEN_ANATOMY_NEGATIVES_EXTRA
    # as a JSON array, e.g. XGEN_ANATOMY_NEGATIVES_EXTRA='["bad eyes"]'.
    anatomy_negatives_extra: list[str] = Field(default_factory=list)

    # --- RAW develop & retouch ---------------------------------------------- #
    # Output container format for `xgen develop`. "png" (8-bit, lossless),
    # "tiff16" (16-bit, lossless, for further editing), or "jpeg" (lossy, small).
    # Override via XGEN_DEVELOP_DEFAULT_FORMAT env var.
    develop_default_format: Literal["png", "tiff16", "jpeg"] = "png"
    # JPEG quality (0-100) used when develop_default_format == "jpeg".
    # Override via XGEN_DEVELOP_JPEG_QUALITY env var.
    develop_jpeg_quality: int = 95
    # Default unsharp-mask amount applied by the develop pipeline (1.0 = mild).
    # Override via XGEN_DEVELOP_SHARPEN_AMOUNT env var.
    develop_sharpen_amount: float = 1.0
    # Default dark-channel-prior dehaze strength (0.0 = off, 1.0 = maximum).
    # Override via XGEN_DEVELOP_DEHAZE_STRENGTH env var.
    develop_dehaze_strength: float = 0.0
    # Scratch directory for intermediate develop rasters (decoded RAW buffers,
    # working TIFFs). None resolves to a dedicated sub-directory under the
    # system temp directory at call time via get_develop_scratch_dir() — kept
    # lazy so tests can monkeypatch tempfile.gettempdir() without touching the
    # real filesystem at import time. Override via XGEN_DEVELOP_SCRATCH_DIR env var.
    develop_scratch_dir: Path | None = None

    # --- Infographic (OpenRouter-backed content generation) ----------------- #
    # OpenRouter API key for the `xflux infographic` feature — an optional
    # network provider (content generation only; all rendering stays local). Loaded from the OPENROUTER_API_KEY env var
    # OR XGEN_OPENROUTER_API_KEY (AliasChoices below), and from a git-ignored
    # project-root .env.local (see settings_customise_sources). None (default)
    # means the feature is unconfigured — the client raises a clear, actionable
    # error telling the user to set OPENROUTER_API_KEY in .env.local. The key is
    # NEVER logged and never written to any tracked file.
    openrouter_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "XGEN_OPENROUTER_API_KEY"),
    )
    # OpenRouter model slug used to generate infographic content. Swappable so
    # the LLM can be changed without code edits. Override via
    # XGEN_INFOGRAPHIC_MODEL env var (e.g. "openai/gpt-4o", "google/gemini-2.5-pro").
    infographic_model: str = "anthropic/claude-sonnet-4.5"
    # OpenRouter VISION model slug used by `video extend` to caption a video's
    # last frame into the I2V continuation prompt. MUST be vision-capable (it
    # is sent an image content block) — kept separate from infographic_model,
    # which a user may have pointed at a text-only slug. Override via
    # XGEN_VIDEO_EXTEND_VISION_MODEL (e.g. "openai/gpt-4o", "google/gemini-2.5-pro").
    video_extend_vision_model: str = "anthropic/claude-sonnet-4.5"

    # --- Lemonade (LOCAL vision model for photo tagging) -------------------- #
    # `xflux tag` sends a downscaled in-memory copy of each photo to a Lemonade
    # server's OpenAI-compatible /chat/completions endpoint at this URL (default:
    # this host); no API key. #2: the host must be loopback, private-network,
    # link-local, localhost/*.localhost or *.local unless lemonade_allow_remote
    # is set; DNS is not resolved for the check. See docs/vision.md.
    # Override via XGEN_LEMONADE_BASE_URL.
    lemonade_base_url: str = "http://localhost:13305/api/v1"
    # Opt in to sending photos to any other host (a public IP or another
    # hostname). Off by default. Override via XGEN_LEMONADE_ALLOW_REMOTE=1 or
    # `xflux tag --allow-remote`.
    lemonade_allow_remote: bool = False
    # Vision-language model name as Lemonade lists it. Override via XGEN_LEMONADE_MODEL.
    lemonade_model: str = "Qwen3-VL-4B-Instruct-GGUF"
    # Per-request timeout (seconds). Explicit and finite: a hung server fails the
    # image instead of stalling the batch. Generous because a cold model load
    # happens on the first request. Override via XGEN_LEMONADE_TIMEOUT_S.
    lemonade_timeout_s: float = Field(default=180.0, gt=0)
    # Long edge (px) of the in-memory copy sent to the model. The original file is
    # never modified. Override via XGEN_LEMONADE_MAX_EDGE.
    lemonade_max_edge: int = Field(default=1024, ge=64)
    # Maximum number of tags kept per image after normalisation.
    # Override via XGEN_LEMONADE_MAX_TAGS.
    lemonade_max_tags: int = Field(default=12, ge=1)

    # --- Fireworks.ai (cloud text-to-image provider) ------------------------ #
    # Fireworks API key for the cloud "Generate" provider — an optional
    # network provider (alongside OpenRouter, Together and AtlasCloud). Loaded from FIREWORKS_API_KEY or XGEN_FIREWORKS_API_KEY
    # (AliasChoices below) and from the git-ignored project-root .env.local
    # (see settings_customise_sources). None (default) means the Fireworks
    # provider is unconfigured — FireworksProvider raises a clear, actionable
    # error telling the user to set FIREWORKS_API_KEY in .env.local. The key is
    # NEVER logged and never written to any tracked file. Mirrors
    # openrouter_api_key exactly.
    fireworks_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("FIREWORKS_API_KEY", "XGEN_FIREWORKS_API_KEY"),
    )
    # Default Fireworks model slug for the cloud provider. One of the synchronous
    # FLUX workflow models (flux-1-schnell-fp8, flux-1-dev). Override via
    # XGEN_FIREWORKS_MODEL. The API request always uses the model named in the
    # request; this is only the fallback default surfaced to the UI.
    fireworks_model: str = Field(
        default="flux-1-schnell-fp8",
        validation_alias=AliasChoices(
            "XGEN_FIREWORKS_MODEL",
        ),
    )

    # --- Together AI (cloud text-to-image provider) ------------------------- #
    # Together API key for the cloud "Generate" provider — the verified-working
    # cloud path alongside (currently entitlement-blocked) Fireworks. Loaded from
    # TOGETHER_API_KEY or XGEN_TOGETHER_API_KEY (AliasChoices below) and from the
    # git-ignored project-root .env.local (see settings_customise_sources). None
    # (default) means the Together provider is unconfigured — TogetherProvider
    # raises a clear, actionable error telling the user to set TOGETHER_API_KEY in
    # .env.local. The key is NEVER logged and never written to any tracked file.
    # Mirrors fireworks_api_key / openrouter_api_key exactly.
    together_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("TOGETHER_API_KEY", "XGEN_TOGETHER_API_KEY"),
    )
    # Default Together model slug for the cloud provider. One of the synchronous
    # FLUX image models (black-forest-labs/FLUX.1-schnell, .../FLUX.1-dev).
    # Override via XGEN_TOGETHER_MODEL. The API request always uses the model
    # named in the request; this is only the fallback default surfaced to the UI.
    together_model: str = Field(
        default="black-forest-labs/FLUX.1-schnell",
        validation_alias=AliasChoices(
            "XGEN_TOGETHER_MODEL",
        ),
    )

    # --- AtlasCloud (cloud text-to-image provider) -------------------------- #
    # AtlasCloud API key for the cloud "Generate" provider — a third verified
    # cloud path alongside Together (and entitlement-blocked Fireworks). Loaded
    # from ATLASCLOUD_API_KEY or XGEN_ATLASCLOUD_API_KEY (AliasChoices below) and
    # from the git-ignored project-root .env.local (see
    # settings_customise_sources). The credential is an `apikey-…` token used
    # as a raw Bearer. None (default) means the AtlasCloud provider is
    # unconfigured — AtlasCloudProvider raises a clear, actionable error telling
    # the user to set ATLASCLOUD_API_KEY in .env.local. The key is NEVER logged
    # and never written to any tracked file. Mirrors together_api_key exactly.
    atlascloud_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ATLASCLOUD_API_KEY", "XGEN_ATLASCLOUD_API_KEY"),
    )
    # Default AtlasCloud model slug for the cloud provider. One of the
    # synchronous FLUX image models (black-forest-labs/flux-schnell,
    # .../flux-dev). Override via XGEN_ATLASCLOUD_MODEL. The API request always
    # uses the model named in the request; this is only the fallback default
    # surfaced to the UI.
    atlascloud_model: str = Field(
        default="black-forest-labs/flux-schnell",
        validation_alias=AliasChoices(
            "XGEN_ATLASCLOUD_MODEL",
        ),
    )
    # Provider-side content-moderation toggle, consumed by image-provider
    # adapters (see xgen.providers). DEFAULT DISABLED per user directive —
    # controls PROVIDER-SIDE safety filters only (e.g. Fireworks' documented
    # safety_check flag); it does NOT and cannot exempt the caller from the
    # provider's Terms of Service, which the provider still enforces
    # independently. Override via XGEN_DISABLE_MODERATION.
    disable_moderation: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "XGEN_DISABLE_MODERATION",
        ),
    )

    def get_develop_scratch_dir(self) -> Path:
        """Return the resolved scratch directory for RAW develop intermediates.

        Why: Intermediate rasters (decoded RAW buffers, working TIFFs) need
             somewhere to live without polluting output_dir. Resolving lazily
             (rather than baking a default into the field) lets tests override
             the system temp directory without monkeypatching AppConfig itself.
        What: Returns develop_scratch_dir when explicitly configured, otherwise
              ``Path(tempfile.gettempdir()) / "xgen-develop"``.
        Test: With develop_scratch_dir=None, assert result ==
              Path(tempfile.gettempdir()) / "xgen-develop".
              With develop_scratch_dir=Path("/tmp/custom"), assert result ==
              Path("/tmp/custom").
        """
        if self.develop_scratch_dir is not None:
            return self.develop_scratch_dir
        return Path(tempfile.gettempdir()) / "xgen-develop"

    # --- Persisted performance settings (xgen.settings_store) --------------- #
    # Path to the keep_warm/idle_ttl_seconds/debug_logs settings.json file used
    # by `xgen serve` (see xgen.settings_store.SettingsStore, wired in by
    # xgen.api.app.create_app). None resolves lazily to
    # xgen.paths._xflux_support_dir() / "settings.json" — kept as a config
    # field (mirroring develop_scratch_dir's exact pattern) so tests can
    # isolate settings.json under a tmp_path without ever touching the real
    # ~/Library/Application Support/xflux directory. Override via
    # XGEN_SETTINGS_PATH env var.
    settings_path: Path | None = None

    def get_settings_path(self) -> Path:
        """Return the resolved settings.json path for xgen.settings_store.SettingsStore.

        Why: Resolving lazily (rather than baking xgen.paths' default into the
             field) lets tests inject an isolated tmp_path file without
             monkeypatching Path.home() or XGEN_SUPPORT_DIR.
        What: Returns settings_path when explicitly configured, otherwise
              xgen.paths._xflux_support_dir() / "settings.json".
        Test: With settings_path=None, result ==
              _xflux_support_dir() / "settings.json". With
              settings_path=Path("/tmp/custom.json"), result ==
              Path("/tmp/custom.json").
        """
        if self.settings_path is not None:
            return self.settings_path
        from xgen.paths import _xflux_support_dir  # noqa: PLC0415 - avoids a module cycle

        return _xflux_support_dir() / "settings.json"

    def _resolve_output_base(self) -> Path:
        """Return the effective output root: persisted output_root or output_dir.

        Why: The Settings page lets the user pick/create a persistent output
             root (xgen.settings_store.Settings.output_root) that must override
             both the output_dir default and XGEN_OUTPUT_DIR — for the server
             (image /v1/generate, develop, style, infographic, cloud providers)
             AND the CLI (each invocation is a fresh process that reads the
             store at import time, so consulting it here propagates the override
             everywhere with one change).
        What: Reads output_root off a throwaway SettingsStore bound to
              get_settings_path() (mirrors develop/pipeline.py + get_settings_path
              itself). Returns Path(output_root) when set and non-empty, else
              self.output_dir. Never crashes on a missing/corrupt settings.json
              — SettingsStore falls back to defaults (output_root=None).
        Test: With a settings.json whose output_root points at a tmp dir, the
              result is that dir; with output_root unset (or no file), the
              result is self.output_dir. With the private vault unlocked, the
              result is the vault mount root (overriding both). See
              tests/test_config.py.
        """
        # Private vault redirect wins over every other root: while a vault is
        # unlocked in this process ALL writes (and the Lightbox browse root)
        # land inside the encrypted volume. Lazy import avoids a vault<->config
        # import cycle and keeps this offline-safe.
        from xgen import vault  # noqa: PLC0415 - avoids a module cycle

        if vault.is_unlocked():
            active = vault.active_root()
            if active is not None:
                return active

        from xgen.settings_store import SettingsStore  # noqa: PLC0415 - avoids a module cycle

        output_root = SettingsStore(path=self.get_settings_path()).get().output_root
        if output_root:
            return Path(output_root)
        return self.output_dir

    def get_output_dir(self, sub: str = "images") -> Path:
        """Return the resolved output sub-directory, optionally nested by date.

        Why: Keeps outputs organised by day automatically so large batches don't
             accumulate in a flat directory. Honours a persisted output_root
             override (see _resolve_output_base) over the output_dir default.
        What: Returns <base> / YYYY-MM-DD / sub when organize_by_date is True,
              or <base> / sub otherwise, where <base> is the persisted
              output_root when set, else output_dir.
        Test: Freeze today's date to 2026-06-26; assert result ends with
              "2026-06-26/images" when organize_by_date=True. With a persisted
              output_root set, the result roots under it (not output_dir).
        """
        base = self._resolve_output_base()
        if self.organize_by_date:
            base = base / date.today().isoformat()
        return base / sub


#: Conservative cache limit applied in low_ram mode when mlx_cache_limit_gb is unset.
_LOW_RAM_CACHE_GB: float = 2.0

#: Bytes per GB.
_GB: int = 1024**3

#: RSS headroom multiplier: RSS backstop = max_memory_gb * _RSS_HEADROOM_FACTOR.
#: 10 % headroom accounts for Python runtime, standard-library, and mflux
#: non-tensor allocations that sit above the MLX heap.  Multiplicative scaling
#: is correct across different machine sizes (8 GB → 8.8 GB, 24 GB → 26.4 GB)
#: whereas a flat +2 GB addend would be relatively too large for a 4 GB cap
#: and too small for a 48 GB configuration.
_RSS_HEADROOM_FACTOR: float = 1.1

#: Process-level flag — limits applied at most once per process lifetime.
_mlx_configured: bool = False

#: Module-level MemoryGuard singleton (None until started).
_rss_watchdog: MemoryGuard | None = None


def apply_memory_limits(config: AppConfig) -> None:
    """Set MLX memory, cache, and wired limits from config (no-op when unset).

    Why: MLX enforces the memory cap before each allocation, providing a hard
         ceiling on total process memory — the only mechanism to prevent the
         app from consuming all system RAM on Apple Silicon.
    What: Converts GB values to bytes (GB * 1024**3) and calls the MLX setters
          via the shim (which no-ops gracefully when MLX is absent):
          - max_memory_gb  → set_memory_limit(bytes)
          - mlx_cache_limit_gb → set_cache_limit(bytes)
          When low_ram=True and mlx_cache_limit_gb is None, applies a
          conservative _LOW_RAM_CACHE_GB cache limit automatically.
          Omits a setter entirely when the corresponding config value is None.
    Test: Mock _mlx_shim; set max_memory_gb=8; assert set_memory_limit(8*1024**3).
          Set max_memory_gb=None; assert set_memory_limit NOT called.
          Set low_ram=True, mlx_cache_limit_gb=None; assert set_cache_limit(2*1024**3).
    """
    if config.max_memory_gb is not None:
        _mlx_shim.set_memory_limit(int(config.max_memory_gb * _GB))

    if config.mlx_cache_limit_gb is not None:
        _mlx_shim.set_cache_limit(int(config.mlx_cache_limit_gb * _GB))
    elif config.low_ram:
        _mlx_shim.set_cache_limit(int(_LOW_RAM_CACHE_GB * _GB))


def _maybe_start_rss_watchdog(config: AppConfig) -> None:
    """Start the RSS watchdog if a memory limit is configured (idempotent).

    Why: The watchdog must start before model weights load so it is running
         during the most memory-intensive phase of generation.  Starting it
         here, inside _ensure_mlx_configured, guarantees that ordering.
    What: Computes the RSS limit in bytes from config.max_rss_gb.  When
          max_rss_gb is None but max_memory_gb is set, derives the limit as
          max_memory_gb * _RSS_HEADROOM_FACTOR (so the two limits work together:
          MLX soft cap fires first; RSS backstop catches any overrun).
          If neither limit is configured, returns without starting a watchdog.
          If _rss_watchdog is already set (non-None), returns immediately —
          the process-level module variable ensures only one guard runs.
    Test: With max_memory_gb=None and max_rss_gb=None: assert _rss_watchdog is
          None after call.  With max_memory_gb=16, max_rss_gb=None: assert
          MemoryGuard was constructed with limit_bytes == int(16 * 1.1 * GB).
    """
    global _rss_watchdog

    if _rss_watchdog is not None:
        return  # already running — idempotent

    rss_limit_gb: float | None = config.max_rss_gb
    if rss_limit_gb is None and config.max_memory_gb is not None:
        # Derive RSS backstop from MLX soft limit plus headroom.
        # See _RSS_HEADROOM_FACTOR docstring for the choice of multiplier.
        rss_limit_gb = config.max_memory_gb * _RSS_HEADROOM_FACTOR

    if rss_limit_gb is None:
        return  # no memory limit configured — watchdog not needed

    from xgen.memory_guard import MemoryGuard  # noqa: PLC0415

    _rss_watchdog = MemoryGuard(limit_bytes=int(rss_limit_gb * _GB))
    _rss_watchdog.start()


def _ensure_mlx_configured(config: AppConfig) -> None:
    """Apply MLX memory limits and start the RSS watchdog (idempotent, once per process).

    Why: Both the RSS watchdog and MLX limits must be active before model weights
         load but only configured once — repeated calls would unnecessarily
         reconfigure MLX and could reset counters. Process-level idempotency is
         the right scope because MLX limits are process-global.
    What: Checks the module-level _mlx_configured flag.  On first call:
          1. Starts the RSS watchdog via _maybe_start_rss_watchdog (hard backstop).
          2. Applies MLX soft limits via apply_memory_limits.
          3. Sets _mlx_configured = True.
          All subsequent calls are immediate no-ops.
    Test: Reset _mlx_configured to False; call _ensure_mlx_configured(config)
          twice with mocked apply_memory_limits; assert call_count == 1.
    """
    global _mlx_configured
    if not _mlx_configured:
        _maybe_start_rss_watchdog(config)  # hard backstop — start BEFORE weights load
        apply_memory_limits(config)
        _mlx_configured = True


def _reset_mlx_configured_for_testing() -> None:
    """Reset the idempotency flag so tests can re-exercise _ensure_mlx_configured.

    Why: Tests need to verify first-call vs subsequent-call behaviour; the
         process-level flag must be resettable within a test session.
    What: Sets _mlx_configured = False. NOT for use in production code.
    Test: Call _ensure_mlx_configured twice; reset; call again; assert the
          mock was called exactly twice in total (once per reset cycle).
    """
    global _mlx_configured
    _mlx_configured = False


def _reset_rss_watchdog_for_testing() -> None:
    """Stop, join, and clear the module-level RSS watchdog so tests start clean.

    Why: Stopping without joining can leave the background psutil thread alive
         into the next test. On macOS Apple Silicon, a live psutil thread during
         a fresh mlx.core Metal initialisation triggers SIGABRT (signal 6 /
         exit 134). Joining (up to 2 s) ensures the thread is truly dead before
         the next test begins. NOT for use in production code.
    What: Calls _rss_watchdog.stop() if a guard is running, then joins its
          background thread (blocking up to 2 s), then sets the module-level
          _rss_watchdog to None.
    Test: Call _maybe_start_rss_watchdog(cfg_with_limit); assert _rss_watchdog
          is not None; reset; assert _rss_watchdog is None and the thread is
          no longer alive.
    """
    global _rss_watchdog
    if _rss_watchdog is not None:
        _rss_watchdog.stop()
        if _rss_watchdog._thread is not None:
            _rss_watchdog._thread.join(timeout=2.0)
    _rss_watchdog = None


def apply_model_env(config: AppConfig) -> None:
    """Export HF_HOME from config into the process environment.

    Why: Ensures model resolution is deterministic and independent of the ambient
         shell — both xgen and any subprocess (e.g. mlx-video) see the same HF
         cache directory and authentication token as mgen does.
    What: Sets os.environ["HF_HOME"] to str(config.hf_home) when the environment
          variable does not already have that exact value. Calling this function
          multiple times with the same config is a safe no-op (idempotent).
    Test: Start with a clean env (monkeypatch.delenv("HF_HOME")); call
          apply_model_env(cfg); assert os.environ["HF_HOME"] == str(cfg.hf_home).
          Call it a second time; assert the value is unchanged (idempotency).
    """
    target = str(config.hf_home)
    if os.environ.get("HF_HOME") != target:
        os.environ["HF_HOME"] = target
