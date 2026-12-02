"""Typed data models for generation requests and results.

Why: Centralises all request/result schemas in one place so generators and the
     CLI share a single source of truth and mypy can enforce contracts end-to-end.
What: Pydantic v2 models for GenerationRequest (input), ImageResult and VideoResult
      (outputs). No business logic — pure data containers.
Test: Instantiate each model with valid and invalid data; assert ValidationError on
      bad fields (e.g. prompt shorter than 3 chars, negative seed, image_strength
      outside 0.0–1.0).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from xgen.controls import GenerationControls


class GenerationRequest(BaseModel):
    """Unified input for image or video generation.

    Why: A single request type lets generators share validation logic and the CLI
         construct one object regardless of generation mode.
    What: Holds all knobs — prompt, model, dimensions, quantisation, LoRA paths,
          output destination, and an optional source image for I2V.
    Test: Assert prompt="ab" raises ValidationError; assert seed=-1 raises
          ValidationError; assert default output_dir is Path("outputs").
    """

    prompt: str = Field(..., min_length=3, description="Text prompt for generation")
    negative_prompt: str | None = None
    seed: int | None = Field(None, ge=0, description="RNG seed; None = random")
    width: int = 1152
    height: int = 1536
    steps: int = 30
    guidance: float = 3.5
    model: str = "dev"
    quantize: int | None = 8
    lora_paths: list[str] = Field(default_factory=list)
    lora_scales: list[float] = Field(default_factory=list)
    output_dir: Path = Path("outputs")
    metadata: bool = True
    image_path: str | None = None  # source image for I2V (Wan) or img2img (t2i)
    # Img2img denoising strength (0.0 = pure t2i, 1.0 = full re-render from noise).
    # When set together with image_path on a t2i model, the generator performs
    # img2img partial denoising via the mflux image_strength kwarg.
    image_strength: float | None = None
    # When True, bypass per-model prompt formatting and send the prompt verbatim.
    # Equivalent to the CLI --raw-prompt / --no-format flag.
    raw_prompt: bool = False
    # Redux style-reference images (one or more paths).  When set the generator
    # routes to Flux1Redux (dev-redux model config) instead of Flux1 (dev).
    # Each path is passed to mflux as redux_image_paths.
    style_ref_images: list[str] | None = None
    # Per-image Redux embedding strength (0.0–1.0; 1.0 = full style influence,
    # 0.0 = ignore the reference). Mapped to mflux redux_image_strengths.
    # None → mflux defaults to 1.0 for every reference image.
    redux_strength: float | None = None
    # Inpainting mask image path for FLUX Fill (Flux1Fill, mflux 0.18.0).
    # When set together with image_path on a supports_fill model, routes to
    # FillImageGenerator.  Passed as masked_image_path to Flux1Fill.generate_image().
    # Mask convention: white pixels (1.0) are regenerated; black pixels are preserved.
    # None = no fill (pure t2i / img2img / edit mode).
    mask_path: str | None = None
    # ControlNet conditioning image path (Canny edge or upscaler source).
    # When set together with a supports_controlnet model, routes to
    # ControlnetImageGenerator.  Passed as controlnet_image_path to
    # Flux1Controlnet.generate_image().  None = pure t2i (no ControlNet).
    control_image: str | None = None
    # ControlNet edge/upscale conditioning strength (0.0–1.0).
    # 1.0 = fully follow the control image edges; 0.0 = ignore.
    # None → mflux defaults to 1.0.  Validated to [0.0, 1.0] when provided.
    controlnet_strength: float | None = None
    # Structured visual-style controls (camera, lighting, illustration).
    # When set and non-empty, assemble_controls_fragment() merges these into
    # the prompt BEFORE any per-model formatting (e.g. ideogram JSON wrapping).
    # None = no structured controls (free-text prompt used as-is).
    controls: GenerationControls | None = None
    # Which image-generation provider produced (or should produce) this request.
    # "local" = MLX/mflux on-device (the default and only path the CLI uses);
    # "fireworks" = the Fireworks.ai cloud text-to-image provider; "together" =
    # the Together AI cloud text-to-image provider; "atlascloud" = the AtlasCloud
    # cloud text-to-image provider. Resolved at the generate seam (see
    # xgen.providers.registry); round-trips through the MLX path harmlessly (the
    # local generators ignore it).
    provider: Literal["local", "fireworks", "together", "atlascloud"] = "local"

    @field_validator("image_strength")
    @classmethod
    def _validate_image_strength(cls, v: float | None) -> float | None:
        """Validate image_strength is in [0.0, 1.0] when provided.

        Why: Prevents invalid denoising-strength values from reaching mflux at
             generation time, where they would raise cryptic runtime errors deep
             inside the diffusion loop.
        What: Returns v unchanged when None; raises ValueError when v < 0 or v > 1.
        Test: Assert image_strength=0.5 is accepted; assert image_strength=-0.1
              and image_strength=1.1 each raise ValidationError.
        """
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"image_strength must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("redux_strength")
    @classmethod
    def _validate_redux_strength(cls, v: float | None) -> float | None:
        """Validate redux_strength is in [0.0, 1.0] when provided.

        Why: Prevents out-of-range values from reaching mflux, where they would
             produce silent embedding-scale anomalies rather than a clear error.
        What: Returns v unchanged when None; raises ValueError when v < 0 or v > 1.
        Test: Assert redux_strength=0.5 is accepted; assert redux_strength=-0.1
              and redux_strength=1.1 each raise ValidationError.
        """
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"redux_strength must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("controlnet_strength")
    @classmethod
    def _validate_controlnet_strength(cls, v: float | None) -> float | None:
        """Validate controlnet_strength is in [0.0, 1.0] when provided.

        Why: Prevents out-of-range values from reaching Flux1Controlnet.generate_image,
             where they would cause cryptic runtime errors inside the ControlNet forward
             pass rather than a clear pre-flight error.
        What: Returns v unchanged when None; raises ValueError when v < 0 or v > 1.
        Test: Assert controlnet_strength=0.5 is accepted; assert controlnet_strength=-0.1
              and controlnet_strength=1.1 each raise ValidationError.
        """
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"controlnet_strength must be between 0.0 and 1.0, got {v}")
        return v


class ImageResult(BaseModel):
    """Outcome of a successful image generation run.

    Why: Typed result lets callers read structured metadata without parsing
         filenames or re-opening the image.
    What: Carries the saved file path, generation parameters, UTC timestamp, and
          an optional anatomy guard outcome that records whether the guard ran,
          what verdict it reached, and how many retries were used.
    Test: Assert path is a Path instance; assert generated_at is timezone-aware.
          Assert anatomy_guard defaults to None.
    """

    path: Path
    prompt: str
    seed: int
    model: str
    steps: int
    guidance: float
    width: int
    height: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Anatomy guard outcome — None when the guard is disabled or not applicable.
    anatomy_guard: dict[str, Any] | None = None


class VideoResult(BaseModel):
    """Outcome of a successful video generation run.

    Why: Mirrors ImageResult but for video; carries frame list for post-processing.
    What: Carries video path, individual frame paths, FPS, frame count, and UTC
          timestamp.

    Contract for frame_paths vs num_frames:
      - Keyframe backend (SimpleFrameVideoGenerator): frame_paths contains one
        Path per generated image; num_frames == len(frame_paths).
      - Subprocess backend (WanVideoGenerator): frame_paths is always [] because
        the Wan process produces a single output MP4 — individual decoded frames
        are never materialised on disk.  num_frames reflects the count *requested*
        from the subprocess (not post-hoc verified from the output container).

    Test: For keyframe results, assert num_frames == len(frame_paths).
          For Wan results, assert frame_paths == [] and num_frames > 0.
    """

    path: Path
    frame_paths: list[Path] = Field(default_factory=list)
    prompt: str
    fps: int = 12
    num_frames: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
