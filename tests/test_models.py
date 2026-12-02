"""Unit tests for Pydantic model validation and defaults.

No generators are instantiated here — pure data-layer tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from xgen.models import GenerationRequest, ImageResult, VideoResult

# ---------------------------------------------------------------------------
# GenerationRequest
# ---------------------------------------------------------------------------


def test_generation_request_defaults() -> None:
    """GenerationRequest populates all expected defaults.

    Why: Confirms the model contract so CLI option defaults remain in sync.
    What: Instantiates with prompt only; asserts all major field defaults.
    Test: Multiple equality assertions.
    """
    req = GenerationRequest(prompt="a valid prompt")
    assert req.steps == 30
    assert req.guidance == 3.5
    assert req.width == 1152
    assert req.height == 1536
    assert req.model == "dev"
    assert req.quantize == 8
    assert req.seed is None
    assert req.lora_paths == []
    assert req.lora_scales == []
    assert req.metadata is True
    assert req.image_path is None


def test_generation_request_short_prompt_rejected() -> None:
    """Prompt shorter than 3 characters raises ValidationError.

    Why: Ensures the min_length constraint is enforced at the Pydantic boundary.
    What: Attempts to create GenerationRequest(prompt="ab"); expects ValidationError.
    Test: pytest.raises(ValidationError).
    """
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="ab")


def test_generation_request_negative_seed_rejected() -> None:
    """Negative seed raises ValidationError (ge=0 constraint).

    Why: Negative seeds are invalid for MLX/numpy RNG.
    What: Attempts seed=-1; expects ValidationError.
    Test: pytest.raises(ValidationError).
    """
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid prompt", seed=-1)


def test_generation_request_zero_seed_accepted() -> None:
    """Seed of 0 is valid (boundary case for ge=0).

    Why: 0 is a common reproducibility seed; must not be rejected.
    What: Creates GenerationRequest with seed=0; asserts seed == 0.
    Test: assert req.seed == 0.
    """
    req = GenerationRequest(prompt="valid prompt", seed=0)
    assert req.seed == 0


def test_generation_request_model_copy_update() -> None:
    """model_copy(update={}) returns a new instance with updated fields.

    Why: Video generator relies on model_copy to create per-frame requests.
    What: Copies a request, updates the prompt; asserts original is unchanged.
    Test: original.prompt != copy.prompt; copy.steps == original.steps.
    """
    original = GenerationRequest(prompt="original prompt", steps=20)
    copy = original.model_copy(update={"prompt": "updated prompt"}, deep=True)
    assert copy.prompt == "updated prompt"
    assert original.prompt == "original prompt"
    assert copy.steps == 20


# ---------------------------------------------------------------------------
# ImageResult
# ---------------------------------------------------------------------------


def test_image_result_generated_at_is_utc() -> None:
    """ImageResult.generated_at is timezone-aware UTC.

    Why: UTC timestamps prevent confusion when images are shared across timezones.
    What: Creates an ImageResult; asserts generated_at has a timezone.
    Test: assert result.generated_at.tzinfo is not None.
    """
    result = ImageResult(
        path=Path("out.png"),
        prompt="test",
        seed=42,
        model="dev",
        steps=30,
        guidance=3.5,
        width=1152,
        height=1536,
    )
    assert result.generated_at.tzinfo is not None


# ---------------------------------------------------------------------------
# VideoResult
# ---------------------------------------------------------------------------


def test_video_result_defaults() -> None:
    """VideoResult defaults to fps=12 and empty frame_paths.

    Why: Default fps matches the mflux keyframe backend default.
    What: Creates a minimal VideoResult; asserts fps == 12 and frame_paths == [].
    Test: equality assertions.
    """
    result = VideoResult(path=Path("out.mp4"), prompt="test", num_frames=16)
    assert result.fps == 12
    assert result.frame_paths == []
    assert result.num_frames == 16


def test_video_result_generated_at_is_utc() -> None:
    """VideoResult.generated_at is timezone-aware UTC.

    Why: Mirrors ImageResult requirement; consistent across result types.
    What: Creates a VideoResult; asserts generated_at.tzinfo is not None.
    Test: assert result.generated_at.tzinfo is not None.
    """
    result = VideoResult(path=Path("out.mp4"), prompt="test", num_frames=16)
    assert result.generated_at.tzinfo is not None
