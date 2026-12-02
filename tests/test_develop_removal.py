"""Unit tests for xgen.develop.removal — generative-removal bridge.

All tests are OFFLINE — `_dispatch_image` is monkeypatched so no mflux model
ever loads. A tiny synthetic PNG (via Pillow) stands in for a real source
image.

Coverage:
  1. apply_removal with mask_path -> dispatches "dev-fill" / mode="fill" with
     the fill_prompt (or the neutral default).
  2. apply_removal with instruction -> dispatches "dev-kontext" / mode="kontext"
     with prompt=instruction.
  2b. apply_img2img_enhance dispatches a plain t2i img2img GenerationRequest
     (model="dev" default, image_path + image_strength set, mode="plain"),
     sharing the same dimension-resolution/warning policy as apply_removal.
  3. apply_removal raises ValueError when neither or both are given.
  4. Hi-res policy: an oversized source is downscaled (largest edge capped at
     MAX_REMOVAL_EDGE, dimensions rounded to multiples of 16) and a warning is
     logged; a normal-sized source passes through unscaled.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.develop import removal
from xgen.develop.removal import MAX_REMOVAL_EDGE, apply_img2img_enhance, apply_removal
from xgen.models import GenerationRequest, ImageResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(path: Path, size: tuple[int, int]) -> Path:
    """Write a tiny synthetic RGB PNG of the given (width, height) to path."""
    width, height = size
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _fake_image_result(path: Path) -> ImageResult:
    return ImageResult(
        path=path,
        prompt="stub",
        seed=0,
        model="dev-fill",
        steps=1,
        guidance=1.0,
        width=64,
        height=64,
    )


# ---------------------------------------------------------------------------
# 1 & 2. Mode selection
# ---------------------------------------------------------------------------


class TestApplyRemovalModeSelection:
    """apply_removal routes to the correct model/mode based on mask vs instruction."""

    def test_mask_routes_to_fill(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A mask_path routes to model='dev-fill' and mode='fill'.

        Why: Mirrors the CLI's --mask -> Fill mode guard.
        What: Patches _dispatch_image; calls apply_removal with mask_path set;
              asserts the dispatched GenerationRequest.model=="dev-fill",
              mask_path forwarded, and mode=="fill".
        Test: assert captured["mode"] == "fill"; req.model == "dev-fill".
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        mask = _make_png(tmp_path / "mask.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            captured["mode"] = mode
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        result = apply_removal(
            source,
            mask_path=mask,
            instruction=None,
            fill_prompt=None,
            config=AppConfig(_env_file=None),
        )

        assert captured["mode"] == "fill"
        req = captured["req"]
        assert req.model == "dev-fill"
        assert req.image_path == str(source)
        assert req.mask_path == str(mask)
        assert req.prompt == "clean plausible background, seamless"
        assert isinstance(result, ImageResult)

    def test_mask_with_custom_fill_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A custom fill_prompt overrides the neutral default.

        Why: Callers (develop pipeline CLI) may want a specific fill prompt.
        What: Passes fill_prompt="a wooden dock"; asserts req.prompt matches.
        Test: assert captured["req"].prompt == "a wooden dock".
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        mask = _make_png(tmp_path / "mask.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_removal(
            source,
            mask_path=mask,
            instruction=None,
            fill_prompt="a wooden dock",
            config=AppConfig(_env_file=None),
        )

        assert captured["req"].prompt == "a wooden dock"

    def test_instruction_routes_to_kontext(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An instruction routes to model='dev-kontext' and mode='kontext'.

        Why: Mirrors the CLI's --image (no mask) -> Kontext mode guard.
        What: Patches _dispatch_image; calls apply_removal with instruction set;
              asserts model=="dev-kontext", prompt==instruction, mode=="kontext",
              and no mask_path is forwarded.
        Test: assert captured["mode"] == "kontext"; req.mask_path is None.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            captured["mode"] = mode
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_removal(
            source,
            mask_path=None,
            instruction="remove the power lines",
            fill_prompt=None,
            config=AppConfig(_env_file=None),
        )

        assert captured["mode"] == "kontext"
        req = captured["req"]
        assert req.model == "dev-kontext"
        assert req.prompt == "remove the power lines"
        assert req.mask_path is None
        assert req.image_path == str(source)

    def test_dispatch_is_called_exactly_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_removal invokes _dispatch_image exactly once per call.

        Why: Guards against accidental double-dispatch (double render-lock
             acquisition, double model load).
        What: Uses a MagicMock for _dispatch_image; asserts call_count == 1.
        Test: assert mock_dispatch.call_count == 1.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        mock_dispatch = MagicMock(return_value=_fake_image_result(tmp_path / "out.png"))
        monkeypatch.setattr(removal, "_dispatch_image", mock_dispatch)

        apply_removal(
            source,
            mask_path=None,
            instruction="remove the lamp post",
            fill_prompt=None,
            config=AppConfig(_env_file=None),
        )

        assert mock_dispatch.call_count == 1


# ---------------------------------------------------------------------------
# 2b. apply_img2img_enhance (plain t2i img2img bridge)
# ---------------------------------------------------------------------------


class TestApplyImg2imgEnhance:
    """apply_img2img_enhance dispatches a plain t2i img2img GenerationRequest."""

    def test_dispatches_plain_mode_with_image_path_and_strength(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """model="dev" (default), image_path, image_strength, and prompt all
        land on the dispatched GenerationRequest in "plain" mode.

        Why: ai_enhance's "aggressive" strength relies on mflux's native
             img2img mode (image_path + image_strength on a kind="t2i" model),
             which only activates in "plain" dispatch mode — a different
             model/prompt/mask_path (e.g. accidentally routing through
             "kontext" or "fill") would silently produce a different result.
        What: Calls apply_img2img_enhance with a custom prompt and
              image_strength=0.4; asserts the dispatched GenerationRequest has
              model="dev", image_path==str(source), image_strength==0.4,
              prompt==the given prompt, and mask_path is None; asserts
              dispatch mode == "plain".
        Test: assert req.model == "dev"; assert req.image_strength == 0.4;
              assert mode == "plain".
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            captured["mode"] = mode
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        result = apply_img2img_enhance(
            source,
            prompt="professional high-resolution photograph",
            image_strength=0.4,
            config=AppConfig(_env_file=None),
        )

        assert captured["mode"] == "plain"
        req = captured["req"]
        assert req.model == "dev"
        assert req.image_path == str(source)
        assert req.image_strength == 0.4
        assert req.prompt == "professional high-resolution photograph"
        assert req.mask_path is None
        assert isinstance(result, ImageResult)

    def test_custom_model_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The model keyword defaults to "dev" but can be overridden.

        Why: Keeps the bridge general — a future caller might want a
             different t2i model for the img2img pass.
        What: Passes model="zimage-turbo"; asserts it lands on the request.
        Test: assert req.model == "zimage-turbo".
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_img2img_enhance(
            source,
            prompt="enhance",
            image_strength=0.3,
            config=AppConfig(_env_file=None),
            model="zimage-turbo",
        )

        assert captured["req"].model == "zimage-turbo"

    def test_dimensions_resolved_same_as_apply_removal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Oversized sources are downscaled/rounded and warned about, same as
        apply_removal.

        Why: apply_img2img_enhance shares _resolve_dispatch_dimensions with
             apply_removal — this must not regress when the shared helper was
             extracted.
        What: Monkeypatches MAX_REMOVAL_EDGE to a small value; asserts the
              dispatched request's dimensions respect the cap and a warning
              naming "apply_img2img_enhance" was logged.
        Test: assert max(req.width, req.height) <= cap; caplog contains
              "apply_img2img_enhance" and "exceeds MAX_REMOVAL_EDGE".
        """
        monkeypatch.setattr(removal, "MAX_REMOVAL_EDGE", 64)
        source = _make_png(tmp_path / "source.png", (200, 100))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        with caplog.at_level(logging.WARNING, logger="xgen.develop.removal"):
            apply_img2img_enhance(
                source,
                prompt="enhance",
                image_strength=0.4,
                config=AppConfig(_env_file=None),
            )

        req = captured["req"]
        assert max(req.width, req.height) <= 64
        assert any(
            "apply_img2img_enhance" in rec.message and "exceeds MAX_REMOVAL_EDGE" in rec.message
            for rec in caplog.records
        )


# ---------------------------------------------------------------------------
# 2c. `steps` override (develop pipeline's Fast/Balanced/Best quality control)
# ---------------------------------------------------------------------------


class TestStepsOverride:
    """apply_removal/apply_img2img_enhance forward `steps` to GenerationRequest."""

    def test_apply_removal_steps_none_omits_kwarg_default_is_30(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """steps=None (the default) leaves req.steps at GenerationRequest's
        own default (30) — unchanged behaviour for any caller that doesn't
        pass one, including this bridge's pre-quality-control callers.

        Test: assert req.steps == 30 with steps omitted entirely.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_removal(
            source,
            mask_path=None,
            instruction="remove it",
            fill_prompt=None,
            config=AppConfig(_env_file=None),
        )

        assert captured["req"].steps == 30

    def test_apply_removal_steps_override_forwarded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit steps= value overrides GenerationRequest's default.

        Test: steps=12 -> req.steps == 12.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_removal(
            source,
            mask_path=None,
            instruction="remove it",
            fill_prompt=None,
            config=AppConfig(_env_file=None),
            steps=12,
        )

        assert captured["req"].steps == 12

    def test_apply_img2img_enhance_steps_override_forwarded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_img2img_enhance's steps= override mirrors apply_removal's.

        Test: steps=20 -> req.steps == 20; steps omitted -> req.steps == 30.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        apply_img2img_enhance(
            source,
            prompt="enhance",
            image_strength=0.4,
            config=AppConfig(_env_file=None),
            steps=20,
        )
        assert captured["req"].steps == 20

        apply_img2img_enhance(
            source,
            prompt="enhance",
            image_strength=0.4,
            config=AppConfig(_env_file=None),
        )
        assert captured["req"].steps == 30


# ---------------------------------------------------------------------------
# 3. Mutual-exclusion guard
# ---------------------------------------------------------------------------


class TestApplyRemovalExclusivity:
    """apply_removal requires exactly one of mask_path / instruction."""

    def test_neither_given_raises(self, tmp_path: Path) -> None:
        """Neither mask_path nor instruction set -> ValueError.

        Why: Removal has no meaningful default mode.
        What: Calls apply_removal with both None; expects ValueError.
        Test: pytest.raises(ValueError, match="exactly one").
        """
        source = _make_png(tmp_path / "source.png", (32, 32))
        with pytest.raises(ValueError, match="exactly one"):
            apply_removal(
                source,
                mask_path=None,
                instruction=None,
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )

    def test_both_given_raises(self, tmp_path: Path) -> None:
        """Both mask_path and instruction set -> ValueError.

        Why: Fill and Kontext are mutually exclusive editing modes (mirrors the
             CLI's --mask + --image-instruction guard style).
        What: Calls apply_removal with both set; expects ValueError.
        Test: pytest.raises(ValueError, match="exactly one").
        """
        source = _make_png(tmp_path / "source.png", (32, 32))
        mask = _make_png(tmp_path / "mask.png", (32, 32))
        with pytest.raises(ValueError, match="exactly one"):
            apply_removal(
                source,
                mask_path=mask,
                instruction="remove the car",
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )


# ---------------------------------------------------------------------------
# 4. Hi-res downscale-and-warn policy
# ---------------------------------------------------------------------------


class TestApplyRemovalHiResPolicy:
    """Oversized sources are downscaled (never tiled) with a logged warning."""

    def test_oversized_source_is_downscaled_and_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A source above MAX_REMOVAL_EDGE is downscaled; a warning is logged.

        Why: v1 policy is downscale-and-accept (no tiling); the caller must be
             able to observe that a resolution reduction happened.
        What: Monkeypatches MAX_REMOVAL_EDGE to a small value so a modest
              synthetic image exceeds it; asserts the dispatched
              GenerationRequest.width/height have largest edge <= the cap,
              both are multiples of 16, and a warning was logged.
        Test: assert max(req.width, req.height) <= small cap; caplog contains
              "exceeds MAX_REMOVAL_EDGE".
        """
        monkeypatch.setattr(removal, "MAX_REMOVAL_EDGE", 64)
        source = _make_png(tmp_path / "source.png", (200, 100))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        with caplog.at_level(logging.WARNING, logger="xgen.develop.removal"):
            apply_removal(
                source,
                mask_path=None,
                instruction="remove the sign",
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )

        req = captured["req"]
        assert max(req.width, req.height) <= 64
        assert req.width % 16 == 0
        assert req.height % 16 == 0
        assert any("exceeds MAX_REMOVAL_EDGE" in rec.message for rec in caplog.records)

    def test_normal_sized_source_is_not_downscaled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A source within MAX_REMOVAL_EDGE passes through without warning.

        Why: The downscale path must not trigger for ordinary-sized sources.
        What: Uses the default MAX_REMOVAL_EDGE with a small 64x64 source;
              asserts no downscale warning was logged and dimensions are
              rounded to multiples of 16 but otherwise close to the source.
        Test: assert not any("exceeds MAX_REMOVAL_EDGE" in r.message for r in caplog.records).
        """
        assert MAX_REMOVAL_EDGE > 64
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        with caplog.at_level(logging.WARNING, logger="xgen.develop.removal"):
            apply_removal(
                source,
                mask_path=None,
                instruction="remove the sign",
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )

        assert not any("exceeds MAX_REMOVAL_EDGE" in r.message for r in caplog.records)
        req = captured["req"]
        assert req.width == 64
        assert req.height == 64

    def test_non_multiple_of_16_source_warns_without_downscaling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A source below MAX_REMOVAL_EDGE but not a multiple of 16 still warns.

        Why: The original bug — dimensions were always rounded down to a
             multiple of 16, but the warning only fired when the hi-res cap
             was hit, so a normal (e.g. --crop 0,0,1001,777) image was
             silently resized with no signal to the caller.
        What: Uses a 1001x777 source (below MAX_REMOVAL_EDGE, not a multiple
              of 16); asserts the dispatched request is rounded to 992x768
              AND a warning naming both the original and dispatched size is
              logged, even though the hi-res "exceeds MAX_REMOVAL_EDGE" path
              never fires.
        Test: assert req.width == 992 and req.height == 768; assert a warning
              was logged mentioning "1001x777" and "992x768".
        """
        source = _make_png(tmp_path / "source.png", (1001, 777))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(removal, "_dispatch_image", _fake_dispatch)

        with caplog.at_level(logging.WARNING, logger="xgen.develop.removal"):
            apply_removal(
                source,
                mask_path=None,
                instruction="remove the sign",
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )

        req = captured["req"]
        assert req.width == 992
        assert req.height == 768
        assert not any("exceeds MAX_REMOVAL_EDGE" in r.message for r in caplog.records)
        assert any("1001x777" in r.message and "992x768" in r.message for r in caplog.records), [
            r.message for r in caplog.records
        ]


# ---------------------------------------------------------------------------
# 5. Mask/buffer dimension guard
# ---------------------------------------------------------------------------


class TestApplyRemovalMaskDimensionGuard:
    """apply_removal rejects a mask whose dimensions don't match the image."""

    def test_mismatched_mask_dimensions_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mask sized differently from the working image raises ValueError.

        Why: Removal runs after crop/white-balance/dehaze, so a mask drawn
             against the original (pre-crop) source can silently misalign
             with the post-crop working buffer — this must be a hard error,
             never a silent resize.
        What: Builds a 64x64 image and a 32x32 mask; asserts apply_removal
              raises ValueError before ever calling _dispatch_image.
        Test: pytest.raises(ValueError, match="dimensions"); dispatch never
              called.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        mask = _make_png(tmp_path / "mask.png", (32, 32))
        mock_dispatch = MagicMock()
        monkeypatch.setattr(removal, "_dispatch_image", mock_dispatch)

        with pytest.raises(ValueError, match="dimensions"):
            apply_removal(
                source,
                mask_path=mask,
                instruction=None,
                fill_prompt=None,
                config=AppConfig(_env_file=None),
            )

        mock_dispatch.assert_not_called()

    def test_matching_mask_dimensions_passes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mask matching the working image's dimensions passes silently.

        Why: The guard must not reject the common case (mask correctly drawn
             against the working buffer).
        What: Builds a 64x64 image and a 64x64 mask; asserts apply_removal
              dispatches without raising.
        Test: No exception raised; _dispatch_image called once.
        """
        source = _make_png(tmp_path / "source.png", (64, 64))
        mask = _make_png(tmp_path / "mask.png", (64, 64))
        mock_dispatch = MagicMock(return_value=_fake_image_result(tmp_path / "out.png"))
        monkeypatch.setattr(removal, "_dispatch_image", mock_dispatch)

        apply_removal(
            source,
            mask_path=mask,
            instruction=None,
            fill_prompt=None,
            config=AppConfig(_env_file=None),
        )

        mock_dispatch.assert_called_once()
