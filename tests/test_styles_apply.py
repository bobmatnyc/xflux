"""Unit tests for xgen.styles.apply — the style-template generative bridge.

All tests are OFFLINE — `_dispatch_image` is monkeypatched so no mflux model
ever loads. A tiny synthetic PNG (via Pillow) stands in for a real source
image. Mirrors tests/test_develop_removal.py's structure and conventions.

Coverage:
  1. apply_style dispatches "dev-kontext" / mode="kontext" with the
     template's own instruction/guidance/steps.
  2. instruction_override/guidance/steps overrides beat the template's own
     values (override precedence).
  3. When neither an override nor the template sets guidance/steps,
     GenerationRequest's own field defaults are used (no MODEL_REGISTRY
     resolution happens in this bridge — mirrors apply_removal).
  4. A blank instruction (after override) raises ValueError.
  5. Hi-res policy: an oversized source is downscaled (largest edge capped,
     dimensions rounded to multiples of 16), shared with apply_removal via
     _resolve_dispatch_dimensions.
  6. Output-resolution (target_long_edge) precedence and upscale-for-small-
     inputs: call override > template value > DEFAULT_TARGET_LONG_EDGE
     (1024); a source below the resolved target is Lanczos-upscaled
     (aspect-preserving, mod-16 aligned) to a scratch copy that is cleaned
     up after dispatch; a source already at/above the target is left to the
     existing hi-res guard, never upscaled.

Tests 1-4 pass target_long_edge=64 (== the synthetic source's own size) so
the new default-1024-upscale behaviour does not interfere with assertions
that are about override precedence, not resolution.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.models import GenerationRequest, ImageResult
from xgen.styles import apply as apply_mod
from xgen.styles.apply import apply_style
from xgen.styles.schema import ResolvedStyleTemplate, StyleTemplateSpec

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
        model="dev-kontext",
        steps=1,
        guidance=1.0,
        width=64,
        height=64,
    )


def _make_template(**overrides: Any) -> ResolvedStyleTemplate:
    spec_kwargs: dict[str, Any] = {
        "name": "test-style",
        "instruction": "draw it as ink art",
    }
    spec_kwargs.update(overrides)
    spec = StyleTemplateSpec(**spec_kwargs)
    return ResolvedStyleTemplate(
        spec=spec, source_dir=Path("/tmp/test-style"), source_root="project"
    )


# ---------------------------------------------------------------------------
# 1. Basic dispatch
# ---------------------------------------------------------------------------


class TestApplyStyleDispatch:
    """apply_style routes to model='dev-kontext' / mode='kontext' with the template's own values."""

    def test_dispatches_kontext_with_template_instruction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            captured["mode"] = mode
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(guidance=2.8, steps=28)
        result = apply_style(
            source,
            template=template,
            target_long_edge=64,  # matches the source's own size — no upscale
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )

        assert captured["mode"] == "kontext"
        req = captured["req"]
        assert req.model == "dev-kontext"
        assert req.image_path == str(source)
        assert req.prompt == "draw it as ink art"
        assert req.guidance == 2.8
        assert req.steps == 28
        assert isinstance(result, ImageResult)

    def test_uses_template_model_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A template with a non-default model still dispatches with that model."""
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(model="dev-kontext")
        apply_style(
            source,
            template=template,
            target_long_edge=64,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        assert captured["req"].model == "dev-kontext"


# ---------------------------------------------------------------------------
# 2 & 3. Override precedence
# ---------------------------------------------------------------------------


class TestApplyStyleOverridePrecedence:
    """Explicit overrides beat template values; both fall back to GenerationRequest defaults."""

    def test_instruction_override_beats_template_instruction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(instruction="template instruction")
        apply_style(
            source,
            template=template,
            instruction_override="override instruction",
            target_long_edge=64,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        assert captured["req"].prompt == "override instruction"

    def test_guidance_and_steps_override_beat_template(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(guidance=2.8, steps=28)
        apply_style(
            source,
            template=template,
            guidance=4.0,
            steps=10,
            target_long_edge=64,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        assert captured["req"].guidance == 4.0
        assert captured["req"].steps == 10

    def test_no_override_no_template_value_uses_request_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When neither an override nor the template sets guidance/steps, GenerationRequest's
        own field defaults (3.5 / 30) are used — no MODEL_REGISTRY lookup happens here."""
        source = _make_png(tmp_path / "source.png", (64, 64))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template()  # no guidance/steps set
        apply_style(
            source,
            template=template,
            target_long_edge=64,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        assert captured["req"].guidance == 3.5
        assert captured["req"].steps == 30


# ---------------------------------------------------------------------------
# 4. Blank instruction guard
# ---------------------------------------------------------------------------


def test_blank_instruction_override_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A whitespace-only instruction_override raises ValueError before dispatch."""
    source = _make_png(tmp_path / "source.png", (64, 64))
    called = False

    def _fake_dispatch(*args: Any, **kwargs: Any) -> ImageResult:
        nonlocal called
        called = True
        return _fake_image_result(tmp_path / "out.png")

    monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

    template = _make_template()
    with pytest.raises(ValueError, match="empty"):
        apply_style(
            source,
            template=template,
            instruction_override="   ",
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
    assert not called


# ---------------------------------------------------------------------------
# 4b. Style provenance sidecar (source photo + template)
# ---------------------------------------------------------------------------


def test_style_sidecar_records_source_and_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A styled output's sidecar records the source photo + the style template.

    apply_style reuses the Generate sidecar via _dispatch_image (which records
    prompt/model/seed but knows nothing about styles). The post-dispatch merge
    must add `source_image` (the ORIGINAL source, never a scratch upscale) and
    `style_template`, while leaving the reused Generate fields intact.
    """
    source = _make_png(tmp_path / "source.png", (64, 64))
    out_path = tmp_path / "out.png"

    def _fake_dispatch(
        req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
    ) -> ImageResult:
        # Mimic the real generator: write a Generate-shaped sidecar next to the
        # output image (what KontextImageGenerator does when metadata is on).
        out_path.with_suffix(".json").write_text(
            json.dumps({"prompt": req.prompt, "model": req.model, "seed": 0})
        )
        return _fake_image_result(out_path)

    monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

    template = _make_template(name="ink-sketch")
    apply_style(
        source,
        template=template,
        target_long_edge=64,  # matches the source's own size — no upscale
        config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
    )

    sidecar = json.loads(out_path.with_suffix(".json").read_text())
    assert sidecar["source_image"] == str(source)
    assert sidecar["style_template"] == "ink-sketch"
    # The reused Generate fields survive the merge.
    assert sidecar["model"] == "dev-kontext"
    assert sidecar["prompt"] == "draw it as ink art"


# ---------------------------------------------------------------------------
# 5. Hi-res / dimension policy (shared with apply_removal)
# ---------------------------------------------------------------------------


def test_oversized_source_is_downscaled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A source larger than MAX_REMOVAL_EDGE is downscaled and dims rounded to a multiple of 16."""
    from xgen.develop.removal import MAX_REMOVAL_EDGE

    source = _make_png(tmp_path / "source.png", (3000, 2000))
    captured: dict[str, Any] = {}

    def _fake_dispatch(
        req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
    ) -> ImageResult:
        captured["req"] = req
        return _fake_image_result(tmp_path / "out.png")

    monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

    template = _make_template()
    apply_style(
        source,
        template=template,
        config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
    )
    req = captured["req"]
    assert max(req.width, req.height) <= MAX_REMOVAL_EDGE
    assert req.width % 16 == 0
    assert req.height % 16 == 0
    # Source (3000x2000) already exceeds the default target_long_edge (1024),
    # so this is the downscale-cap path, never the upscale path.
    assert req.image_path == str(source)


# ---------------------------------------------------------------------------
# 6. Output-resolution (target_long_edge) precedence and upscale-for-small
# ---------------------------------------------------------------------------


class TestApplyStyleTargetLongEdge:
    """target_long_edge precedence and the upscale-for-small-inputs path."""

    def test_small_source_upscaled_to_builtin_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 400x400 source with no override/template value upscales to 1024x1024."""
        source = _make_png(tmp_path / "source.png", (400, 400))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            # Snapshot the dispatch source's actual on-disk pixel size and
            # confirm it still exists at dispatch time (cleanup happens after).
            with Image.open(req.image_path) as img:
                captured["dispatch_source_size"] = img.size
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template()  # no target_long_edge set
        apply_style(
            source,
            template=template,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        assert req.width == 1024
        assert req.height == 1024
        assert req.image_path != str(source)
        assert captured["dispatch_source_size"] == (1024, 1024)
        # The scratch upscaled copy is cleaned up after dispatch.
        assert not Path(req.image_path).exists()
        # The user's original source is never modified.
        with Image.open(source) as img:
            assert img.size == (400, 400)

    def test_call_override_beats_template_and_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit target_long_edge argument beats the template's own value."""
        source = _make_png(tmp_path / "source.png", (300, 300))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(target_long_edge=1024)
        apply_style(
            source,
            template=template,
            target_long_edge=512,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        assert req.width == 512
        assert req.height == 512

    def test_template_value_beats_builtin_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A template's own target_long_edge is used when no call-level override is given."""
        source = _make_png(tmp_path / "source.png", (100, 100))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(target_long_edge=768)
        apply_style(
            source,
            template=template,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        assert req.width == 768
        assert req.height == 768

    def test_aspect_ratio_preserved_and_mod16_aligned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-square small source upscales preserving aspect ratio, mod-16 aligned."""
        source = _make_png(tmp_path / "source.png", (400, 300))  # 4:3
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template()  # default target_long_edge == 1024
        apply_style(
            source,
            template=template,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        assert req.width == 1024
        assert req.height == 768
        assert req.width % 16 == 0
        assert req.height % 16 == 0

    def test_source_already_at_or_above_target_is_not_upscaled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 2000x1500 source with target_long_edge=1024 is capped, not upscaled."""
        from xgen.develop.removal import MAX_REMOVAL_EDGE

        source = _make_png(tmp_path / "source.png", (2000, 1500))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(target_long_edge=1024)
        apply_style(
            source,
            template=template,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        # Not upscaled: dispatched from the original source path.
        assert req.image_path == str(source)
        assert max(req.width, req.height) <= MAX_REMOVAL_EDGE

    def test_source_exactly_at_target_and_mod16_aligned_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A source already exactly at target_long_edge (and mod-16 aligned) dispatches unchanged."""
        source = _make_png(tmp_path / "source.png", (1024, 1024))
        captured: dict[str, Any] = {}

        def _fake_dispatch(
            req: GenerationRequest, mode: str, config: AppConfig, progress_cb: Any = None
        ) -> ImageResult:
            captured["req"] = req
            return _fake_image_result(tmp_path / "out.png")

        monkeypatch.setattr(apply_mod, "_dispatch_image", _fake_dispatch)

        template = _make_template(target_long_edge=1024)
        apply_style(
            source,
            template=template,
            config=AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch"),
        )
        req = captured["req"]
        assert req.image_path == str(source)
        assert req.width == 1024
        assert req.height == 1024
