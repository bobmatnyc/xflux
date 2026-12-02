"""Tests for xgen.request_builder.preprocess_input_image — the RAW hook.

Why: Verifies that build_image_request()'s existing generation paths (image,
     mask, control-image) transparently accept camera-RAW inputs by routing
     them through the develop.raw decode step, entirely OFFLINE (no real
     rawpy/LibRaw). decode_raw is monkeypatched to a stub returning a small
     uint8 array, mirroring the pattern used in tests/test_develop_raw.py and
     tests/test_develop_pipeline.py.
What: preprocess_input_image() is tested directly (unit-level) and indirectly
     through build_image_request() (integration-level) for --image and --mask.
Test: See individual test docstrings.

Coverage:
  1. preprocess_input_image(None) -> None (no I/O).
  2. preprocess_input_image(<non-RAW path>) -> unchanged (identity, no I/O).
  3. preprocess_input_image(<.cr2/.dng path>) -> a .png path under the
     configured scratch dir, with decode_raw invoked and its output written.
  4. build_image_request(input_image=<.CR2>, ...) rewrites image_path to a
     PNG under the scratch dir.
  5. build_image_request(mask=<.dng>, ...) rewrites mask_path to a PNG under
     the scratch dir.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from xgen.config import AppConfig
from xgen.request_builder import build_image_request, preprocess_input_image


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """AppConfig with an isolated scratch dir under tmp_path (no dotenv)."""
    return AppConfig(_env_file=None, develop_scratch_dir=tmp_path / "scratch")


def _stub_decode_raw(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Monkeypatch xgen.develop.raw.decode_raw to return a small uint8 array.

    Why: preprocess_input_image lazily imports decode_raw at call time via
         `from xgen.develop.raw import decode_raw`, which re-reads the current
         module attribute — patching xgen.develop.raw.decode_raw is therefore
         sufficient, exactly as in test_develop_pipeline.py's apply_removal patch.
    What: Returns a MagicMock configured to return a (4, 4, 3) uint8 array
         regardless of arguments.
    """
    stub = MagicMock(return_value=np.zeros((4, 4, 3), dtype=np.uint8))
    monkeypatch.setattr("xgen.develop.raw.decode_raw", stub)
    return stub


# ---------------------------------------------------------------------------
# 1-3. preprocess_input_image unit tests
# ---------------------------------------------------------------------------


class TestPreprocessInputImage:
    """Unit-level coverage of preprocess_input_image."""

    def test_none_returns_none(self, config: AppConfig) -> None:
        """Why: Callers pass None when no image/mask/control-image was given.
        What: preprocess_input_image(None, config) returns None.
        Test: Assert result is None.
        """
        assert preprocess_input_image(None, config) is None

    def test_non_raw_path_passes_through_unchanged(self, config: AppConfig) -> None:
        """Why: PNG/JPEG inputs must be returned as-is — no copy, no re-encode.
        What: A .png path is returned unchanged (identity).
        Test: Assert the returned string equals the input exactly.
        """
        assert preprocess_input_image("/some/dir/photo.png", config) == "/some/dir/photo.png"
        assert preprocess_input_image("/some/dir/photo.jpg", config) == "/some/dir/photo.jpg"

    def test_raw_path_is_decoded_to_png_in_scratch_dir(
        self, config: AppConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Why: RAW sources must be rewritten to a PNG that mflux (Pillow) can open.
        What: A .cr2 path is decoded (stubbed) and written as a PNG under
             config.get_develop_scratch_dir().
        Test: Assert the returned path ends with .png, lives under the scratch
             dir, exists on disk, and decode_raw was called with output_bps=8.
        """
        stub = _stub_decode_raw(monkeypatch)
        src = tmp_path / "IMG_0001.CR2"
        src.write_bytes(b"not a real raw file")

        result = preprocess_input_image(str(src), config)

        assert result is not None
        result_path = Path(result)
        assert result_path.suffix == ".png"
        assert result_path.parent == config.get_develop_scratch_dir()
        assert result_path.exists()
        stub.assert_called_once()
        _, kwargs = stub.call_args
        assert kwargs["output_bps"] == 8

    def test_dng_path_is_decoded(
        self, config: AppConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Why: DNG is a common RAW container (Adobe/Lightroom/some phones).
        What: A .dng path is routed through the same decode path as .cr2.
        Test: Assert the result is a PNG under the scratch dir.
        """
        _stub_decode_raw(monkeypatch)
        src = tmp_path / "scan.dng"
        src.write_bytes(b"not a real raw file")

        result = preprocess_input_image(str(src), config)

        assert result is not None
        assert Path(result).suffix == ".png"


# ---------------------------------------------------------------------------
# 4-5. build_image_request integration
# ---------------------------------------------------------------------------


class TestBuildImageRequestRawHook:
    """build_image_request() routes --image / --mask through the RAW hook."""

    def test_input_image_raw_is_rewritten(
        self, config: AppConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Why: `xflux image --image photo.CR2` must work without a prior develop step.
        What: Build a request with a .CR2 --image on an img2img-capable model;
             assert req.image_path is a PNG under the scratch dir.
        Test: Assert req.image_path ends with .png and is not the original path.
        """
        _stub_decode_raw(monkeypatch)
        src = tmp_path / "photo.CR2"
        src.write_bytes(b"not a real raw file")

        req, _mode = build_image_request(
            prompt="a red fox in snow",
            model="dev",
            input_image=str(src),
            strength=0.5,
            steps=None,
            guidance=None,
            width=512,
            height=512,
            quantize=None,
            seed=None,
            output_dir=tmp_path / "out",
            raw_prompt=False,
            style_ref=None,
            redux_strength=None,
            control_image=None,
            controlnet_strength=None,
            mask=None,
            theme_name=None,
            preset_name=None,
            config=config,
            project_root=tmp_path,
        )

        assert req.image_path is not None
        assert req.image_path != str(src)
        assert req.image_path.endswith(".png")
        assert Path(req.image_path).parent == config.get_develop_scratch_dir()

    def test_non_raw_input_image_unchanged(self, config: AppConfig, tmp_path: Path) -> None:
        """Why: Ordinary PNG inputs must not be touched by the RAW hook.
        What: Build a request with a .png --image; assert image_path is unchanged.
        Test: Assert req.image_path == the original path string.
        """
        src = tmp_path / "photo.png"
        src.write_bytes(b"not a real png but path-only check")

        req, _mode = build_image_request(
            prompt="a red fox in snow",
            model="dev",
            input_image=str(src),
            strength=0.5,
            steps=None,
            guidance=None,
            width=512,
            height=512,
            quantize=None,
            seed=None,
            output_dir=tmp_path / "out",
            raw_prompt=False,
            style_ref=None,
            redux_strength=None,
            control_image=None,
            controlnet_strength=None,
            mask=None,
            theme_name=None,
            preset_name=None,
            config=config,
            project_root=tmp_path,
        )

        assert req.image_path == str(src)

    def test_mask_raw_is_rewritten(
        self, config: AppConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Why: --mask *.dng must also be decoded before reaching FLUX Fill.
        What: Build a Fill-mode request with a .dng --mask; assert req.mask_path
             is a PNG under the scratch dir.
        Test: Assert req.mask_path ends with .png.
        """
        _stub_decode_raw(monkeypatch)
        image_src = tmp_path / "photo.png"
        image_src.write_bytes(b"not a real png but path-only check")
        mask_src = tmp_path / "mask.dng"
        mask_src.write_bytes(b"not a real raw file")

        req, _mode = build_image_request(
            prompt="remove the object",
            model="dev-fill",
            input_image=str(image_src),
            strength=None,
            steps=None,
            guidance=None,
            width=512,
            height=512,
            quantize=None,
            seed=None,
            output_dir=tmp_path / "out",
            raw_prompt=False,
            style_ref=None,
            redux_strength=None,
            control_image=None,
            controlnet_strength=None,
            mask=mask_src,
            theme_name=None,
            preset_name=None,
            config=config,
            project_root=tmp_path,
        )

        assert req.mask_path is not None
        assert req.mask_path.endswith(".png")
        assert Path(req.mask_path).parent == config.get_develop_scratch_dir()
