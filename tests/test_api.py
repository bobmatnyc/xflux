"""Unit tests for the public Python API (xgen._api and xgen.__init__).

Why: Verifies that the Python API (generate_image, generate_video, render_project)
     is framework-free, returns correct result types, enforces precedence rules,
     maps to the right generators, and raises clean public exceptions — all without
     a model download, GPU, or network connection.
What: All tests are OFFLINE — mflux, Wan, and real generators are mocked.
     Mocking pattern mirrors test_controlnet.py and test_request_builder.py.
Test: Framework-free import assertion; generate_image modes; precedence; error
     propagation; generate_video routing; render_project smoke.

Coverage:
  1. import xgen works without typer — assert no typer/click/rich in _api.py/__init__.py/dispatch.py.
  2. generate_image returns ImageResult with mocked generator (plain mode).
  3. generate_image routes to the correct generator per mode:
       plain, redux, fill, kontext, controlnet.
  4. Precedence: explicit kwarg overrides preset steps; preset overrides theme model.
  5. InvalidRequestError raised for unknown model, bad mode combos.
  6. generate_video (mflux backend) routes to SimpleFrameVideoGenerator.
  7. generate_video with missing Wan venv raises VideoError.
  8. generate_image with mflux backend via mocked dispatch writes ImageResult.
  9. render_project smoke with mocked render_stills.
 10. __all__ exports the expected names.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import xgen
from xgen._api import (
    InvalidRequestError,
    RenderProjectError,
    VideoError,
    XgenError,
    generate_image,
    generate_video,
    render_project,
)
from xgen.config import AppConfig
from xgen.models import GenerationRequest, ImageResult, VideoResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_image_result(tmp_path: Path, model: str = "dev") -> ImageResult:
    """Return a minimal ImageResult with a real PNG file on disk.

    Why: Some code paths check result.path.exists(); writing a real file prevents
         those checks from failing inside mocked tests.
    What: Creates an 8-byte fake PNG at tmp_path/out.png and returns an ImageResult.
    Test: Assert result.path.exists() == True.
    """
    png = tmp_path / "out.png"
    png.write_bytes(b"FAKEPNG\x00")
    return ImageResult(
        path=png,
        prompt="a red fox in snow",
        seed=42,
        model=model,
        steps=20,
        guidance=3.5,
        width=1152,
        height=1536,
    )


def _make_video_result(tmp_path: Path) -> VideoResult:
    """Return a minimal VideoResult with a fake MP4 file.

    Why: generate_video returns a VideoResult; tests assert on .path / .num_frames.
    What: Creates tmp_path/out.mp4 and wraps it in a VideoResult.
    Test: Assert result.path.exists() == True.
    """
    mp4 = tmp_path / "out.mp4"
    mp4.write_bytes(b"FAKEMP4\x00")
    return VideoResult(path=mp4, prompt="a fox running", fps=12, num_frames=16)


# ---------------------------------------------------------------------------
# 1. Framework-free import assertions
# ---------------------------------------------------------------------------


class TestFrameworkFree:
    """Verify _api.py, __init__.py, and dispatch.py have no typer/click/rich imports."""

    def test_api_has_no_framework_imports(self) -> None:
        """Why: _api.py must be framework-free so it can be used without the CLI stack.
        What: Read the source file; assert no direct typer/click/rich import lines.
        Test: Run grep-style assertion on source text.
        """
        import xgen._api as api_mod

        assert api_mod.__file__ is not None
        source = Path(api_mod.__file__).read_text()
        assert "import typer" not in source
        assert "from typer" not in source
        assert "import click" not in source
        assert "from click" not in source
        assert "from rich" not in source
        assert "import rich" not in source

    def test_init_has_no_framework_imports(self) -> None:
        """Why: __init__.py is the package root; importing it must not drag in typer.
        What: Read the source file; assert no direct typer/click/rich import lines.
        Test: Run grep-style assertion on source text.
        """
        import xgen as xgen_mod

        assert xgen_mod.__file__ is not None
        source = Path(xgen_mod.__file__).read_text()
        assert "import typer" not in source
        assert "from typer" not in source
        assert "import click" not in source
        assert "from click" not in source
        assert "from rich" not in source
        assert "import rich" not in source

    def test_dispatch_has_no_framework_imports(self) -> None:
        """Why: dispatch.py must be framework-free so _api.py can import it safely.
        What: Read dispatch.py source; assert no direct typer or click imports.
             Note: rich may appear transitively via generator modules (e.g.
             controlnet.py uses rich.print for progress feedback); that is
             acceptable — rich is a first-party dep. The hard guarantee is that
             the CLI framework (typer/click) is absent from direct imports.
        Test: Run grep-style assertion on source text for typer and click only.
        """
        import xgen.dispatch as dispatch_mod

        assert dispatch_mod.__file__ is not None
        source = Path(dispatch_mod.__file__).read_text()
        assert "import typer" not in source
        assert "from typer" not in source
        assert "import click" not in source
        assert "from click" not in source

    def test_import_xgen_does_not_require_typer(self) -> None:
        """Why: import xgen should succeed in environments without typer on the path.
        What: Import xgen, verify __all__ is populated — no ImportError means typer
             is not a mandatory top-level dep for the public API.
        Test: Assert xgen.__all__ contains generate_image.
        """
        assert "generate_image" in xgen.__all__
        assert "generate_video" in xgen.__all__
        assert "render_project" in xgen.__all__

    def test_import_xgen_subprocess_no_cli_framework(self) -> None:
        """Why: Source-grep only checks direct imports; subprocess isolation proves
             that the transitive import graph is free of the CLI framework at runtime.
        What: Run `import xgen, sys; assert 'typer' not in sys.modules` in a fresh
             interpreter. rich may be present (it is a direct dep used by generators);
             what must be absent is typer and click — neither is imported by any module
             reachable from `import xgen` without going through cli.py.
        Test: Assert subprocess exits 0; presence of typer/click would cause AssertionError.
        """
        import subprocess
        import sys

        check_script = (
            "import xgen, sys; "
            "assert 'typer' not in sys.modules, f\"typer leaked in: {list(sys.modules)}\"; "
            "assert 'click' not in sys.modules, f\"click leaked in: {list(sys.modules)}\"; "
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", check_script],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"Subprocess failed (rc={result.returncode}):\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )


# ---------------------------------------------------------------------------
# 2. __all__ exports
# ---------------------------------------------------------------------------


class TestAll:
    """Verify __all__ exports the expected public surface."""

    def test_all_contains_api_functions(self) -> None:
        """Why: __all__ defines the stable public surface; missing names break callers.
        What: Assert each expected name is in xgen.__all__ and resolvable.
        Test: Assert name in __all__ and hasattr(xgen, name).
        """
        expected = [
            "generate_image",
            "generate_video",
            "render_project",
            "XgenError",
            "InvalidRequestError",
            "VideoError",
            "RenderProjectError",
            "AppConfig",
            "ImageResult",
            "VideoResult",
            "__version__",
        ]
        for name in expected:
            assert name in xgen.__all__, f"{name!r} missing from xgen.__all__"
            assert hasattr(xgen, name), f"xgen.{name} not accessible"

    def test_exception_hierarchy(self) -> None:
        """Why: Callers catch as XgenError; all API exceptions must subclass it.
        What: Assert each exception class is a subclass of XgenError.
        Test: issubclass assertions for all public exception types.
        """
        assert issubclass(InvalidRequestError, XgenError)
        assert issubclass(VideoError, XgenError)
        assert issubclass(RenderProjectError, XgenError)
        assert issubclass(XgenError, Exception)


# ---------------------------------------------------------------------------
# 3. generate_image — plain mode
# ---------------------------------------------------------------------------


class TestGenerateImagePlain:
    """generate_image with mocked MFluxImageGenerator — plain t2i mode."""

    def test_returns_image_result(self, tmp_path: Path) -> None:
        """Why: Core contract — generate_image must return an ImageResult.
        What: Mock _dispatch_image; call generate_image; assert ImageResult returned.
        Test: Assert isinstance(result, ImageResult) and result.path.exists().
        """
        fake_result = _make_image_result(tmp_path)
        with patch("xgen._api._dispatch_image", return_value=fake_result) as mock_dispatch:
            result = generate_image(
                "a red fox in snow",
                model="dev",
                config=AppConfig(_env_file=None),
            )
        assert isinstance(result, ImageResult)
        assert result.path == fake_result.path
        mock_dispatch.assert_called_once()

    def test_model_default_from_config(self, tmp_path: Path) -> None:
        """Why: When model=None, the API should use AppConfig().default_model.
        What: Mock dispatch; check that build_image_request receives the config default.
        Test: Assert the GenerationRequest model field matches config.default_model.
        """
        fake_result = _make_image_result(tmp_path, model="dev")
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, config: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image("a red fox in snow", config=AppConfig(_env_file=None))

        assert len(captured_req) == 1
        assert captured_req[0].model == "dev"  # AppConfig default

    def test_seed_forwarded(self, tmp_path: Path) -> None:
        """Why: Caller-supplied seed must reach the GenerationRequest unchanged.
        What: Mock dispatch; call with seed=123; assert GenerationRequest.seed==123.
        Test: Assert captured_req.seed == 123.
        """
        fake_result = _make_image_result(tmp_path)
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, config: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a red fox in snow",
                model="dev",
                seed=123,
                config=AppConfig(_env_file=None),
            )

        assert captured_req[0].seed == 123

    def test_output_dir_defaults_to_config(self, tmp_path: Path) -> None:
        """Why: When output_dir=None, API should use config.get_output_dir("images").
        What: Set config.output_dir to tmp_path; call without output_dir; assert request.
        Test: Assert GenerationRequest.output_dir starts with tmp_path.
        """
        fake_result = _make_image_result(tmp_path)
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, config: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image("a red fox in snow", model="dev", config=cfg)

        assert str(tmp_path) in str(captured_req[0].output_dir)


# ---------------------------------------------------------------------------
# 4. generate_image — dispatch mode routing
# ---------------------------------------------------------------------------


class TestGenerateImageModes:
    """generate_image routes to the correct generator per mode."""

    def test_redux_mode_detected(self, tmp_path: Path) -> None:
        """Why: style_ref present → mode=='redux' → ReduxImageGenerator called.
        What: Mock dispatch; pass style_ref=['ref.png']; assert mode=='redux'.
        Test: Assert dispatch called with mode=='redux'.
        """
        fake_result = _make_image_result(tmp_path)
        ref = tmp_path / "ref.png"
        ref.write_bytes(b"FAKEPNG\x00")
        captured_modes: list[str] = []

        def _capture(req: GenerationRequest, mode: str, config: object) -> ImageResult:
            captured_modes.append(mode)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a fox",
                model="dev",
                style_ref=[str(ref)],
                config=AppConfig(_env_file=None),
            )

        assert captured_modes == ["redux"]

    def test_fill_mode_detected(self, tmp_path: Path) -> None:
        """Why: mask present + fill model → mode=='fill'.
        What: Mock dispatch; pass mask='m.png' + model='dev-fill'.
        Test: Assert dispatch called with mode=='fill'.
        """
        fake_result = _make_image_result(tmp_path, model="dev-fill")
        src = tmp_path / "src.png"
        mask = tmp_path / "mask.png"
        src.write_bytes(b"FAKEPNG\x00")
        mask.write_bytes(b"FAKEPNG\x00")
        captured_modes: list[str] = []

        def _capture(req: GenerationRequest, mode: str, config: object) -> ImageResult:
            captured_modes.append(mode)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "blue sky",
                model="dev-fill",
                image=str(src),
                mask=str(mask),
                config=AppConfig(_env_file=None),
            )

        assert captured_modes == ["fill"]

    def test_kontext_mode_detected(self, tmp_path: Path) -> None:
        """Why: image present + kontext model → mode=='kontext'.
        What: Mock dispatch; pass image + model='dev-kontext'.
        Test: Assert dispatch called with mode=='kontext'.
        """
        fake_result = _make_image_result(tmp_path, model="dev-kontext")
        src = tmp_path / "src.png"
        src.write_bytes(b"FAKEPNG\x00")
        captured_modes: list[str] = []

        def _capture(req: GenerationRequest, mode: str, config: object) -> ImageResult:
            captured_modes.append(mode)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "make it night",
                model="dev-kontext",
                image=str(src),
                config=AppConfig(_env_file=None),
            )

        assert captured_modes == ["kontext"]

    def test_controlnet_mode_detected(self, tmp_path: Path) -> None:
        """Why: control_image present + controlnet model → mode=='controlnet'.
        What: Mock dispatch; pass control_image + model='dev-controlnet-canny'.
        Test: Assert dispatch called with mode=='controlnet'.
        """
        fake_result = _make_image_result(tmp_path, model="dev-controlnet-canny")
        ctrl = tmp_path / "edge.png"
        ctrl.write_bytes(b"FAKEPNG\x00")
        captured_modes: list[str] = []

        def _capture(req: GenerationRequest, mode: str, config: object) -> ImageResult:
            captured_modes.append(mode)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a city skyline",
                model="dev-controlnet-canny",
                control_image=str(ctrl),
                config=AppConfig(_env_file=None),
            )

        assert captured_modes == ["controlnet"]

    def test_img2img_mode_via_api(self, tmp_path: Path) -> None:
        """Why: img2img (image + strength on a t2i model) must route to mode 'plain'.
        What: Mock dispatch; pass image + strength=0.75 with model='dev'; assert
             mode=='plain' and the GenerationRequest carries image_path/image_strength.
        Test: Assert captured mode == 'plain'; assert req.image_strength == 0.75.
        """
        fake_result = _make_image_result(tmp_path)
        src = tmp_path / "src.png"
        src.write_bytes(b"FAKEPNG\x00")
        captured_modes: list[str] = []
        captured_reqs: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: str, config: object) -> ImageResult:
            captured_modes.append(mode)
            captured_reqs.append(req)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a fox at dusk",
                model="dev",
                image=str(src),
                strength=0.75,
                config=AppConfig(_env_file=None),
            )

        assert captured_modes == ["plain"]
        assert captured_reqs[0].image_strength == 0.75
        assert captured_reqs[0].image_path == str(src)


# ---------------------------------------------------------------------------
# 5. generate_image — explicit kwarg precedence
# ---------------------------------------------------------------------------


class TestGenerateImagePrecedence:
    """Caller-supplied kwargs beat preset/theme defaults."""

    def test_explicit_steps_beats_model_default(self, tmp_path: Path) -> None:
        """Why: Precedence rule — explicit steps win over model-registry default.
        What: Pass steps=99 with model='dev' (default 20 steps); assert req.steps==99.
        Test: Assert GenerationRequest.steps == 99.
        """
        fake_result = _make_image_result(tmp_path)
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, cfg: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a fox",
                model="dev",
                steps=99,
                config=AppConfig(_env_file=None),
            )

        assert captured_req[0].steps == 99

    def test_explicit_width_height(self, tmp_path: Path) -> None:
        """Why: Explicit dimensions override config defaults.
        What: Pass width=512, height=512; assert GenerationRequest has those.
        Test: Assert req.width == 512 and req.height == 512.
        """
        fake_result = _make_image_result(tmp_path)
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, cfg: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        with patch("xgen._api._dispatch_image", side_effect=_capture):
            generate_image(
                "a fox",
                model="dev",
                width=512,
                height=512,
                config=AppConfig(_env_file=None),
            )

        assert captured_req[0].width == 512
        assert captured_req[0].height == 512

    def test_explicit_kwarg_beats_preset_steps(self, tmp_path: Path) -> None:
        """Why: Explicit kwargs have highest precedence — must beat preset steps.
        What: Mock find_preset to return a preset with steps=10; pass steps=25
             explicitly; assert GenerationRequest.steps == 25, not 10.
        Test: Assert captured_req[0].steps == 25.
        """
        from xgen.presets.schema import PresetSpec, ResolvedPreset

        fake_result = _make_image_result(tmp_path)
        captured_req: list[GenerationRequest] = []

        def _capture(req: GenerationRequest, mode: object, cfg: object) -> ImageResult:
            captured_req.append(req)
            return fake_result

        fake_preset = ResolvedPreset(
            spec=PresetSpec(name="test-preset", steps=10),
            source_dir=tmp_path,
            source_root="project",
        )

        with patch("xgen.presets.loader.find_preset", return_value=fake_preset):
            with patch("xgen._api._dispatch_image", side_effect=_capture):
                generate_image(
                    "a fox",
                    model="dev",
                    steps=25,  # explicit — must beat preset's steps=10
                    preset="test-preset",
                    config=AppConfig(_env_file=None),
                )

        assert captured_req[0].steps == 25


# ---------------------------------------------------------------------------
# 6. generate_image — error handling
# ---------------------------------------------------------------------------


class TestGenerateImageErrors:
    """generate_image raises InvalidRequestError for bad argument combinations."""

    def test_unknown_model_raises_invalid_request_error(self) -> None:
        """Why: Unknown model name → ImageRequestError → InvalidRequestError.
        What: Call generate_image with model='nonexistent-model'.
        Test: Assert InvalidRequestError raised with message containing model name.
        """
        with pytest.raises(InvalidRequestError, match="nonexistent-model"):
            generate_image(
                "a fox",
                model="nonexistent-model",
                config=AppConfig(_env_file=None),
            )

    def test_invalid_request_error_is_xgen_error(self) -> None:
        """Why: XgenError is the catch-all; InvalidRequestError must inherit from it.
        What: Trigger InvalidRequestError; catch as XgenError.
        Test: Assert caught exception is XgenError.
        """
        with pytest.raises(XgenError):
            generate_image(
                "a fox",
                model="nonexistent-model",
                config=AppConfig(_env_file=None),
            )

    def test_style_ref_plus_image_raises_error(self, tmp_path: Path) -> None:
        """Why: Redux (style_ref) and img2img (image) are mutually exclusive.
        What: Pass both style_ref and image; assert InvalidRequestError.
        Test: Assert InvalidRequestError raised with 'cannot be used together'.
        """
        ref = tmp_path / "ref.png"
        ref.write_bytes(b"FAKEPNG\x00")
        src = tmp_path / "src.png"
        src.write_bytes(b"FAKEPNG\x00")
        with pytest.raises(InvalidRequestError, match="cannot be used together"):
            generate_image(
                "a fox",
                model="dev",
                style_ref=[str(ref)],
                image=str(src),
                config=AppConfig(_env_file=None),
            )

    def test_redux_strength_without_style_ref_raises_error(self) -> None:
        """Why: redux_strength requires style_ref; standalone use is a user error.
        What: Pass redux_strength=0.5 without style_ref.
        Test: Assert InvalidRequestError raised.
        """
        with pytest.raises(InvalidRequestError):
            generate_image(
                "a fox",
                model="dev",
                redux_strength=0.5,
                config=AppConfig(_env_file=None),
            )

    def test_no_rich_markup_in_error_message(self) -> None:
        """Why: Public exceptions must carry plain-text messages (no Rich markup).
        What: Trigger InvalidRequestError; assert '[red]' not in message.
        Test: Assert '[red]' not in str(exc).
        """
        with pytest.raises(InvalidRequestError) as exc_info:
            generate_image(
                "a fox",
                model="nonexistent-model",
                config=AppConfig(_env_file=None),
            )
        assert "[red]" not in str(exc_info.value)
        assert "[/red]" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 7. generate_video — mflux backend
# ---------------------------------------------------------------------------


class TestGenerateVideoMflux:
    """generate_video routes to SimpleFrameVideoGenerator for mflux backend."""

    def test_mflux_backend_returns_video_result(self, tmp_path: Path) -> None:
        """Why: generate_video must return a VideoResult for the mflux backend.
        What: Mock SimpleFrameVideoGenerator.generate(); assert VideoResult returned.
        Test: Assert isinstance(result, VideoResult).
        """
        fake = _make_video_result(tmp_path)
        with patch(
            "xgen.generators.video.SimpleFrameVideoGenerator.generate",
            return_value=fake,
        ):
            with patch("xgen.render_lock.render_lock"):
                result = generate_video(
                    "a fox running",
                    backend="mflux",
                    model="zimage-turbo",
                    frames=4,
                    config=AppConfig(_env_file=None),
                )
        assert isinstance(result, VideoResult)

    def test_mflux_with_image_raises_error(self, tmp_path: Path) -> None:
        """Why: mflux backend has no I2V path; --image is wan-only.
        What: Pass image= with backend='mflux'; assert InvalidRequestError.
        Test: Assert InvalidRequestError with 'wan' in message.
        """
        src = tmp_path / "src.png"
        src.write_bytes(b"FAKEPNG\x00")
        with pytest.raises(InvalidRequestError, match="wan"):
            generate_video(
                "a fox",
                backend="mflux",
                image=str(src),
                config=AppConfig(_env_file=None),
            )

    def test_mflux_unknown_model_raises_error(self) -> None:
        """Why: Unknown model should raise InvalidRequestError, not a raw ValueError.
        What: Pass model='nonexistent' with backend='mflux'.
        Test: Assert InvalidRequestError raised.
        """
        with pytest.raises(InvalidRequestError, match="nonexistent"):
            generate_video(
                "a fox",
                backend="mflux",
                model="nonexistent",
                config=AppConfig(_env_file=None),
            )


# ---------------------------------------------------------------------------
# 8. generate_video — wan backend preflight
# ---------------------------------------------------------------------------


class TestGenerateVideoWan:
    """generate_video raises VideoError when the Wan venv is missing."""

    def test_missing_wan_venv_raises_video_error(self) -> None:
        """Why: Missing Wan venv should raise VideoError, not a bare RuntimeError.
        What: Set wan_python_venv to a non-existent path; call generate_video.
        Test: Assert VideoError raised.
        """
        cfg = AppConfig(
            _env_file=None,
            wan_python_venv="/nonexistent/path/to/python",
        )
        with pytest.raises(VideoError):
            generate_video(
                "a fox",
                backend="wan",
                config=cfg,
            )

    def test_video_error_is_xgen_error(self) -> None:
        """Why: XgenError is the catch-all; VideoError must inherit from it.
        What: Trigger VideoError; catch as XgenError.
        Test: Assert XgenError caught.
        """
        cfg = AppConfig(
            _env_file=None,
            wan_python_venv="/nonexistent/path/to/python",
        )
        with pytest.raises(XgenError):
            generate_video(
                "a fox",
                backend="wan",
                config=cfg,
            )


# ---------------------------------------------------------------------------
# 9. render_project — smoke test with mocked orchestrator
# ---------------------------------------------------------------------------


class TestRenderProject:
    """render_project wraps the project orchestrator — smoke test with mocks."""

    def test_nonexistent_manifest_raises_error(self, tmp_path: Path) -> None:
        """Why: Missing manifest file should raise RenderProjectError, not ProjectError.
        What: Call render_project with a non-existent path.
        Test: Assert RenderProjectError raised.
        """
        with pytest.raises(RenderProjectError):
            render_project(
                tmp_path / "nonexistent" / "xgen-project.yaml",
                config=AppConfig(_env_file=None),
            )

    def test_render_project_error_is_xgen_error(self, tmp_path: Path) -> None:
        """Why: XgenError is the catch-all; RenderProjectError must inherit from it.
        What: Trigger RenderProjectError via nonexistent manifest.
        Test: Assert XgenError caught.
        """
        with pytest.raises(XgenError):
            render_project(
                tmp_path / "nonexistent" / "xgen-project.yaml",
                config=AppConfig(_env_file=None),
            )

    def test_dry_run_returns_results(self, tmp_path: Path) -> None:
        """Why: render_project with dry_run=True should call render_stills(dry_run=True).
        What: Write a minimal valid manifest; mock render_stills; assert dry_run=True.
        Test: Assert render_stills called with dry_run=True; return list verified.
        """
        from xgen.project.orchestrator import RenderShotResult  # noqa: PLC0415

        # Write a minimal manifest matching the real schema (version 1 format).
        manifest_content = """version: 1
project:
  name: test-project
  defaults:
    model: zimage-turbo
    steps: 4
    width: 512
    height: 512

characters: []

scenes:
  - id: scene-01
    setting: a snowy forest

storyboard:
  - id: shot-01
    scene: scene-01
    action: a red fox runs through snow
"""
        mf = tmp_path / "xgen-project.yaml"
        mf.write_text(manifest_content)

        fake_result = RenderShotResult(
            shot_id="shot-01",
            status="planned",
            still_path=None,
            cached=False,
            elapsed_s=0.01,
        )

        # Pass shot_ids to skip the "find all planned/stale" logic; shoot a
        # specific shot to ensure render_stills is invoked.
        with patch(
            "xgen.project.orchestrator.render_stills",
            return_value=[fake_result],
        ) as mock_stills:
            results = render_project(
                str(tmp_path),
                dry_run=True,
                shot_ids=["shot-01"],
                config=AppConfig(_env_file=None),
            )

        # Verify render_stills was called with dry_run=True.
        assert mock_stills.call_args is not None, "render_stills was not called"
        call_kwargs = mock_stills.call_args.kwargs
        assert call_kwargs.get("dry_run") is True

        assert len(results) == 1
        assert results[0].shot_id == "shot-01"
        assert results[0].status == "planned"


# ---------------------------------------------------------------------------
# 10. xgen namespace convenience test
# ---------------------------------------------------------------------------


class TestXgenNamespace:
    """Verify the xgen namespace re-exports work correctly."""

    def test_xgen_generate_image_is_callable(self) -> None:
        """Why: xgen.generate_image must be the same object as _api.generate_image.
        What: Assert xgen.generate_image is generate_image from _api.
        Test: Identity check.
        """
        assert xgen.generate_image is generate_image

    def test_xgen_generate_video_is_callable(self) -> None:
        """Why: xgen.generate_video must be the same object as _api.generate_video.
        What: Identity check.
        Test: Assert is same object.
        """
        assert xgen.generate_video is generate_video

    def test_xgen_render_project_is_callable(self) -> None:
        """Why: xgen.render_project must be the same object as _api.render_project.
        What: Identity check.
        Test: Assert is same object.
        """
        assert xgen.render_project is render_project

    def test_exception_types_in_namespace(self) -> None:
        """Why: Callers should catch xgen.InvalidRequestError, not import from _api.
        What: Assert all public exception types accessible from xgen namespace.
        Test: Assert hasattr for each type.
        """
        assert xgen.XgenError is XgenError
        assert xgen.InvalidRequestError is InvalidRequestError
        assert xgen.VideoError is VideoError
        assert xgen.RenderProjectError is RenderProjectError
