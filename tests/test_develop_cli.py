"""Unit tests for `xflux photo develop` (xgen.develop.cli).

All tests are OFFLINE — run_develop() is monkeypatched so no rawpy, mflux, or
real pipeline work ever executes. Covers: --help offline import, flag parsing
into DevelopSpec (crop / crop-aspect / removal / aperture), --json output
shape, and error paths (missing source, mutually-exclusive flags,
tiff16+removal, aperture out of range).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.develop.pipeline import DevelopResult, DevelopSpec
from xgen.models import ImageResult

runner = CliRunner()


def _make_source(tmp_path: Path, name: str = "photo.png") -> Path:
    """Write a placeholder source file (content is irrelevant — run_develop is mocked)."""
    src = tmp_path / name
    src.write_bytes(b"FAKEPNG")
    return src


def _make_result(source: Path, tmp_path: Path, **overrides: Any) -> DevelopResult:
    """Return a stub DevelopResult for a mocked run_develop() return value."""
    out_path = tmp_path / "developed.png"
    out_path.write_bytes(b"OUT")
    defaults: dict[str, Any] = {
        "path": out_path,
        "source": source,
        "ops_applied": ["crop", "white_balance"],
        "output_format": "png",
        "removal": None,
    }
    defaults.update(overrides)
    return DevelopResult(**defaults)


# ---------------------------------------------------------------------------
# 1. --help works offline (no rawpy/mflux import)
# ---------------------------------------------------------------------------


class TestHelpOffline:
    """`xflux photo develop --help` works without importing rawpy or mlx."""

    def test_photo_help_exits_zero(self) -> None:
        """`xflux photo --help` exits 0 and lists the develop sub-command."""
        result = runner.invoke(app, ["photo", "--help"])
        assert result.exit_code == 0, result.output
        assert "develop" in result.output

    def test_photo_develop_help_exits_zero(self) -> None:
        """`xflux photo develop --help` exits 0 and documents key flags."""
        result = runner.invoke(app, ["photo", "develop", "--help"])
        assert result.exit_code == 0, result.output
        for flag in (
            "--crop",
            "--crop-aspect",
            "--wb-temp",
            "--wb-auto",
            "--dehaze",
            "--sharpen",
            "--remove-mask",
            "--remove",
            "--enhance",
            "--upscale",
            "--softness",
            "--text-guard",
            "--aperture",
            "--format",
            "--json",
        ):
            assert flag in result.output, f"{flag} missing from --help output"

    def test_help_does_not_import_rawpy_or_mflux(self) -> None:
        """Invoking --help triggers neither a rawpy nor an mflux import.

        Why: CLAUDE.md requires `xflux photo develop --help` to stay fast and
             work offline — a top-level rawpy/mflux import would break that.
             (mlx.core itself is deliberately pre-loaded once for the whole
             test session by conftest.py for unrelated crash-prevention
             reasons — see conftest._preload_mlx_core — so it is not checked
             here; the real "no mlx at --help time" guarantee is verified
             manually in a bare subprocess, outside this shared test session.)
        What: Asserts neither "rawpy" nor "mflux" appears in sys.modules after
              invoking `photo develop --help`.
        """
        runner.invoke(app, ["photo", "develop", "--help"])
        assert "rawpy" not in sys.modules
        assert not any(m == "mflux" or m.startswith("mflux.") for m in sys.modules)


# ---------------------------------------------------------------------------
# 2. Flag parsing -> DevelopSpec
# ---------------------------------------------------------------------------


class TestFlagParsing:
    """CLI flags are translated into the correct DevelopSpec fields."""

    def test_crop_parsed_to_tuple(self, tmp_path: Path) -> None:
        """--crop L,T,R,B parses into DevelopSpec.crop as a 4-tuple."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path)

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--crop", "10,20,300,400"])

        assert result.exit_code == 0, result.output
        assert captured[0].crop == (10, 20, 300, 400)
        assert captured[0].crop_aspect is None

    def test_crop_aspect_parsed_to_tuple(self, tmp_path: Path) -> None:
        """--crop-aspect W:H parses into DevelopSpec.crop_aspect as a 2-tuple."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path)

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--crop-aspect", "16:9"])

        assert result.exit_code == 0, result.output
        assert captured[0].crop_aspect == (16, 9)
        assert captured[0].crop is None

    def test_remove_mask_maps_to_remove_mask_field(self, tmp_path: Path) -> None:
        """--remove-mask maps to DevelopSpec.remove_mask (Fill mode)."""
        src = _make_source(tmp_path)
        mask = _make_source(tmp_path, "mask.png")
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["removal"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(
                app,
                [
                    "photo",
                    "develop",
                    str(src),
                    "--remove-mask",
                    str(mask),
                    "--remove-prompt",
                    "clean pavement",
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured[0].remove_mask == mask
        assert captured[0].remove_instruction is None
        assert captured[0].remove_prompt == "clean pavement"

    def test_remove_maps_to_remove_instruction_field(self, tmp_path: Path) -> None:
        """--remove maps to DevelopSpec.remove_instruction (Kontext mode)."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["removal"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(
                app, ["photo", "develop", str(src), "--remove", "remove the trash can"]
            )

        assert result.exit_code == 0, result.output
        assert captured[0].remove_instruction == "remove the trash can"
        assert captured[0].remove_mask is None

    def test_aperture_maps_to_aperture_field(self, tmp_path: Path) -> None:
        """--aperture maps directly to DevelopSpec.aperture.

        Why: run_develop() is fully monkeypatched here (never the real
             pipeline), so this exercises ONLY the CLI-flag -> DevelopSpec
             plumbing — no real Depth Pro model call ever happens, matching
             this suite's "OFFLINE, no rawpy/mflux" contract even though
             aperture > 0.0 is passed.
        Test: captured[0].aperture == 0.6.
        """
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["aperture"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--aperture", "0.6"])

        assert result.exit_code == 0, result.output
        assert captured[0].aperture == 0.6

    def test_aperture_defaults_to_zero(self, tmp_path: Path) -> None:
        """Omitting --aperture leaves DevelopSpec.aperture at its 0.0 default."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path)

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src)])

        assert result.exit_code == 0, result.output
        assert captured[0].aperture == 0.0

    def test_aperture_out_of_range_exits_1(self, tmp_path: Path) -> None:
        """--aperture outside [0.0, 1.0] surfaces DevelopSpec's ValueError as exit 1."""
        src = _make_source(tmp_path)

        result = runner.invoke(app, ["photo", "develop", str(src), "--aperture", "1.5"])

        assert result.exit_code == 1
        assert "Error" in result.output

    def test_enhance_flag_maps_to_ai_enhance_true_faithful_default(self, tmp_path: Path) -> None:
        """--enhance sets ai_enhance=True; ai_enhance_mode defaults to "faithful".

        Why: The CLI currently exposes only the faithful (SeedVR2) upscale —
             --enhance must turn ai_enhance on while leaving DevelopSpec's
             own "faithful" default in place (no CLI flag overrides mode).
        """
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["ai_enhance:seedvr2"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--enhance"])

        assert result.exit_code == 0, result.output
        assert captured[0].ai_enhance is True
        assert captured[0].ai_enhance_mode == "faithful"

    def test_no_enhance_default_leaves_ai_enhance_false(self, tmp_path: Path) -> None:
        """Without --enhance, ai_enhance stays False (opt-in, no behaviour change)."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path)

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src)])

        assert result.exit_code == 0, result.output
        assert captured[0].ai_enhance is False

    def test_upscale_and_softness_forwarded_to_spec(self, tmp_path: Path) -> None:
        """--upscale and --softness map to DevelopSpec.upscale_resolution/softness."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["ai_enhance:seedvr2"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(
                app,
                [
                    "photo",
                    "develop",
                    str(src),
                    "--enhance",
                    "--upscale",
                    "1.5x",
                    "--softness",
                    "0.3",
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured[0].upscale_resolution == "1.5x"
        assert captured[0].softness == 0.3

    def test_upscale_and_softness_defaults_when_omitted(self, tmp_path: Path) -> None:
        """--upscale/--softness default to DevelopSpec's own "2x"/0.0.

        #119: softness is mflux's INPUT pre-downsample (1x-8x), so the old
        0.18 default fed SeedVR2 a 2.26x bicubic round-trip of the photo.
        """
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["ai_enhance:seedvr2"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--enhance"])

        assert result.exit_code == 0, result.output
        assert captured[0].upscale_resolution == "2x"
        assert captured[0].softness == 0.0

    def test_text_guard_defaults_to_true(self, tmp_path: Path) -> None:
        """Without --no-text-guard, DevelopSpec.text_guard stays True (on by default)."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["ai_enhance:seedvr2", "text_guard"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src), "--enhance"])

        assert result.exit_code == 0, result.output
        assert captured[0].text_guard is True

    def test_no_text_guard_flag_disables_the_guard(self, tmp_path: Path) -> None:
        """--no-text-guard maps to DevelopSpec.text_guard=False."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, ops_applied=["ai_enhance:seedvr2"])

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(
                app, ["photo", "develop", str(src), "--enhance", "--no-text-guard"]
            )

        assert result.exit_code == 0, result.output
        assert captured[0].text_guard is False

    def test_format_and_jpeg_quality_forwarded(self, tmp_path: Path) -> None:
        """--format jpeg and --jpeg-quality are forwarded to DevelopSpec."""
        src = _make_source(tmp_path)
        captured: list[DevelopSpec] = []

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            captured.append(spec)
            return _make_result(src, tmp_path, output_format="jpeg")

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(
                app,
                [
                    "photo",
                    "develop",
                    str(src),
                    "--format",
                    "jpeg",
                    "--jpeg-quality",
                    "80",
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured[0].output_format == "jpeg"
        assert captured[0].jpeg_quality == 80


# ---------------------------------------------------------------------------
# 3. --json output shape
# ---------------------------------------------------------------------------


class TestJsonOutput:
    """--json emits the DevelopResult's stable JSON representation."""

    def test_json_output_shape(self, tmp_path: Path) -> None:
        """--json output is valid JSON with the documented DevelopResult fields."""
        src = _make_source(tmp_path)
        fake_result = _make_result(src, tmp_path, ops_applied=["crop", "sharpen"])

        with patch("xgen.develop.cli.run_develop", return_value=fake_result):
            result = runner.invoke(app, ["photo", "develop", str(src), "--json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["path"] == str(fake_result.path)
        assert payload["source"] == str(src)
        assert payload["ops_applied"] == ["crop", "sharpen"]
        assert payload["output_format"] == "png"
        assert payload["removal"] is None

    def test_json_output_includes_removal_subresult(self, tmp_path: Path) -> None:
        """--json includes a non-null removal object when removal ran."""
        src = _make_source(tmp_path)
        removal_png = tmp_path / "removal.png"
        removal_png.write_bytes(b"REMOVAL")
        removal_result = ImageResult(
            path=removal_png,
            prompt="remove the trash can",
            seed=7,
            model="dev-kontext",
            steps=28,
            guidance=2.5,
            width=1024,
            height=1024,
        )
        fake_result = _make_result(src, tmp_path, ops_applied=["removal"], removal=removal_result)

        with patch("xgen.develop.cli.run_develop", return_value=fake_result):
            result = runner.invoke(
                app, ["photo", "develop", str(src), "--remove", "remove the trash can", "--json"]
            )

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["removal"]["model"] == "dev-kontext"
        assert payload["removal"]["seed"] == 7


# ---------------------------------------------------------------------------
# 4. Rich panel output (non-JSON)
# ---------------------------------------------------------------------------


class TestPanelOutput:
    """Non-JSON output renders a Rich panel with the key result fields."""

    def test_panel_shows_path_and_ops(self, tmp_path: Path) -> None:
        """Panel output mentions the output path and applied ops."""
        src = _make_source(tmp_path)
        fake_result = _make_result(src, tmp_path, ops_applied=["dehaze", "sharpen"])

        with patch("xgen.develop.cli.run_develop", return_value=fake_result):
            result = runner.invoke(app, ["photo", "develop", str(src)])

        assert result.exit_code == 0, result.output
        assert "dehaze" in result.output
        assert "sharpen" in result.output
        # Rich wraps long tmp-dir paths across lines in the panel, so match on
        # the filename rather than the full path string.
        assert fake_result.path.name in result.output


# ---------------------------------------------------------------------------
# 5. Error paths
# ---------------------------------------------------------------------------


class TestErrorPaths:
    """Invalid inputs exit non-zero with a clear message, never a raw traceback."""

    def test_missing_source_exits_one(self, tmp_path: Path) -> None:
        """A non-existent source path exits 1."""
        missing = tmp_path / "does-not-exist.CR2"
        result = runner.invoke(app, ["photo", "develop", str(missing)])
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_missing_remove_mask_exits_one_without_calling_run_develop(
        self, tmp_path: Path
    ) -> None:
        """A non-existent --remove-mask path exits 1 with a clean error,
        BEFORE run_develop() (and thus any model load) is ever invoked.

        Why: Without this up-front check, a bad --remove-mask path would only
             surface as a raw traceback deep inside the pipeline — AFTER the
             ~34 GB Fill/Kontext model had already loaded, wasting minutes.
        What: Patches xgen.develop.cli.run_develop with a MagicMock; invokes
              `photo develop <src> --remove-mask <nonexistent>`; asserts
              exit code 1, a clean "not found" message, no traceback, and
              that run_develop was never called.
        Test: assert result.exit_code == 1; mock_run_develop.assert_not_called().
        """
        src = _make_source(tmp_path)
        missing_mask = tmp_path / "does-not-exist.png"

        with patch("xgen.develop.cli.run_develop") as mock_run_develop:
            result = runner.invoke(
                app, ["photo", "develop", str(src), "--remove-mask", str(missing_mask)]
            )

        assert result.exit_code == 1
        assert "not found" in result.output.lower()
        assert "Traceback" not in result.output
        mock_run_develop.assert_not_called()

    def test_crop_and_crop_aspect_mutually_exclusive_exits_one(self, tmp_path: Path) -> None:
        """--crop and --crop-aspect together exit 1 (DevelopSpec validator)."""
        src = _make_source(tmp_path)
        result = runner.invoke(
            app,
            [
                "photo",
                "develop",
                str(src),
                "--crop",
                "0,0,10,10",
                "--crop-aspect",
                "16:9",
            ],
        )
        assert result.exit_code == 1
        output_lower = result.output.lower()
        assert "mutually" in output_lower
        assert "exclusive" in output_lower

    def test_remove_mask_and_remove_mutually_exclusive_exits_one(self, tmp_path: Path) -> None:
        """--remove-mask and --remove together exit 1 (DevelopSpec validator)."""
        src = _make_source(tmp_path)
        mask = _make_source(tmp_path, "mask.png")
        result = runner.invoke(
            app,
            [
                "photo",
                "develop",
                str(src),
                "--remove-mask",
                str(mask),
                "--remove",
                "remove the trash can",
            ],
        )
        assert result.exit_code == 1
        output_lower = result.output.lower()
        assert "mutually" in output_lower
        assert "exclusive" in output_lower

    def test_tiff16_with_remove_exits_one(self, tmp_path: Path) -> None:
        """--format tiff16 combined with --remove exits 1 (DevelopSpec validator)."""
        src = _make_source(tmp_path)
        result = runner.invoke(
            app,
            [
                "photo",
                "develop",
                str(src),
                "--format",
                "tiff16",
                "--remove",
                "remove the trash can",
            ],
        )
        assert result.exit_code == 1
        assert "incompatible" in result.output.lower()

    def test_malformed_crop_exits_one(self, tmp_path: Path) -> None:
        """A malformed --crop value (wrong arity) exits 1 with a clear message."""
        src = _make_source(tmp_path)
        result = runner.invoke(app, ["photo", "develop", str(src), "--crop", "1,2,3"])
        assert result.exit_code == 1
        assert "--crop" in result.output

    def test_malformed_crop_aspect_exits_one(self, tmp_path: Path) -> None:
        """A malformed --crop-aspect value (non-integer) exits 1 with a clear message."""
        src = _make_source(tmp_path)
        result = runner.invoke(app, ["photo", "develop", str(src), "--crop-aspect", "w:h"])
        assert result.exit_code == 1
        assert "--crop-aspect" in result.output

    def test_run_develop_value_error_exits_one(self, tmp_path: Path) -> None:
        """A ValueError raised by run_develop() surfaces as exit 1, not a traceback."""
        src = _make_source(tmp_path)

        def fake_run_develop(spec: DevelopSpec, config: Any) -> DevelopResult:
            raise ValueError("boom")

        with patch("xgen.develop.cli.run_develop", side_effect=fake_run_develop):
            result = runner.invoke(app, ["photo", "develop", str(src)])

        assert result.exit_code == 1
        assert "boom" in result.output


@pytest.mark.integration
def test_real_develop_png_roundtrip(tmp_path: Path) -> None:
    """Real (non-mocked) develop of a tiny synthetic PNG produces an output file.

    Why: The rest of this module mocks run_develop() entirely; this test
         exercises the real pipeline end-to-end (still no RAW/rawpy/mflux —
         just crop+encode on a synthetic PNG) as a light integration smoke
         check, gated behind @pytest.mark.integration per project convention.
    What: Writes a 32x32 PNG, runs `photo develop --crop 0,0,16,16 -o <tmp>`,
          asserts exit 0 and a developed PNG exists under the output dir.
    Test: result.exit_code == 0; at least one new PNG under tmp_path/out.
    """
    from PIL import Image as PILImage

    src = tmp_path / "source.png"
    PILImage.new("RGB", (32, 32), color=(10, 20, 30)).save(src)
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "photo",
            "develop",
            str(src),
            "--crop",
            "0,0,16,16",
            "-o",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert any(out_dir.glob("*.png"))
