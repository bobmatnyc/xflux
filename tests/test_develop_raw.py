"""Unit tests for xgen.develop.raw — RAW path detection and decoding.

All tests are OFFLINE — no real RAW file, no real rawpy/LibRaw install
required. rawpy is monkeypatched via sys.modules, mirroring the pattern used
in tests/test_fill.py for mflux.

Coverage:
  1. is_raw_path: all six extensions, upper+lower case, plus negatives.
  2. decode_raw: mocked rawpy.imread(...).postprocess(...) returns the
     expected shape/dtype and forwards output_bps.
  3. decode_raw: RuntimeError with install guidance when rawpy is absent.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from xgen.develop.raw import RAW_EXTENSIONS, decode_raw, is_raw_path

#: Env var pointing at a real, locally-supplied RAW file for the integration
#: test below. Never set in CI/CD — a real RAW file is too large to commit and
#: this test is skipped (not failed) whenever the var/path is absent.
_REAL_RAW_FILE_ENV = "XGEN_TEST_RAW_FILE"

# ---------------------------------------------------------------------------
# 1. is_raw_path
# ---------------------------------------------------------------------------


class TestIsRawPath:
    """is_raw_path recognises all supported RAW extensions, case-insensitively."""

    @pytest.mark.parametrize("ext", sorted(RAW_EXTENSIONS))
    def test_lowercase_extension_is_raw(self, ext: str) -> None:
        """Each registered extension, lowercase, is recognised as RAW.

        Why: RAW_EXTENSIONS is the single source of truth for supported formats.
        What: Builds "/x/photo{ext}" for each ext in RAW_EXTENSIONS; asserts True.
        Test: is_raw_path("/x/photo.cr2") is True (and so on for each extension).
        """
        assert is_raw_path(f"/x/photo{ext}") is True

    @pytest.mark.parametrize("ext", sorted(RAW_EXTENSIONS))
    def test_uppercase_extension_is_raw(self, ext: str) -> None:
        """Each registered extension, uppercase, is recognised as RAW.

        Why: Camera-produced filenames commonly use uppercase extensions
             (e.g. IMG_0001.NEF) — the check must be case-insensitive.
        What: Builds "/x/photo{EXT.upper()}"; asserts True.
        Test: is_raw_path("/x/photo.CR2") is True (and so on).
        """
        assert is_raw_path(f"/x/photo{ext.upper()}") is True

    def test_path_object_accepted(self) -> None:
        """A pathlib.Path (not just str) is accepted.

        Why: Callers may pass Path objects directly from directory globs.
        What: is_raw_path(Path("a/b/photo.dng")); asserts True.
        Test: assert is_raw_path(Path("a/b/photo.dng")) is True.
        """
        assert is_raw_path(Path("a/b/photo.dng")) is True

    @pytest.mark.parametrize("ext", [".png", ".jpg", ".jpeg", ".tiff", ".webp", ""])
    def test_non_raw_extension_is_false(self, ext: str) -> None:
        """Common non-RAW extensions (and no extension) are rejected.

        Why: Confirms the check does not over-match — only registered RAW
             extensions should route through decode_raw.
        What: Builds "/x/photo{ext}" for each non-RAW ext; asserts False.
        Test: is_raw_path("/x/photo.png") is False (and so on).
        """
        assert is_raw_path(f"/x/photo{ext}") is False

    def test_raw_extensions_contains_expected_six(self) -> None:
        """RAW_EXTENSIONS contains exactly the six documented formats.

        Why: Pins the supported-format contract so an accidental removal or
             typo in the frozenset is caught immediately.
        What: Asserts RAW_EXTENSIONS == the six documented extensions.
        Test: assert RAW_EXTENSIONS == frozenset({...}).
        """
        assert RAW_EXTENSIONS == frozenset({".cr2", ".nef", ".arw", ".dng", ".raf", ".orf"})


# ---------------------------------------------------------------------------
# 2. decode_raw — mocked rawpy
# ---------------------------------------------------------------------------


def _make_mock_rawpy(fake_array: np.ndarray) -> tuple[MagicMock, MagicMock]:
    """Build a mock rawpy module whose imread(...).postprocess(...) returns fake_array.

    Why: Reusable mock infrastructure so individual tests focus on assertions.
    What: Creates a mock RawPy instance with .postprocess returning fake_array,
          and a mock rawpy module whose .imread returns that instance.
    Test: Used internally by test methods.
    """
    mock_raw_instance = MagicMock()
    mock_raw_instance.postprocess.return_value = fake_array
    mock_rawpy_module = MagicMock()
    mock_rawpy_module.imread.return_value = mock_raw_instance
    return mock_rawpy_module, mock_raw_instance


class TestDecodeRaw:
    """decode_raw() decodes via a mocked rawpy and forwards output_bps."""

    def test_returns_expected_shape_and_dtype(self, tmp_path: Path) -> None:
        """decode_raw returns the array rawpy.postprocess() produced.

        Why: Confirms the happy path end-to-end without real RAW decoding.
        What: Mocks postprocess() to return np.zeros((4, 4, 3), uint16); asserts
              decode_raw returns an array of that shape and dtype.
        Test: assert result.shape == (4, 4, 3); assert result.dtype == np.uint16.
        """
        fake_array = np.zeros((4, 4, 3), dtype=np.uint16)
        mock_rawpy_module, _ = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.cr2"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            result = decode_raw(fake_path)

        assert result.shape == (4, 4, 3)
        assert result.dtype == np.uint16

    def test_forwards_output_bps(self, tmp_path: Path) -> None:
        """decode_raw forwards the output_bps kwarg to rawpy.postprocess().

        Why: output_bps controls 8-bit vs 16-bit decode depth — must reach
             rawpy unmodified.
        What: Calls decode_raw(path, output_bps=16); inspects the mocked
              postprocess() call kwargs.
        Test: assert call_kwargs["output_bps"] == 16.
        """
        fake_array = np.zeros((2, 2, 3), dtype=np.uint16)
        mock_rawpy_module, mock_raw_instance = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.nef"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            decode_raw(fake_path, output_bps=16)

        call_kwargs = mock_raw_instance.postprocess.call_args.kwargs
        assert call_kwargs["output_bps"] == 16
        assert call_kwargs["use_camera_wb"] is True
        assert call_kwargs["no_auto_bright"] is True

    def test_calls_imread_with_str_path(self, tmp_path: Path) -> None:
        """decode_raw calls rawpy.imread with str(path), not a Path object.

        Why: rawpy.imread's confirmed signature accepts a str/file-like, not
             necessarily a pathlib.Path — passing str() is the safe contract.
        What: Calls decode_raw(path); asserts imread was called with str(path).
        Test: assert mock_rawpy_module.imread.call_args.args == (str(fake_path),).
        """
        fake_array = np.zeros((2, 2, 3), dtype=np.uint16)
        mock_rawpy_module, _ = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.arw"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            decode_raw(fake_path)

        assert mock_rawpy_module.imread.call_args.args == (str(fake_path),)

    def test_default_output_bps_is_8(self, tmp_path: Path) -> None:
        """decode_raw defaults output_bps to 8 when not specified.

        Why: Confirms the documented default keyword-only value.
        What: Calls decode_raw(path) with no output_bps; inspects call kwargs.
        Test: assert call_kwargs["output_bps"] == 8.
        """
        fake_array = np.zeros((2, 2, 3), dtype=np.uint16)
        mock_rawpy_module, mock_raw_instance = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.raf"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            decode_raw(fake_path)

        assert mock_raw_instance.postprocess.call_args.kwargs["output_bps"] == 8

    def test_output_bps_8_yields_uint8_array(self, tmp_path: Path) -> None:
        """decode_raw(path, output_bps=8) returns the uint8 array rawpy produces.

        Why: rawpy.postprocess(output_bps=8) (the DEFAULT) genuinely returns a
             uint8 array in real usage — decode_raw's return-type annotation
             must not lie by claiming uint16 unconditionally (mypy --strict
             regression guard via the @overload; this test pins the runtime
             behaviour it types).
        What: Mocks postprocess() to return a uint8 array; calls
              decode_raw(path, output_bps=8); asserts dtype == uint8.
        Test: assert result.dtype == np.uint8.
        """
        fake_array = np.zeros((4, 4, 3), dtype=np.uint8)
        mock_rawpy_module, _ = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.dng"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            result = decode_raw(fake_path, output_bps=8)

        assert result.dtype == np.uint8
        assert result.shape == (4, 4, 3)

    def test_output_bps_16_yields_uint16_array(self, tmp_path: Path) -> None:
        """decode_raw(path, output_bps=16) returns the uint16 array rawpy produces.

        Why: Mirrors test_output_bps_8_yields_uint8_array for the 16-bit
             branch — pins that the Literal[16] overload's declared uint16
             return type matches what actually comes back at runtime.
        What: Mocks postprocess() to return a uint16 array; calls
              decode_raw(path, output_bps=16); asserts dtype == uint16.
        Test: assert result.dtype == np.uint16.
        """
        fake_array = np.zeros((4, 4, 3), dtype=np.uint16)
        mock_rawpy_module, _ = _make_mock_rawpy(fake_array)
        fake_path = tmp_path / "photo.dng"

        with patch.dict("sys.modules", {"rawpy": mock_rawpy_module}):
            result = decode_raw(fake_path, output_bps=16)

        assert result.dtype == np.uint16
        assert result.shape == (4, 4, 3)


# ---------------------------------------------------------------------------
# 3. decode_raw — rawpy absent
# ---------------------------------------------------------------------------


class TestDecodeRawMissingDependency:
    """decode_raw raises a clear, actionable RuntimeError when rawpy is absent."""

    def test_import_error_becomes_runtime_error(self, tmp_path: Path) -> None:
        """Missing rawpy raises RuntimeError with install guidance, not ImportError.

        Why: A bare ImportError/ModuleNotFoundError is a confusing failure mode
             for end users — the error must explain how to fix it.
        What: Removes "rawpy" from sys.modules and blocks its import; calls
              decode_raw(); expects RuntimeError mentioning "rawpy" and "uv sync".
        Test: pytest.raises(RuntimeError, match="rawpy"). Message also contains
              "uv sync".
        """
        fake_path = tmp_path / "photo.orf"

        # Setting sys.modules["rawpy"] = None forces Python's import machinery
        # to raise ImportError, exactly as it would if rawpy were not installed.
        with patch.dict("sys.modules", {"rawpy": None}):
            with pytest.raises(RuntimeError, match="rawpy") as exc_info:
                decode_raw(fake_path)

        assert "uv sync" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. decode_raw — real RAW file (integration, skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_decode_raw_real_file() -> None:
    """Real rawpy/LibRaw decode of a locally-supplied RAW file.

    Why: The rest of this module mocks rawpy entirely; this test exercises
         the real LibRaw decode path end-to-end. A real RAW file is tens of
         MB and camera-specific, so it is never committed to the repo —
         instead this test reads its path from an env var and is SKIPPED
         (not failed) when that var is unset or the path does not exist.
         Marked @pytest.mark.integration so it is collected-but-deselected
         under the default `make check` (addopts = "-m 'not integration'").
    What: Set XGEN_TEST_RAW_FILE=/path/to/photo.CR2 (or any supported RAW
          extension) and run `pytest -m integration tests/test_develop_raw.py`
          to exercise this test against a real file. Asserts decode_raw()
          returns a 3-channel uint16 array with a plausible non-zero size.
    Test: pytest -m integration -k test_decode_raw_real_file (with
          XGEN_TEST_RAW_FILE set) -> passes against real LibRaw output.
          Without the env var set -> skipped, never failed.
    """
    raw_file = os.environ.get(_REAL_RAW_FILE_ENV)
    if not raw_file:
        pytest.skip(f"{_REAL_RAW_FILE_ENV} not set — skipping real RAW decode test")
    raw_path = Path(raw_file)
    if not raw_path.exists():
        pytest.skip(f"{_REAL_RAW_FILE_ENV}={raw_path} does not exist — skipping")

    result = decode_raw(raw_path, output_bps=16)

    assert result.dtype == np.uint16
    assert result.ndim == 3
    assert result.shape[2] == 3
    assert result.shape[0] > 0
    assert result.shape[1] > 0
