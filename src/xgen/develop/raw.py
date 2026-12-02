"""RAW file detection and decoding via rawpy/LibRaw.

Why: RAW camera files (CR2, NEF, ARW, DNG, RAF, ORF) require demosaicing and
     white-balance handling before they can be treated as ordinary RGB
     rasters. rawpy (a LibRaw binding) is the standard, offline-capable tool
     for this on Apple Silicon, but it is a heavy optional dependency that
     most xgen invocations (image/video generation) never touch — so it is
     imported lazily, inside decode_raw(), exactly like mflux is imported
     lazily inside generate(). This keeps `xflux --help` fast and lets smoke
     tests pass in environments where LibRaw is not installed.
What: RAW_EXTENSIONS lists the supported RAW container extensions. is_raw_path
      does a case-insensitive suffix check with no I/O. decode_raw opens a RAW
      file with rawpy, demosaics it with camera white balance and no
      auto-brightness (deterministic output), and returns a uint16 RGB array.
Test: is_raw_path("/x/IMG_0001.CR2") is True; is_raw_path("/x/photo.png") is
      False. decode_raw with rawpy mocked via sys.modules returns an array of
      the mocked shape/dtype and forwards output_bps to postprocess().
"""

from __future__ import annotations

import typing
from pathlib import Path
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

#: Supported RAW container extensions (case-insensitive match in is_raw_path).
RAW_EXTENSIONS: frozenset[str] = frozenset({".cr2", ".nef", ".arw", ".dng", ".raf", ".orf"})


def is_raw_path(path: str | Path) -> bool:
    """Return True when path has a recognised RAW file extension.

    Why: Callers (CLI, batch pipelines) need a cheap, offline way to decide
         whether a source file requires RAW decoding versus a plain Pillow
         open — this check does no I/O and never touches rawpy.
    What: Compares Path(path).suffix.lower() against RAW_EXTENSIONS.
    Test: is_raw_path("photo.NEF") is True; is_raw_path("photo.png") is False;
          is_raw_path(Path("a/b/photo.dng")) is True.
    """
    return Path(path).suffix.lower() in RAW_EXTENSIONS


@overload
def decode_raw(path: Path, *, output_bps: Literal[8] = 8) -> npt.NDArray[np.uint8]: ...
@overload
def decode_raw(path: Path, *, output_bps: Literal[16]) -> npt.NDArray[np.uint16]: ...
def decode_raw(
    path: Path, *, output_bps: int = 8
) -> npt.NDArray[np.uint8] | npt.NDArray[np.uint16]:
    """Decode a RAW file into a demosaiced RGB array via rawpy.

    Why: rawpy/LibRaw is the only offline, Apple-Silicon-friendly RAW decoder
         in the stack; importing it lazily here (never at module top-level)
         keeps `xflux --help` and all non-develop code paths free of the
         dependency, matching the mflux lazy-import convention. The rawpy
         return type is untyped (Any) — it is cast to the declared array type
         exactly once, at this single call-site boundary, so the Any never
         leaks into callers. The two @overload signatures let callers that
         pass a literal output_bps (8 or 16) get a precisely-typed return
         value instead of a lying "always uint16" annotation.
    What: Opens path with rawpy.imread(), demosaics with use_camera_wb=True
          and no_auto_bright=True (deterministic — no scene-dependent auto
          exposure), at the requested output_bps (8 or 16). rawpy.postprocess
          returns a uint8 array when output_bps=8 (the default) and a uint16
          array when output_bps=16 — the return dtype genuinely depends on
          output_bps, so the implementation casts to the matching type rather
          than unconditionally to uint16.
    Test: With rawpy mocked via sys.modules so imread(...).postprocess(...)
          returns a fake array: decode_raw(path) (output_bps=8, default)
          returns that array; decode_raw(path, output_bps=16) does too;
          postprocess is called with output_bps forwarded. With rawpy absent
          (ImportError), raises RuntimeError mentioning installation guidance.
    """
    try:
        import rawpy
    except ImportError as exc:
        raise RuntimeError(
            "rawpy (LibRaw binding) is required to decode RAW files but is not "
            "installed. Install it with: uv sync  (rawpy is a project "
            "dependency; if this still fails, LibRaw may lack a prebuilt wheel "
            "for this platform — see https://pypi.org/project/rawpy/ for "
            "platform support)."
        ) from exc

    raw_rgb: typing.Any = rawpy.imread(str(path)).postprocess(
        use_camera_wb=True,
        output_bps=output_bps,
        no_auto_bright=True,
    )

    # Single rawpy type boundary: cast the untyped rawpy result to the
    # declared numpy array type exactly once, branching on the requested
    # bit depth since rawpy's actual return dtype depends on output_bps.
    if output_bps == 16:
        return typing.cast("npt.NDArray[np.uint16]", raw_rgb)
    return typing.cast("npt.NDArray[np.uint8]", raw_rgb)
