"""Unit tests for the anatomy-guard detector connect/read timeout (issue #112).

Why: When the Ollama/moondream backend is down or hung, the detector must
     fast-fail within a short, configurable window so the guard degrades to its
     graceful skip instead of stalling every ~110 s generation past common 120 s
     automation timeouts.
What: Verifies the config default, that the timeout is threaded through
      AnatomyGuard → OllamaAnatomyDetector → urlopen, and that a real
      listening-but-silent endpoint fast-fails within the timeout.
Test: All offline; no Ollama, no models, no external network. The one socket
      test binds a local, silent listener on 127.0.0.1 and never responds.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from xgen.anatomy_guard import (
    _OLLAMA_DEFAULT_TIMEOUT,
    AnatomyGuard,
    OllamaAnatomyDetector,
)
from xgen.config import AppConfig


def _tiny_png(tmp_path: Path) -> Path:
    """Write a minimal PNG-header stub and return its path (detector reads bytes)."""
    p = tmp_path / "stub.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    return p


class TestTimeoutConfig:
    """The timeout is configurable and defaults to a short, sensible value."""

    def test_config_default_is_short(self) -> None:
        """AppConfig.anatomy_detector_timeout defaults to 5.0 s."""
        cfg = AppConfig(_env_file=None)
        assert cfg.anatomy_detector_timeout == 5.0

    def test_config_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """XGEN_ANATOMY_DETECTOR_TIMEOUT overrides the default."""
        monkeypatch.setenv("XGEN_ANATOMY_DETECTOR_TIMEOUT", "2.5")
        cfg = AppConfig(_env_file=None)
        assert cfg.anatomy_detector_timeout == 2.5

    def test_detector_default_matches_module_constant(self) -> None:
        """OllamaAnatomyDetector's default timeout is the short module constant."""
        detector = OllamaAnatomyDetector(model="moondream")
        assert detector._timeout == _OLLAMA_DEFAULT_TIMEOUT
        assert _OLLAMA_DEFAULT_TIMEOUT <= 5.0


class TestTimeoutThreading:
    """The configured timeout flows all the way to urlopen."""

    def test_guard_threads_timeout_into_lazy_detector(self) -> None:
        """AnatomyGuard(detector_timeout=…) builds a detector with that timeout."""
        guard = AnatomyGuard(detector=None, detector_timeout=3.0)
        detector = guard._get_detector("moondream")
        assert isinstance(detector, OllamaAnatomyDetector)
        assert detector._timeout == 3.0

    def test_detect_passes_timeout_to_urlopen(self, tmp_path: Path) -> None:
        """detect() calls urlopen with the detector's configured timeout."""
        detector = OllamaAnatomyDetector(model="moondream", timeout=1.25)
        image_path = _tiny_png(tmp_path)

        captured: dict[str, object] = {}

        def _fake_urlopen(req: object, timeout: float | None = None) -> object:
            captured["timeout"] = timeout
            # Fail after capturing so we do not need a full fake response.
            raise OSError("boom")

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            with pytest.raises(OSError):
                detector.detect(image_path)

        assert captured["timeout"] == 1.25


class TestFastFailOnUnreachableBackend:
    """A hung/silent backend fast-fails within the configured timeout."""

    def test_silent_endpoint_times_out_quickly(self, tmp_path: Path) -> None:
        """A listening-but-silent server makes detect() raise well within the old 30 s.

        Why: Reproduces the down/hung-backend case: the connection is accepted by
             the kernel backlog but no HTTP response ever arrives, so detect()
             must hit the short socket timeout instead of hanging.
        What: Binds a local listener that never accepts/responds, points the
              detector at it with a 0.5 s timeout, and asserts detect() raises an
              OSError-family error in comfortably under 5 s.
        """
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        try:
            detector = OllamaAnatomyDetector(
                model="moondream",
                base_url=f"http://127.0.0.1:{port}",
                timeout=0.5,
            )
            image_path = _tiny_png(tmp_path)

            start = time.monotonic()
            with pytest.raises(OSError):
                detector.detect(image_path)
            elapsed = time.monotonic() - start

            # Fast-fail: nowhere near the old 30 s default.
            assert elapsed < 5.0
        finally:
            listener.close()
