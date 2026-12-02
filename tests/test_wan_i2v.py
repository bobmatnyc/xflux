"""Offline tests for Wan I2V model selection and pre-flight guard.

All tests are OFFLINE — no model downloads, no real subprocess, no network.
Popen is mocked where the code path reaches the subprocess; preflight tests
raise before any subprocess is spawned.

Coverage:
  G1. T2V path (no image_path) uses wan_model_dir in subprocess --model-dir.
  G2. I2V path (image_path set) uses wan_i2v_model_dir in subprocess --model-dir.
  P1. Missing I2V dir → RuntimeError message names the dir and XGEN_WAN_I2V_MODEL_DIR.
  P2. I2V dir exists, no config.json → preflight passes (tolerant).
  P3. I2V dir exists, config.json with no model_type key → preflight passes.
  P4. I2V dir exists, config.json model_type="i2v" → preflight passes.
  P5. I2V dir exists, config.json model_type="ti2v" → preflight passes.
  P6. I2V dir exists, config.json model_type="t2v" → RuntimeError mentions t2v.
  P7. model_type="T2V" (uppercase) → also RuntimeError (case-insensitive check).
  P8. I2V dir exists, config.json is malformed JSON → preflight passes (tolerant).
  C1. AppConfig().wan_i2v_model_dir default value is correct.
  C2. XGEN_WAN_I2V_MODEL_DIR env var overrides the default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from xgen.models import GenerationRequest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a snowy mountain at dawn",
        "output_dir": Path("/tmp/xgen-wan-i2v-test"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _capture_popen(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Patch subprocess.Popen to capture commands and create the output file.

    Why: Avoids real Wan generation while still exercising the full generate()
         path including model-dir selection and preflight.
    What: Records every command passed to Popen; creates the expected output MP4
          (read from --output-path) so the post-subprocess file-existence guard
          passes; returns a mock process that exits cleanly (poll() → 0).
    Test: Returns the list of captured command lists for assertion.
    """
    captured: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
        captured.append(list(cmd))
        idx = cmd.index("--output-path")
        Path(cmd[idx + 1]).touch()
        mock_proc = MagicMock()
        mock_proc.pid = 99999
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0
        return mock_proc

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    return captured


def _write_config(model_dir: Path, **fields: object) -> None:
    """Write a minimal Wan-style config.json to model_dir.

    Why: The preflight guard reads config.json to check model_type; tests need
         to create configs with specific model_type values without a real model.
    What: Serialises fields dict to JSON and writes to model_dir/config.json.
    Test: Pass model_type="t2v"; assert _check_i2v_preflight raises.
    """
    (model_dir / "config.json").write_text(json.dumps(fields), encoding="utf-8")


# ---------------------------------------------------------------------------
# G1. T2V (no image_path) uses wan_model_dir in subprocess --model-dir
# ---------------------------------------------------------------------------


class TestT2VUsesT2VModelDir:
    """T2V path (no image_path) sends wan_model_dir as --model-dir to the subprocess."""

    def test_t2v_model_dir_in_cmd(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Plain T2V generate() passes model_dir as --model-dir.

        Why: Verifies the model-dir selection does not accidentally apply I2V dir
             when no image is provided.
        What: Instantiate WanVideoGenerator with distinct t2v and i2v dirs;
              generate with no image_path; assert --model-dir in cmd is t2v dir.
        Test: cmd[model_dir_idx + 1] == str(t2v_dir).
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch)
        t2v_dir = tmp_path / "t2v"
        t2v_dir.mkdir()
        i2v_dir = tmp_path / "i2v"
        i2v_dir.mkdir()

        gen = WanVideoGenerator(
            model_dir=str(t2v_dir),
            i2v_model_dir=str(i2v_dir),
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TAG",
        )
        req = _make_req(output_dir=tmp_path)  # no image_path → T2V
        gen.generate(req)

        cmd = captured[0]
        assert "--model-dir" in cmd, f"--model-dir missing from cmd:\n{cmd}"
        idx = cmd.index("--model-dir")
        assert cmd[idx + 1] == str(t2v_dir), (
            f"Expected T2V model dir {t2v_dir!r}; got {cmd[idx + 1]!r}"
        )


# ---------------------------------------------------------------------------
# G2. I2V (image_path set) uses wan_i2v_model_dir in subprocess --model-dir
# ---------------------------------------------------------------------------


class TestI2VUsesI2VModelDir:
    """I2V path (image_path set) sends wan_i2v_model_dir as --model-dir to subprocess."""

    def test_i2v_model_dir_in_cmd_when_image_provided(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """I2V generate() passes i2v_model_dir as --model-dir.

        Why: Verifies the automatic model-dir switch for I2V.  The I2V model is
             distinct from the T2V model and must appear in --model-dir when
             --image is provided.
        What: Instantiate WanVideoGenerator with distinct t2v and i2v dirs;
              generate with image_path set; assert --model-dir in cmd is i2v dir.
        Test: cmd[model_dir_idx + 1] == str(i2v_dir).
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch)
        t2v_dir = tmp_path / "t2v"
        t2v_dir.mkdir()
        i2v_dir = tmp_path / "i2v"
        i2v_dir.mkdir()

        gen = WanVideoGenerator(
            model_dir=str(t2v_dir),
            i2v_model_dir=str(i2v_dir),  # exists, no config.json → preflight passes
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TAG",
        )
        req = _make_req(output_dir=tmp_path, image_path="/path/to/photo.png")
        gen.generate(req)

        cmd = captured[0]
        assert "--model-dir" in cmd, f"--model-dir missing from cmd:\n{cmd}"
        idx = cmd.index("--model-dir")
        assert cmd[idx + 1] == str(i2v_dir), (
            f"Expected I2V model dir {i2v_dir!r}; got {cmd[idx + 1]!r}"
        )

    def test_i2v_model_dir_not_t2v_dir_in_cmd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--model-dir for I2V is the i2v dir, NOT the t2v dir.

        Why: Confirms the T2V dir is excluded when image_path is set; using the
             T2V model for I2V crashes with an opaque GPU error.
        What: Capture --model-dir value; assert it is not the t2v dir.
        Test: cmd[model_dir_idx + 1] != str(t2v_dir).
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch)
        t2v_dir = tmp_path / "t2v"
        t2v_dir.mkdir()
        i2v_dir = tmp_path / "i2v"
        i2v_dir.mkdir()

        gen = WanVideoGenerator(
            model_dir=str(t2v_dir),
            i2v_model_dir=str(i2v_dir),
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TAG",
        )
        req = _make_req(output_dir=tmp_path, image_path="/path/to/photo.png")
        gen.generate(req)

        cmd = captured[0]
        idx = cmd.index("--model-dir")
        assert cmd[idx + 1] != str(t2v_dir), (
            f"T2V dir should NOT be passed as --model-dir during I2V; got {cmd[idx + 1]!r}"
        )


# ---------------------------------------------------------------------------
# P1. Missing I2V dir → RuntimeError with actionable message
# ---------------------------------------------------------------------------


class TestPreflight_MissingDir:
    """_check_i2v_preflight raises RuntimeError when the I2V dir does not exist."""

    def test_missing_dir_raises_runtime_error(self, tmp_path: Path) -> None:
        """Non-existent i2v_model_dir raises RuntimeError before subprocess launch.

        Why: The missing-dir RuntimeError is the primary user-facing guard
             replacing the cryptic GPU-timeout crash from feeding images to a T2V.
        What: Pass a path that does not exist; assert RuntimeError raised.
        Test: RuntimeError raised (no subprocess involved).
        """
        from xgen.generators.video import _check_i2v_preflight

        missing = tmp_path / "does-not-exist"
        with pytest.raises(RuntimeError):
            _check_i2v_preflight(missing)

    def test_missing_dir_error_names_the_path(self, tmp_path: Path) -> None:
        """RuntimeError message names the missing I2V directory path.

        Why: Users need to know WHICH path is expected so they can create it or
             set XGEN_WAN_I2V_MODEL_DIR correctly.
        What: Assert the path string appears in the error message.
        Test: str(missing) in error message.
        """
        from xgen.generators.video import _check_i2v_preflight

        missing = tmp_path / "my-missing-i2v-model"
        with pytest.raises(RuntimeError, match=str(missing)):
            _check_i2v_preflight(missing)

    def test_missing_dir_error_mentions_xgen_env_var(self, tmp_path: Path) -> None:
        """RuntimeError message tells the user about XGEN_WAN_I2V_MODEL_DIR.

        Why: Without the env var hint the user may not know how to redirect xgen
             to a different model directory.
        What: Assert "XGEN_WAN_I2V_MODEL_DIR" appears in the error message.
        Test: "XGEN_WAN_I2V_MODEL_DIR" in str(exc_info.value).
        """
        from xgen.generators.video import _check_i2v_preflight

        missing = tmp_path / "does-not-exist"
        with pytest.raises(RuntimeError) as exc_info:
            _check_i2v_preflight(missing)
        assert "XGEN_WAN_I2V_MODEL_DIR" in str(exc_info.value), (
            f"Expected XGEN_WAN_I2V_MODEL_DIR in error; got:\n{exc_info.value}"
        )

    def test_generate_raises_before_popen_when_i2v_dir_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WanVideoGenerator.generate() raises RuntimeError before spawning subprocess.

        Why: The preflight must fire before any subprocess is launched so no GPU
             memory or time is consumed.
        What: Set i2v_model_dir to a non-existent path; capture Popen calls;
              assert RuntimeError raised and Popen was NOT called.
        Test: RuntimeError raised; captured Popen list is empty.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch)

        gen = WanVideoGenerator(
            model_dir=str(tmp_path),
            i2v_model_dir=str(tmp_path / "missing-i2v"),
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TAG",
        )
        req = _make_req(output_dir=tmp_path, image_path="/some/image.png")

        with pytest.raises(RuntimeError):
            gen.generate(req)

        assert captured == [], "Popen must NOT be called when preflight raises"


# ---------------------------------------------------------------------------
# P2. I2V dir exists, no config.json → preflight passes (tolerant)
# ---------------------------------------------------------------------------


class TestPreflight_NoConfigJson:
    """_check_i2v_preflight is tolerant when config.json is absent."""

    def test_no_config_json_does_not_raise(self, tmp_path: Path) -> None:
        """Existing dir with no config.json passes preflight without error.

        Why: Some model formats or in-progress downloads may not yet have a
             config.json; a missing file must be tolerated, not hard-failed.
        What: Pass an empty tmp dir; assert no exception raised.
        Test: _check_i2v_preflight(tmp_path) returns None without raising.
        """
        from xgen.generators.video import _check_i2v_preflight

        # tmp_path exists but has no config.json — should be tolerated.
        _check_i2v_preflight(tmp_path)  # must not raise


# ---------------------------------------------------------------------------
# P3. I2V dir exists, config.json with no model_type key → preflight passes
# ---------------------------------------------------------------------------


class TestPreflight_MissingModelTypeKey:
    """_check_i2v_preflight is tolerant when config.json has no model_type key."""

    def test_missing_model_type_key_does_not_raise(self, tmp_path: Path) -> None:
        """config.json without model_type key passes preflight.

        Why: The model_type key may not be present in all config.json schemas;
             absence is not evidence of the wrong model type.
        What: Write config.json with other fields but no model_type; assert no error.
        Test: No exception raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, sample_fps=16, model_name="WanI2V")
        _check_i2v_preflight(tmp_path)  # must not raise


# ---------------------------------------------------------------------------
# P4. config.json model_type="i2v" → preflight passes
# ---------------------------------------------------------------------------


class TestPreflight_I2VModelType:
    """_check_i2v_preflight passes when model_type == "i2v"."""

    def test_model_type_i2v_does_not_raise(self, tmp_path: Path) -> None:
        """model_type="i2v" is a valid I2V model type; preflight must pass.

        Why: Explicitly accepting "i2v" is the positive case the guard is designed
             to allow.
        What: Write config.json with model_type="i2v"; assert no error.
        Test: No exception raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="i2v", sample_fps=16)
        _check_i2v_preflight(tmp_path)  # must not raise


# ---------------------------------------------------------------------------
# P5. config.json model_type="ti2v" → preflight passes
# ---------------------------------------------------------------------------


class TestPreflight_TI2VModelType:
    """_check_i2v_preflight passes when model_type == "ti2v"."""

    def test_model_type_ti2v_does_not_raise(self, tmp_path: Path) -> None:
        """model_type="ti2v" (text+image-to-video) is also valid; preflight must pass.

        Why: Some Wan model variants use "ti2v" to signal combined T2V + I2V
             capability; this must not be rejected.
        What: Write config.json with model_type="ti2v"; assert no error.
        Test: No exception raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="ti2v", sample_fps=16)
        _check_i2v_preflight(tmp_path)  # must not raise


# ---------------------------------------------------------------------------
# P6. config.json model_type="t2v" → RuntimeError
# ---------------------------------------------------------------------------


class TestPreflight_T2VModelType:
    """_check_i2v_preflight raises RuntimeError when model_type == "t2v"."""

    def test_model_type_t2v_raises_runtime_error(self, tmp_path: Path) -> None:
        """model_type="t2v" triggers a hard RuntimeError.

        Why: A T2V model fed an image crashes with an opaque GPU error; the guard
             converts this into an immediate, user-friendly error at the xgen level.
        What: Write config.json with model_type="t2v"; assert RuntimeError raised.
        Test: RuntimeError raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="t2v", sample_fps=16)
        with pytest.raises(RuntimeError):
            _check_i2v_preflight(tmp_path)

    def test_model_type_t2v_error_mentions_t2v(self, tmp_path: Path) -> None:
        """RuntimeError message mentions 't2v' so the user knows what was found.

        Why: The error must be actionable — users need to know the model at the
             path is a T2V model so they can find the correct I2V model.
        What: Assert "t2v" (case-insensitive) in error message.
        Test: "t2v" in str(exc_info.value).lower().
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="t2v")
        with pytest.raises(RuntimeError) as exc_info:
            _check_i2v_preflight(tmp_path)
        assert "t2v" in str(exc_info.value).lower(), (
            f"Error should mention 't2v'; got:\n{exc_info.value}"
        )

    def test_model_type_t2v_error_mentions_env_var(self, tmp_path: Path) -> None:
        """RuntimeError for t2v model_type mentions XGEN_WAN_I2V_MODEL_DIR.

        Why: Users need the env var name to redirect xgen to the correct I2V model.
        What: Assert "XGEN_WAN_I2V_MODEL_DIR" in error message.
        Test: "XGEN_WAN_I2V_MODEL_DIR" in str(exc_info.value).
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="t2v")
        with pytest.raises(RuntimeError) as exc_info:
            _check_i2v_preflight(tmp_path)
        assert "XGEN_WAN_I2V_MODEL_DIR" in str(exc_info.value), (
            f"Error should mention XGEN_WAN_I2V_MODEL_DIR; got:\n{exc_info.value}"
        )

    def test_generate_raises_before_popen_for_t2v_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WanVideoGenerator.generate() raises RuntimeError before Popen for t2v model.

        Why: Confirms the preflight fires even when the dir exists; only the
             model_type check catches this case.
        What: Write t2v config.json in i2v_dir; set image_path; capture Popen;
              assert RuntimeError raised and Popen was NOT called.
        Test: RuntimeError raised; captured == [].
        """
        from xgen.generators.video import WanVideoGenerator

        t2v_as_i2v_dir = tmp_path / "wrong-model"
        t2v_as_i2v_dir.mkdir()
        _write_config(t2v_as_i2v_dir, model_type="t2v")

        captured = _capture_popen(monkeypatch)

        gen = WanVideoGenerator(
            model_dir=str(tmp_path),
            i2v_model_dir=str(t2v_as_i2v_dir),
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TAG",
        )
        req = _make_req(output_dir=tmp_path, image_path="/some/photo.jpg")

        with pytest.raises(RuntimeError, match="t2v"):
            gen.generate(req)

        assert captured == [], "Popen must NOT be called when preflight raises for t2v model"


# ---------------------------------------------------------------------------
# P7. model_type="T2V" (uppercase) → RuntimeError (case-insensitive)
# ---------------------------------------------------------------------------


class TestPreflight_T2VUppercase:
    """_check_i2v_preflight treats 'T2V' as 't2v' (case-insensitive check)."""

    def test_model_type_uppercase_T2V_raises(self, tmp_path: Path) -> None:
        """model_type="T2V" raises RuntimeError (same as lowercase "t2v").

        Why: JSON values can be inconsistently cased; the guard must catch both.
        What: Write config.json with model_type="T2V"; assert RuntimeError.
        Test: RuntimeError raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        _write_config(tmp_path, model_type="T2V")
        with pytest.raises(RuntimeError):
            _check_i2v_preflight(tmp_path)


# ---------------------------------------------------------------------------
# P8. Malformed config.json → preflight passes (tolerant)
# ---------------------------------------------------------------------------


class TestPreflight_MalformedConfig:
    """_check_i2v_preflight is tolerant of unparseable config.json."""

    def test_malformed_json_does_not_raise(self, tmp_path: Path) -> None:
        """Malformed config.json passes preflight; let the subprocess try.

        Why: A corrupt or partial download of config.json must not block xgen
             from attempting generation; the subprocess provides its own error.
        What: Write invalid JSON to config.json; assert no exception raised.
        Test: No exception raised.
        """
        from xgen.generators.video import _check_i2v_preflight

        (tmp_path / "config.json").write_text("{invalid json{{", encoding="utf-8")
        _check_i2v_preflight(tmp_path)  # must not raise


# ---------------------------------------------------------------------------
# C1. AppConfig().wan_i2v_model_dir default value
# ---------------------------------------------------------------------------


class TestConfigDefault:
    """AppConfig.wan_i2v_model_dir default is <hf_home>/wan-i2v-14b."""

    def test_default_i2v_model_dir(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AppConfig().wan_i2v_model_dir equals the expected default path.

        Why: The default must match the location where the I2V model is being
             downloaded; a wrong default silently breaks I2V on a fresh install.
        What: Clear XGEN_WAN_I2V_MODEL_DIR, set XGEN_HF_HOME; instantiate
              AppConfig without .env; assert wan_i2v_model_dir.
        Test: config.wan_i2v_model_dir == Path("/models/hf/wan-i2v-14b").
        """
        from xgen.config import AppConfig

        monkeypatch.delenv("XGEN_WAN_I2V_MODEL_DIR", raising=False)
        monkeypatch.setenv("XGEN_HF_HOME", "/models/hf")
        config = AppConfig(_env_file=None)  # type: ignore[call-arg]
        assert config.wan_i2v_model_dir == Path("/models/hf/wan-i2v-14b"), (
            f"Expected default I2V model dir; got {config.wan_i2v_model_dir!r}"
        )


# ---------------------------------------------------------------------------
# C2. XGEN_WAN_I2V_MODEL_DIR env var overrides the default
# ---------------------------------------------------------------------------


class TestConfigEnvOverride:
    """XGEN_WAN_I2V_MODEL_DIR env var overrides AppConfig.wan_i2v_model_dir."""

    def test_env_var_overrides_default(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Setting XGEN_WAN_I2V_MODEL_DIR changes wan_i2v_model_dir.

        Why: Users on machines with different disk layouts must be able to redirect
             xgen to their I2V model directory without editing source code.
        What: Monkeypatch XGEN_WAN_I2V_MODEL_DIR to tmp_path; instantiate AppConfig;
              assert wan_i2v_model_dir == tmp_path.
        Test: config.wan_i2v_model_dir == tmp_path.
        """
        from xgen.config import AppConfig

        monkeypatch.setenv("XGEN_WAN_I2V_MODEL_DIR", str(tmp_path))
        config = AppConfig()
        assert config.wan_i2v_model_dir == tmp_path, (
            f"Expected {tmp_path!r} from env var; got {config.wan_i2v_model_dir!r}"
        )


class TestWanGeneratorConfigPaths:
    """WanVideoGenerator reads model paths from AppConfig when not explicitly passed.

    Why: The orchestrator passes config rather than threading individual paths;
         hardcoded defaults in __init__ would ignore XGEN_WAN_MODEL_DIR etc.
    What: Validates priority: explicit arg > config > built-in default.
    Test: See individual test methods below.
    """

    def test_explicit_model_dir_wins_over_config(self, tmp_path: Path) -> None:
        """Explicit model_dir arg overrides config.wan_model_dir.

        Why: Callers who already resolved the path should not be overridden.
        What: Pass model_dir="/explicit" and config with different wan_model_dir;
              assert self.model_dir == "/explicit".
        Test: gen.model_dir == "/explicit".
        """
        from xgen.config import AppConfig
        from xgen.generators.video import WanVideoGenerator

        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(model_dir="/explicit", config=config)
        assert gen.model_dir == "/explicit"

    def test_config_model_dir_used_when_no_explicit_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """config.wan_model_dir is used when model_dir arg is None.

        Why: The orchestrator passes only config; without this fix the hardcoded
             default path would be used regardless of XGEN_WAN_MODEL_DIR.
        What: Set XGEN_WAN_MODEL_DIR env var; instantiate AppConfig; pass only
              config to WanVideoGenerator; assert gen.model_dir == env path.
        Test: gen.model_dir == str(tmp_path).
        """
        from xgen.config import AppConfig
        from xgen.generators.video import WanVideoGenerator

        monkeypatch.setenv("XGEN_WAN_MODEL_DIR", str(tmp_path))
        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(config=config)
        assert gen.model_dir == str(tmp_path), f"Expected {tmp_path!r}; got {gen.model_dir!r}"

    def test_config_i2v_model_dir_used_when_no_explicit_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """config.wan_i2v_model_dir is used when i2v_model_dir arg is None.

        Why: Same rationale as T2V model path — orchestrator should not need
             to thread I2V path separately when config already has it.
        What: Set XGEN_WAN_I2V_MODEL_DIR; assert gen.i2v_model_dir reads from config.
        Test: gen.i2v_model_dir == str(tmp_path).
        """
        from xgen.config import AppConfig
        from xgen.generators.video import WanVideoGenerator

        monkeypatch.setenv("XGEN_WAN_I2V_MODEL_DIR", str(tmp_path))
        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(config=config)
        assert gen.i2v_model_dir == str(tmp_path), (
            f"Expected {tmp_path!r}; got {gen.i2v_model_dir!r}"
        )

    def test_config_wan_python_used_when_no_explicit_arg(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """config.wan_python_venv is used when wan_python arg is None.

        Why: The venv path varies across machines; XGEN_WAN_PYTHON_VENV lets
             users set it once and have all generators pick it up automatically.
        What: Set XGEN_WAN_PYTHON_VENV; instantiate AppConfig; pass only config;
              assert gen._wan_python reads from config.
        Test: gen._wan_python == "/custom/python".
        """
        from xgen.config import AppConfig
        from xgen.generators.video import WanVideoGenerator

        monkeypatch.setenv("XGEN_WAN_PYTHON_VENV", "/custom/python")
        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(config=config)
        assert gen._wan_python == "/custom/python", (
            f"Expected '/custom/python'; got {gen._wan_python!r}"
        )

    def test_explicit_i2v_model_dir_wins_over_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit i2v_model_dir arg overrides config.wan_i2v_model_dir.

        Why: Explicit always wins per the priority contract.
        What: Pass i2v_model_dir="/explicit-i2v" and config with different value;
              assert gen.i2v_model_dir == "/explicit-i2v".
        Test: gen.i2v_model_dir == "/explicit-i2v".
        """
        from xgen.config import AppConfig
        from xgen.generators.video import WanVideoGenerator

        monkeypatch.setenv("XGEN_WAN_I2V_MODEL_DIR", str(tmp_path))
        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(i2v_model_dir="/explicit-i2v", config=config)
        assert gen.i2v_model_dir == "/explicit-i2v"
