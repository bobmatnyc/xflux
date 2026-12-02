"""Unit tests for shared model path configuration and apply_model_env.

All tests are offline — no model downloads, no network access, no subprocess
execution beyond explicit mocks. Covers:
  - apply_model_env sets os.environ["HF_HOME"] from config
  - apply_model_env is idempotent on repeated calls
  - AppConfig.hf_home default and XGEN_HF_HOME env-var override
  - AppConfig.wan_model_dir default and XGEN_WAN_MODEL_DIR env-var override
  - WanVideoGenerator uses the path supplied from config.wan_model_dir
  - WanVideoGenerator result fps is 16 (not 24)
  - Wan backend CLI defaults to 480x272 resolution
  - mflux backend CLI keeps 1152x1536 default
  - --frames and --steps are forwarded to the Wan subprocess
  - No "Wan2.7" appears in CLI help text
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.config import AppConfig, apply_model_env
from xgen.models import GenerationRequest, VideoResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs.

    Why: Avoids repeating boilerplate across tests.
    What: Merges sensible defaults with caller-supplied overrides.
    Test: This is a helper — tested indirectly by all tests that use it.
    """
    defaults: dict[str, Any] = {
        "prompt": "a red fox in a snowy forest",
        "output_dir": Path("/tmp/xgen-model-path-test"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


# ---------------------------------------------------------------------------
# apply_model_env: sets HF_HOME
# ---------------------------------------------------------------------------


class TestApplyModelEnv:
    """apply_model_env exports config.hf_home as HF_HOME in the process env."""

    def test_sets_hf_home_when_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HF_HOME is written when not previously set.

        Why: Ensures generation always resolves to the shared HF cache even when
             the user's shell has not exported HF_HOME.
        What: Clears HF_HOME; calls apply_model_env(cfg); asserts value is set.
        Test: os.environ["HF_HOME"] == str(cfg.hf_home) after the call.
        """
        monkeypatch.delenv("HF_HOME", raising=False)
        cfg = AppConfig(hf_home=Path("/fake/hf_home"))
        apply_model_env(cfg)
        assert os.environ["HF_HOME"] == "/fake/hf_home"

    def test_sets_hf_home_when_pointing_elsewhere(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HF_HOME is overwritten when it currently points at a different path.

        Why: The ambient shell might have HF_HOME set to a different cache;
             xgen must redirect it to the shared directory for determinism.
        What: Sets HF_HOME to a different path; calls apply_model_env; asserts
              the value changed to the config path.
        Test: os.environ["HF_HOME"] == str(cfg.hf_home) after the call.
        """
        monkeypatch.setenv("HF_HOME", "/some/other/cache")
        cfg = AppConfig(hf_home=Path("/fake/hf_home"))
        apply_model_env(cfg)
        assert os.environ["HF_HOME"] == "/fake/hf_home"

    def test_is_idempotent_on_second_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Calling apply_model_env twice leaves HF_HOME at the same value.

        Why: CLI startup calls this at module level; guard against accidental
             double-application causing unexpected side effects.
        What: Clears HF_HOME; calls apply_model_env twice; asserts value matches.
        Test: os.environ["HF_HOME"] unchanged after second call.
        """
        monkeypatch.delenv("HF_HOME", raising=False)
        cfg = AppConfig(hf_home=Path("/fake/hf_home"))
        apply_model_env(cfg)
        apply_model_env(cfg)
        assert os.environ["HF_HOME"] == "/fake/hf_home"

    def test_no_op_when_already_correct(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """apply_model_env is a no-op when HF_HOME already equals the config value.

        Why: Avoids unnecessary os.environ mutations when the shell already
             exports the right path (e.g. when HF_HOME is inherited from mgen).
        What: Pre-sets HF_HOME to the config value; calls apply_model_env;
              asserts the value is unchanged.
        Test: os.environ["HF_HOME"] == "/fake/hf_home" before and after.
        """
        monkeypatch.setenv("HF_HOME", "/fake/hf_home")
        cfg = AppConfig(hf_home=Path("/fake/hf_home"))
        apply_model_env(cfg)
        assert os.environ["HF_HOME"] == "/fake/hf_home"


# ---------------------------------------------------------------------------
# AppConfig: hf_home defaults and env-var override
# ---------------------------------------------------------------------------


class TestHfHomeConfig:
    """AppConfig.hf_home defaults and XGEN_HF_HOME override."""

    def test_default_hf_home(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """hf_home defaults to the standard Hugging Face cache location.

        Why: The default must reuse an existing Hugging Face model cache so
             xgen never re-downloads weights.
        What: Clears XGEN_HF_HOME and HF_HOME, points HOME at tmp_path;
              asserts hf_home is ~/.cache/huggingface. With HF_HOME set,
              asserts hf_home follows it.
        Test: cfg.hf_home == tmp_path / ".cache/huggingface"; then HF_HOME wins.
        """
        monkeypatch.delenv("XGEN_HF_HOME", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.hf_home == tmp_path / ".cache" / "huggingface"
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.hf_home == tmp_path / "hf"

    def test_hf_home_is_path_instance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """hf_home is a Path, not a raw string.

        Why: Path lets callers use / operator without explicit casting.
        What: Asserts isinstance(cfg.hf_home, Path).
        Test: isinstance check.
        """
        monkeypatch.delenv("XGEN_HF_HOME", raising=False)
        cfg = AppConfig()
        assert isinstance(cfg.hf_home, Path)

    def test_hf_home_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """XGEN_HF_HOME env var overrides the default hf_home.

        Why: Operators on different machines can redirect the cache without
             touching source code.
        What: Sets XGEN_HF_HOME=/custom/hf; asserts cfg.hf_home picks it up.
        Test: cfg.hf_home == Path("/custom/hf").
        """
        monkeypatch.setenv("XGEN_HF_HOME", "/custom/hf")
        cfg = AppConfig()
        assert cfg.hf_home == Path("/custom/hf")


# ---------------------------------------------------------------------------
# AppConfig: wan_model_dir defaults and env-var override
# ---------------------------------------------------------------------------


class TestWanModelDirConfig:
    """AppConfig.wan_model_dir defaults and XGEN_WAN_MODEL_DIR override."""

    def test_default_wan_model_dir(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """wan_model_dir defaults to <hf_home>/wan-t2v-1.3b.

        Why: Phantom-Wan-1.3B (mlx-community) is the pre-converted MLX model
             used for Wan T2V — weights are in safetensors format and
             compatible with mlx-video's Wan2.1 substrate without any
             PyTorch/conversion step. It sits under the configured HF home.
        What: Clears XGEN_WAN_MODEL_DIR; sets XGEN_HF_HOME; asserts default value.
        Test: cfg.wan_model_dir == Path("/models/hf/wan-t2v-1.3b").
        """
        monkeypatch.delenv("XGEN_WAN_MODEL_DIR", raising=False)
        monkeypatch.setenv("XGEN_HF_HOME", "/models/hf")
        cfg = AppConfig(_env_file=None)  # type: ignore[call-arg]
        assert cfg.wan_model_dir == Path("/models/hf/wan-t2v-1.3b")

    def test_wan_model_dir_is_path_instance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """wan_model_dir is a Path, not a raw string.

        Why: Type safety — callers use / operator on wan_model_dir without casting.
        What: Asserts isinstance(cfg.wan_model_dir, Path).
        Test: isinstance check.
        """
        monkeypatch.delenv("XGEN_WAN_MODEL_DIR", raising=False)
        cfg = AppConfig()
        assert isinstance(cfg.wan_model_dir, Path)

    def test_wan_model_dir_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """XGEN_WAN_MODEL_DIR env var overrides the default wan_model_dir.

        Why: Machines with weights at a non-standard location can configure
             this without code changes.
        What: Sets XGEN_WAN_MODEL_DIR=/alt/wan; asserts cfg.wan_model_dir picks it up.
        Test: cfg.wan_model_dir == Path("/alt/wan").
        """
        monkeypatch.setenv("XGEN_WAN_MODEL_DIR", "/alt/wan")
        cfg = AppConfig()
        assert cfg.wan_model_dir == Path("/alt/wan")


# ---------------------------------------------------------------------------
# WanVideoGenerator: uses config.wan_model_dir
# ---------------------------------------------------------------------------


class TestWanGeneratorUsesConfigPath:
    """WanVideoGenerator passes config.wan_model_dir to the subprocess."""

    def test_wan_model_dir_appears_in_subprocess_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The path from config.wan_model_dir appears as --model-dir in the command.

        Why: Verifies the end-to-end wiring from config to subprocess without
             running any real generation or downloading weights.
        What: Builds an AppConfig with a known wan_model_dir; passes it to
              WanVideoGenerator; mocks subprocess.Popen to capture args;
              asserts the config path appears in the captured command.
        Test: str(cfg.wan_model_dir) in captured_cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        cfg = AppConfig(wan_model_dir=Path("/custom/wan/model/dir"))

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            """Capture the command and create the expected output file."""
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        # Instantiate exactly as cli.py does: pass config.wan_model_dir directly.
        gen = WanVideoGenerator(model_dir=cfg.wan_model_dir, wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "/custom/wan/model/dir" in captured_cmd, (
            f"Expected '/custom/wan/model/dir' in subprocess args, got: {captured_cmd}"
        )

    def test_wan_generator_accepts_path_type(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WanVideoGenerator accepts a Path object for model_dir without error.

        Why: cli.py passes config.wan_model_dir (a Path) directly; the constructor
             must not reject it with a type error.
        What: Passes a Path object as model_dir; verifies it is used in the command.
        Test: No TypeError; "--model-dir" followed by the path str in the command.
        """
        from xgen.generators.video import WanVideoGenerator

        model_path = Path("/test/wan/path")
        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=model_path, wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        model_dir_idx = captured_cmd.index("--model-dir")
        assert captured_cmd[model_dir_idx + 1] == "/test/wan/path", (
            f"Expected '--model-dir /test/wan/path' in command, got: {captured_cmd}"
        )

    def test_wan_generator_default_fallback_uses_shared_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """WanVideoGenerator fallback default comes from the AppConfig defaults.

        Why: When instantiated without model_dir or config, the generator must
             point at the same Phantom-Wan-1.3B directory AppConfig resolves.
        What: Points XGEN_HOME at an empty tmp dir (no .env), sets XGEN_HF_HOME;
              instantiates WanVideoGenerator with no model_dir; asserts
              self.model_dir is <hf_home>/wan-t2v-1.3b.
        Test: gen.model_dir == "/models/hf/wan-t2v-1.3b".
        """
        from xgen.generators.video import WanVideoGenerator

        monkeypatch.setenv("XGEN_HOME", str(tmp_path))
        monkeypatch.delenv("XGEN_WAN_MODEL_DIR", raising=False)
        monkeypatch.setenv("XGEN_HF_HOME", "/models/hf")
        gen = WanVideoGenerator(wan_python="/nonexistent")
        assert gen.model_dir == "/models/hf/wan-t2v-1.3b", (
            f"Default model_dir should point at shared Wan weights, got: {gen.model_dir}"
        )

    def test_wan_generator_mock_not_called(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Confirm no real subprocess is spawned when Popen is mocked.

        Why: Regression guard — ensures the mock is wired correctly and no
             real Wan model invocation slips through.
        What: Replaces subprocess.Popen with a MagicMock that creates the
              output file; asserts mock was called exactly once.
        Test: mock_popen.call_count == 1.
        """
        from xgen.generators.video import WanVideoGenerator

        mock_popen = MagicMock()

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            mock_popen(cmd, **kwargs)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any/path"), wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert mock_popen.call_count == 1


# ---------------------------------------------------------------------------
# WanVideoGenerator: fps is 16 (not 24)
# ---------------------------------------------------------------------------


class TestWanResultFps:
    """WanVideoGenerator.generate() returns VideoResult with fps=16."""

    def test_wan_fps_is_16(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """VideoResult.fps is 16 when no config.json is present (default fallback).

        Why: Wan2.1 1.3B outputs at 16 fps (sample_fps in model config.json);
             hardcoding 24 was wrong and misleading.
        What: Instantiate WanVideoGenerator with a non-existent model_dir so
              config.json falls back; assert result.fps == 16.
        Test: result.fps == 16.
        """
        from xgen.generators.video import WanVideoGenerator

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/nonexistent/model"), wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert result.fps == 16, f"Expected fps=16 for Wan backend; got fps={result.fps}"

    def test_wan_fps_reads_from_config_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """VideoResult.fps matches sample_fps in model config.json.

        Why: Validates the config.json reading path, not just the fallback.
        What: Write a config.json with sample_fps=16 to a tmp model_dir;
              assert result.fps == 16.
        Test: result.fps == 16 (read from config.json).
        """
        import json  # noqa: PLC0415

        from xgen.generators.video import WanVideoGenerator

        model_dir = tmp_path / "fake_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"sample_fps": 16}))

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        output_dir = tmp_path / "output"
        gen = WanVideoGenerator(model_dir=model_dir, wan_python="/nonexistent")
        req = _make_req(output_dir=output_dir)
        result = gen.generate(req)

        assert result.fps == 16, f"Expected fps=16 from config.json; got fps={result.fps}"


# ---------------------------------------------------------------------------
# WanVideoGenerator: --num-frames and --steps forwarded to subprocess
# ---------------------------------------------------------------------------


class TestWanSubprocessArgs:
    """WanVideoGenerator passes num_frames and optional steps to the subprocess."""

    def test_num_frames_appears_in_subprocess_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--num-frames with the configured value appears in the Wan subprocess command.

        Why: Users must be able to reduce Wan generation cost by lowering frames.
        What: Instantiate WanVideoGenerator(num_frames=41); assert '--num-frames'
              and '41' appear in the captured subprocess command.
        Test: '--num-frames' and '41' in captured_cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any"), wan_python="/nonexistent", num_frames=41)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--num-frames" in captured_cmd, (
            f"Expected '--num-frames' in subprocess args; got: {captured_cmd}"
        )
        nf_idx = captured_cmd.index("--num-frames")
        assert captured_cmd[nf_idx + 1] == "41", (
            f"Expected '--num-frames 41'; got '--num-frames {captured_cmd[nf_idx + 1]}'"
        )

    def test_steps_appears_in_subprocess_args_when_specified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--steps appears in the Wan subprocess command when steps is set.

        Why: Users can reduce Wan generation time by lowering diffusion step count.
        What: Instantiate WanVideoGenerator(steps=25); assert '--steps' and '25'
              appear in the captured subprocess command.
        Test: '--steps' followed by '25' in captured_cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any"), wan_python="/nonexistent", steps=25)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--steps" in captured_cmd, (
            f"Expected '--steps' in subprocess args; got: {captured_cmd}"
        )
        steps_idx = captured_cmd.index("--steps")
        assert captured_cmd[steps_idx + 1] == "25", (
            f"Expected '--steps 25'; got '--steps {captured_cmd[steps_idx + 1]}'"
        )

    def test_steps_absent_from_subprocess_when_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--steps is NOT passed to the Wan subprocess when steps=None.

        Why: Omitting --steps lets the model use its config.json default (50 steps);
             explicitly passing --steps None would be a subprocess error.
        What: Instantiate WanVideoGenerator(steps=None); assert '--steps' does NOT
              appear in the captured subprocess command.
        Test: '--steps' not in captured_cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any"), wan_python="/nonexistent", steps=None)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--steps" not in captured_cmd, (
            f"Expected '--steps' to be absent when steps=None; got: {captured_cmd}"
        )

    def test_width_and_height_appear_in_subprocess_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--width and --height from the request appear in the Wan subprocess command.

        Why: Verifies the resolution is forwarded from the GenerationRequest to Wan.
        What: Build request with width=480, height=272; assert those values appear
              after --width and --height flags in the captured command.
        Test: captured_cmd[w_idx+1] == '480' and captured_cmd[h_idx+1] == '272'.
        """
        from xgen.generators.video import WanVideoGenerator

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any"), wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path, width=480, height=272)
        gen.generate(req)

        assert "--width" in captured_cmd
        w_idx = captured_cmd.index("--width")
        assert captured_cmd[w_idx + 1] == "480", (
            f"Expected '--width 480'; got '--width {captured_cmd[w_idx + 1]}'"
        )
        assert "--height" in captured_cmd
        h_idx = captured_cmd.index("--height")
        assert captured_cmd[h_idx + 1] == "272", (
            f"Expected '--height 272'; got '--height {captured_cmd[h_idx + 1]}'"
        )

    def test_seed_appears_in_subprocess_args_when_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--seed appears in the Wan subprocess command when req.seed is set.

        Why: Reproducible Wan outputs require the seed to be forwarded.
        What: Build request with seed=42; assert '--seed 42' in captured_cmd.
        Test: captured_cmd[seed_idx+1] == '42'.
        """
        from xgen.generators.video import WanVideoGenerator

        captured_cmd: list[str] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmd.extend(cmd)
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir=Path("/any"), wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path, seed=42)
        gen.generate(req)

        assert "--seed" in captured_cmd, f"Expected '--seed' in command; got: {captured_cmd}"
        seed_idx = captured_cmd.index("--seed")
        assert captured_cmd[seed_idx + 1] == "42"


# ---------------------------------------------------------------------------
# CLI: backend-specific resolution defaults
# ---------------------------------------------------------------------------


class TestWanDefaultResolution:
    """xgen video --backend wan defaults to 480x272 when --width/--height are omitted."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_wan_default_resolution_is_480x272(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: CliRunner,
    ) -> None:
        """When --backend wan is used without --width/--height, the request is 480x272.

        Why: 480x272 is the known-safe Wan resolution; 832x480 triggers a Metal GPU
             command-buffer timeout.  The safe default prevents silent timeouts for
             new users who don't specify --width/--height.
        What: Mock WanVideoGenerator to capture the GenerationRequest; invoke CLI
              with --backend wan and no width/height args; assert req.width==480
              and req.height==272.
        Test: captured_req.width == 480 and captured_req.height == 272.
        """
        captured_reqs: list[GenerationRequest] = []

        def mock_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            return VideoResult(
                path=tmp_path / "out.mp4",
                frame_paths=[],
                prompt=req.prompt,
                fps=16,
                num_frames=81,
            )

        mock_wan_instance = MagicMock()
        mock_wan_instance.generate.side_effect = mock_generate
        mock_wan_cls = MagicMock(return_value=mock_wan_instance)

        monkeypatch.setattr("xgen.cli.WanVideoGenerator", mock_wan_cls)
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: True)

        result = runner.invoke(
            app,
            ["video", "a test prompt", "--backend", "wan", "--output", str(tmp_path)],
        )

        assert result.exit_code == 0, (
            f"CLI exited {result.exit_code}: {result.output}\n{result.exception}"
        )
        assert len(captured_reqs) == 1, f"Expected 1 generate call; got {len(captured_reqs)}"
        req = captured_reqs[0]
        assert req.width == 480, f"Expected width=480 for Wan default; got {req.width}"
        assert req.height == 272, f"Expected height=272 for Wan default; got {req.height}"

    def test_mflux_backend_default_resolution_is_1152x1536(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: CliRunner,
    ) -> None:
        """When --backend mflux is used without --width/--height, the request is 1152x1536.

        Why: The mflux backend's native resolution (1152x1536) must not be affected
             by the Wan default change — backends have independent defaults.
        What: Mock SimpleFrameVideoGenerator; invoke CLI without width/height; assert
              captured req has the mflux defaults.
        Test: captured_req.width == 1152 and captured_req.height == 1536.
        """
        captured_reqs: list[GenerationRequest] = []

        def mock_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            return VideoResult(
                path=tmp_path / "out.mp4",
                frame_paths=[],
                prompt=req.prompt,
                fps=12,
                num_frames=16,
            )

        mock_gen_instance = MagicMock()
        mock_gen_instance.generate.side_effect = mock_generate
        mock_sfvg_cls = MagicMock(return_value=mock_gen_instance)

        monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

        result = runner.invoke(
            app,
            ["video", "a test prompt", "--output", str(tmp_path)],
        )

        assert result.exit_code == 0, (
            f"CLI exited {result.exit_code}: {result.output}\n{result.exception}"
        )
        assert len(captured_reqs) == 1
        req = captured_reqs[0]
        assert req.width == 1152, f"Expected mflux default width=1152; got {req.width}"
        assert req.height == 1536, f"Expected mflux default height=1536; got {req.height}"

    def test_wan_explicit_width_height_overrides_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: CliRunner,
    ) -> None:
        """Explicit --width/--height override the Wan 480x272 default.

        Why: Users who know their hardware can push beyond the safe default.
        What: Invoke CLI with --backend wan --width 640 --height 360; assert
              captured req has those dimensions.
        Test: captured_req.width == 640 and captured_req.height == 360.
        """
        captured_reqs: list[GenerationRequest] = []

        def mock_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            return VideoResult(
                path=tmp_path / "out.mp4",
                frame_paths=[],
                prompt=req.prompt,
                fps=16,
                num_frames=81,
            )

        mock_wan_instance = MagicMock()
        mock_wan_instance.generate.side_effect = mock_generate
        mock_wan_cls = MagicMock(return_value=mock_wan_instance)

        monkeypatch.setattr("xgen.cli.WanVideoGenerator", mock_wan_cls)
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: True)

        result = runner.invoke(
            app,
            [
                "video",
                "a test prompt",
                "--backend",
                "wan",
                "--width",
                "640",
                "--height",
                "360",
                "--output",
                str(tmp_path),
            ],
        )

        assert result.exit_code == 0, (
            f"CLI exited {result.exit_code}: {result.output}\n{result.exception}"
        )
        assert len(captured_reqs) == 1
        req = captured_reqs[0]
        assert req.width == 640, f"Expected width=640; got {req.width}"
        assert req.height == 360, f"Expected height=360; got {req.height}"


# ---------------------------------------------------------------------------
# CLI: --frames and --steps wired to Wan backend
# ---------------------------------------------------------------------------


# requires_host_volume: with os.path.exists patched True the Wan generator opens the
# model config.json under the configured hf_home; on a host whose model volume is
# absent that open hangs instead of failing.
@pytest.mark.requires_host_volume
class TestWanCliFramesAndSteps:
    """xgen video --backend wan --frames and --steps are forwarded to WanVideoGenerator."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_wan_frames_forwarded_to_generator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: CliRunner,
    ) -> None:
        """--frames is forwarded as num_frames to WanVideoGenerator constructor.

        Why: Users must be able to reduce Wan cost via --frames from the CLI.
        What: Capture WanVideoGenerator constructor kwargs; invoke CLI with
              --backend wan --frames 41; assert num_frames=41 passed.
        Test: mock_wan_cls call kwargs include num_frames=41.
        """
        captured_kwargs: dict[str, Any] = {}

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: True)

        # Capture init kwargs by wrapping the real WanVideoGenerator
        from xgen.generators.video import WanVideoGenerator  # noqa: PLC0415

        original_init = WanVideoGenerator.__init__

        def capturing_init(self_inner: Any, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            original_init(self_inner, **kwargs)

        monkeypatch.setattr(WanVideoGenerator, "__init__", capturing_init)

        runner.invoke(
            app,
            [
                "video",
                "a test prompt",
                "--backend",
                "wan",
                "--frames",
                "41",
                "--output",
                str(tmp_path),
            ],
        )

        # The test may fail with RuntimeError (missing venv) or succeed; either way
        # the WanVideoGenerator constructor was called with the right num_frames.
        assert captured_kwargs.get("num_frames") == 41, (
            f"Expected num_frames=41 in WanVideoGenerator constructor; got: {captured_kwargs}"
        )

    def test_wan_steps_forwarded_to_generator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: CliRunner,
    ) -> None:
        """--steps is forwarded to WanVideoGenerator constructor as steps kwarg.

        Why: Users can reduce Wan denoising time by specifying fewer steps via CLI.
        What: Capture WanVideoGenerator constructor kwargs; invoke CLI with
              --backend wan --steps 20; assert steps=20 in captured kwargs.
              subprocess.Popen is mocked so no real Wan render is spawned.
        Test: captured_kwargs['steps'] == 20.
        """
        captured_kwargs: dict[str, Any] = {}

        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: True)

        # Mock subprocess.Popen so WanVideoGenerator.generate() never spawns the
        # real mlx_video renderer. The fake process exits cleanly (poll() → 0) and
        # creates the expected output file so the post-subprocess existence guard passes.
        def fake_popen_steps(cmd: list[str], **kwargs: Any) -> MagicMock:
            """Create the expected output file and return a clean-exit mock process."""
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen_steps)

        from xgen.generators.video import WanVideoGenerator  # noqa: PLC0415

        original_init = WanVideoGenerator.__init__

        def capturing_init(self_inner: Any, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            original_init(self_inner, **kwargs)

        monkeypatch.setattr(WanVideoGenerator, "__init__", capturing_init)

        runner.invoke(
            app,
            [
                "video",
                "a test prompt",
                "--backend",
                "wan",
                "--steps",
                "20",
                "--output",
                str(tmp_path),
            ],
        )

        assert captured_kwargs.get("steps") == 20, (
            f"Expected steps=20 in WanVideoGenerator constructor; got: {captured_kwargs}"
        )


# ---------------------------------------------------------------------------
# CLI: no "Wan2.7" in help text
# ---------------------------------------------------------------------------


class TestWanNaming:
    """xgen video --help must use 'Wan2.1' naming, not the outdated 'Wan2.7'."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_video_help_says_wan21_not_wan27(self, runner: CliRunner) -> None:
        """xgen video --help contains 'Wan2.1' and NOT 'Wan2.7'.

        Why: Wan2.7 never existed; the correct model name is Wan2.1 1.3B.
             Displaying wrong names confuses users researching the model.
        What: Invoke 'xgen video --help'; assert 'Wan2.7' not in output and
              'Wan2.1' in output.
        Test: 'Wan2.7' not in output, 'Wan2.1' in output.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "Wan2.7" not in result.output, (
            "'Wan2.7' must not appear in 'xgen video --help' — correct name is 'Wan2.1'"
        )
        assert "Wan2.1" in result.output, "'Wan2.1' should appear in 'xgen video --help'"
