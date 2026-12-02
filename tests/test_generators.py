"""Regression tests for the seven defects fixed in the inherited critique.

These tests are OFFLINE — no model downloads, no real ffmpeg, no network.
All external calls are monkeypatched or mocked.

Defects covered:
  1. Model reload per call (image.py) — model constructor called once per cache key
  2. Non-deterministic filename (video.py) — sha256 from prompt, stable across calls
  3. Falsy-zero seed trap (image.py, video.py) — seed=0 preserved; req not mutated
  4. ffmpeg-absent false success (video.py) — RuntimeError raised, not .sh path returned
  5. Wan output missing after subprocess (video.py) — RuntimeError when file absent
  6. ffmpeg errors swallowed (video.py) — RuntimeError includes captured stderr
  7. VideoResult invariant (models.py) — Wan result frame_paths=[] is documented OK;
     keyframe result has num_frames == len(frame_paths)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.models import GenerationRequest, ImageResult, VideoResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a red fox in a snowy forest",
        "output_dir": Path("/tmp/xgen-test-output"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _fake_image_result(path: Path) -> ImageResult:
    """Return a stub ImageResult pointing at *path*."""
    return ImageResult(
        path=path,
        prompt="stub",
        seed=42,
        model="dev",
        steps=1,
        guidance=3.5,
        width=64,
        height=64,
    )


# ---------------------------------------------------------------------------
# Defect 1: Model reload per call
# ---------------------------------------------------------------------------


class TestModelCache:
    """MFluxImageGenerator reuses the loaded model across generate() calls."""

    def test_flux1_constructed_once_for_same_params(self, tmp_path: Path) -> None:
        """Model constructor is called exactly once when params are unchanged.

        Why: Prevents reloading multi-GB weights on every generate() call
             (critical for 16-frame video generation).
        What: Calls generate() twice with identical (model, quantize, lora_paths);
              asserts Flux1 constructor invoked once.
        Test: mock_flux1.call_count == 1 after two generate() calls.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_image

        mock_flux1_cls = MagicMock(return_value=mock_flux1_instance)
        mock_model_config = MagicMock()
        mock_model_config.from_name.return_value = MagicMock()

        req = _make_req(output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with (
            patch.dict(
                "sys.modules",
                {
                    "mflux": MagicMock(),
                    "mflux.models": MagicMock(),
                    "mflux.models.common": MagicMock(),
                    "mflux.models.common.config": MagicMock(),
                    "mflux.models.common.config.model_config": MagicMock(
                        ModelConfig=mock_model_config
                    ),
                    "mflux.models.flux": MagicMock(),
                    "mflux.models.flux.variants": MagicMock(),
                    "mflux.models.flux.variants.txt2img": MagicMock(),
                    "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_flux1_cls),
                },
            ),
        ):
            gen.generate(req)
            gen.generate(req)

        assert mock_flux1_cls.call_count == 1, (
            f"Flux1 constructor was called {mock_flux1_cls.call_count} times; "
            "expected exactly 1 (model should be cached after first call)"
        )

    def test_flux1_constructed_again_for_different_quantize(self, tmp_path: Path) -> None:
        """Different quantize value forces a new model load (different cache key).

        Why: Quantized weights differ from full-precision weights; cache keys
             must incorporate the quantize parameter.
        What: Calls generate() with quantize=8 then quantize=4; asserts
              Flux1 constructor invoked twice (once per unique key).
        Test: mock_flux1.call_count == 2 after two generate() calls.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_image

        mock_flux1_cls = MagicMock(return_value=mock_flux1_instance)
        mock_model_config = MagicMock()
        mock_model_config.from_name.return_value = MagicMock()

        req_8bit = _make_req(output_dir=tmp_path, metadata=False, quantize=8)
        req_4bit = _make_req(output_dir=tmp_path, metadata=False, quantize=4)
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_flux1_cls),
            },
        ):
            gen.generate(req_8bit)
            gen.generate(req_4bit)

        assert mock_flux1_cls.call_count == 2


# ---------------------------------------------------------------------------
# Defect 2: Non-deterministic filename
# ---------------------------------------------------------------------------


class TestDeterministicFilename:
    """WanVideoGenerator uses sha256 for filenames, not hash()."""

    def test_same_prompt_produces_same_filename(self, tmp_path: Path) -> None:
        """Identical prompts produce the same prompt-derived filename component.

        Why: hash() is non-deterministic across processes (Python hash randomisation);
             sha256 is stable.
        What: Derives the filename twice from the same prompt string; asserts equal.
        Test: Two sha256 hexdigests of the same prompt are equal.
        """
        prompt = "a red fox in a snowy forest"
        digest_a = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        digest_b = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        assert digest_a == digest_b

    def test_different_prompts_produce_different_filenames(self) -> None:
        """Different prompts produce different filename components.

        Why: Collision-resistant filenames prevent one run overwriting another.
        What: Derives filenames for two distinct prompts; asserts they differ.
        Test: sha256[:12] of two distinct strings must not be equal.
        """
        digest_a = hashlib.sha256(b"a red fox").hexdigest()[:12]
        digest_b = hashlib.sha256(b"a blue whale").hexdigest()[:12]
        assert digest_a != digest_b

    def test_wan_generator_uses_sha256_in_output_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WanVideoGenerator output path contains the sha256 hexdigest prefix + timestamp.

        Why: Verifies the actual generator — not just the algorithm — produces
             the deterministic sha256 component and does NOT use the old abs(hash())
             pattern. The injected _now_tag_fn keeps the timestamp deterministic
             for the assertion.
        What: Mocks subprocess.Popen, creates the expected output file,
              calls generate(); asserts the returned path stem matches
              "wan_{hash}_{tag}" with a known injected tag.
        Test: Path stem equals f"wan_{expected_hash}_TESTTAG".
        """
        from xgen.generators.video import WanVideoGenerator

        prompt = "a red fox in a snowy forest"
        expected_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            # Find --output-path and create the file so the existence check passes.
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(prompt=prompt, output_dir=tmp_path)
        result = gen.generate(req)

        assert result.path.stem == f"wan_{expected_hash}_TESTTAG", (
            f"Expected stem 'wan_{expected_hash}_TESTTAG', got '{result.path.stem}'"
        )


# ---------------------------------------------------------------------------
# Defect 3: Falsy-zero seed trap
# ---------------------------------------------------------------------------


class TestSeedZeroPreserved:
    """seed=0 must not be replaced by random; req must not be mutated."""

    def test_image_generator_preserves_seed_zero(self, tmp_path: Path) -> None:
        """MFluxImageGenerator uses seed=0 when explicitly passed.

        Why: 0 is falsy in Python; `req.seed or random...` would replace it.
        What: Calls generate() with seed=0; asserts returned ImageResult.seed == 0.
        Test: result.seed == 0.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_image

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(
                    Flux1=MagicMock(return_value=mock_flux1_instance)
                ),
            },
        ):
            req = _make_req(seed=0, output_dir=tmp_path, metadata=False)
            gen = MFluxImageGenerator()
            result = gen.generate(req)

        assert result.seed == 0, f"Expected seed 0, got {result.seed}"

    def test_image_generator_does_not_mutate_req(self, tmp_path: Path) -> None:
        """generate() must not write back to req.seed.

        Why: Pydantic models are caller-owned; mutating them across a call
             boundary is unexpected and breaks immutability guarantees.
        What: Passes req with seed=None; asserts req.seed is still None after.
        Test: req.seed is None after generate() returns.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_image

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(
                    Flux1=MagicMock(return_value=mock_flux1_instance)
                ),
            },
        ):
            req = _make_req(seed=None, output_dir=tmp_path, metadata=False)
            gen = MFluxImageGenerator()
            gen.generate(req)

        assert req.seed is None, (
            f"req.seed was mutated to {req.seed!r}; generate() must not write back to req"
        )

    def test_video_generator_preserves_seed_zero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SimpleFrameVideoGenerator uses base_seed=0 when req.seed=0.

        Why: Ensures the `req.seed if req.seed is not None else` guard is in place
             in the video path as well.
        What: Injects a mock image_gen; calls generate() with seed=0; asserts all
              frame seeds are derived from base_seed=0 (0, 11, 22, …).
        Test: Each frame_req.seed == 0 + i*11 for i in range(num_frames).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        captured_seeds: list[int] = []

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            assert frame_req.seed is not None
            captured_seeds.append(frame_req.seed)
            p = tmp_path / f"frame_{frame_req.seed}.png"
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=3, fps=12)
        req = _make_req(seed=0, output_dir=tmp_path)
        gen.generate(req)

        assert captured_seeds == [0, 11, 22], (
            f"Expected frame seeds [0, 11, 22], got {captured_seeds}"
        )


# ---------------------------------------------------------------------------
# Defect 4: ffmpeg-absent false success
# ---------------------------------------------------------------------------


class TestFfmpegAbsent:
    """SimpleFrameVideoGenerator raises RuntimeError when ffmpeg is missing."""

    def test_raises_runtime_error_when_ffmpeg_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RuntimeError is raised (not a VideoResult with a .sh path).

        Why: A function returning VideoResult must point at a real video file;
             returning a helper script path breaks the contract.
        What: Monkeypatches shutil.which to return None; calls generate();
              asserts RuntimeError is raised.
        Test: pytest.raises(RuntimeError).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: None)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)

        with pytest.raises(RuntimeError, match="ffmpeg is not installed"):
            gen.generate(req)

    def test_does_not_return_sh_or_txt_path_when_ffmpeg_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exception, not a .sh VideoResult, is what the caller receives.

        Why: Specifically guards against the old code path that set
             video_path = hint_path and returned it.
        What: Same setup as above; catches the RuntimeError and asserts no
              VideoResult with a .sh or .txt path was returned.
        Test: RuntimeError is raised (no VideoResult at all).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: None)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)

        result: VideoResult | None = None
        try:
            result = gen.generate(req)
        except RuntimeError:
            pass  # expected

        assert result is None, (
            f"generate() returned a VideoResult ({result}) instead of raising "
            "RuntimeError when ffmpeg is absent"
        )


# ---------------------------------------------------------------------------
# Defect 5: Wan output missing after subprocess
# ---------------------------------------------------------------------------


class TestWanOutputMissing:
    """WanVideoGenerator raises RuntimeError when subprocess exits 0 with no file."""

    def test_raises_when_output_file_not_created(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RuntimeError raised if subprocess exits 0 but output file is absent.

        Why: subprocess.Popen only checks the exit code, not whether the
             expected file was actually written.
        What: Monkeypatches Popen to succeed without creating any file;
              asserts RuntimeError.
        Test: pytest.raises(RuntimeError, match="produced no file").
        """
        from xgen.generators.video import WanVideoGenerator

        def fake_popen_no_file(*a: Any, **kw: Any) -> MagicMock:
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen_no_file)

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)

        with pytest.raises(RuntimeError, match="produced no file"):
            gen.generate(req)

    def test_succeeds_when_output_file_exists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No error when subprocess exits 0 AND output file exists.

        Why: Counterpart to the missing-file test; verifies the happy path still
             works after adding the existence check.
        What: Monkeypatches Popen to create the expected output file;
              asserts VideoResult is returned.
        Test: isinstance(result, VideoResult).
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

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert isinstance(result, VideoResult)
        assert result.path.exists()


# ---------------------------------------------------------------------------
# Defect 6: ffmpeg errors swallowed
# ---------------------------------------------------------------------------


class TestFfmpegStderrCaptured:
    """SimpleFrameVideoGenerator raises with ffmpeg stderr on non-zero exit."""

    def test_runtime_error_includes_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RuntimeError message includes the ffmpeg stderr output.

        Why: Silently discarding stderr makes ffmpeg failures impossible to
             diagnose; users need the codec/format error from ffmpeg.
        What: Mocks subprocess.run to return rc=1 with known stderr bytes;
              asserts RuntimeError message contains those bytes decoded.
        Test: "codec not found" in str(exc).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")

        fake_result = MagicMock()
        fake_result.returncode = 1
        fake_result.stderr = b"Error: codec not found: libx264"
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: fake_result)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)

        with pytest.raises(RuntimeError) as exc_info:
            gen.generate(req)

        assert "codec not found" in str(exc_info.value), (
            f"RuntimeError message did not include ffmpeg stderr. Got: {exc_info.value}"
        )
        assert "exit 1" in str(exc_info.value)

    def test_no_error_when_ffmpeg_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No RuntimeError when ffmpeg exits 0 (happy path).

        Why: Guards against over-zealous error raising on successful ffmpeg runs.
        What: Mocks subprocess.run to return rc=0; asserts VideoResult returned.
        Test: isinstance(result, VideoResult).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")

        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stderr = b""
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: fake_result)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert isinstance(result, VideoResult)


# ---------------------------------------------------------------------------
# Defect 7: VideoResult invariant
# ---------------------------------------------------------------------------


class TestVideoResultConsistency:
    """VideoResult contract: keyframe results consistent; Wan results documented."""

    def test_keyframe_result_num_frames_matches_frame_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """For keyframe backend, num_frames == len(frame_paths).

        Why: Callers rely on this invariant for post-processing (e.g. GIF creation).
        What: Calls SimpleFrameVideoGenerator.generate() with num_frames=3;
              asserts num_frames == len(frame_paths) == 3.
        Test: result.num_frames == len(result.frame_paths) == 3.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")

        fake_proc = MagicMock()
        fake_proc.returncode = 0
        fake_proc.stderr = b""
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: fake_proc)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=3, fps=12)
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert result.num_frames == 3
        assert len(result.frame_paths) == 3
        assert result.num_frames == len(result.frame_paths)

    def test_wan_result_has_empty_frame_paths_with_positive_num_frames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Wan result: frame_paths=[] and num_frames == _WAN_NUM_FRAMES (81).

        Why: Wan produces a single MP4; there are no individual frame files to
             populate frame_paths.  num_frames reflects what was requested.
        What: Calls WanVideoGenerator.generate(); asserts the documented contract.
        Test: result.frame_paths == [] and result.num_frames == 81.
        """
        from xgen.generators.video import _WAN_NUM_FRAMES, WanVideoGenerator

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            proc = MagicMock()
            proc.pid = 99999
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert result.frame_paths == [], (
            f"Wan result should have frame_paths=[], got {result.frame_paths}"
        )
        assert result.num_frames == _WAN_NUM_FRAMES, (
            f"Wan result num_frames should be {_WAN_NUM_FRAMES}, got {result.num_frames}"
        )
        # frame_paths=[] with positive num_frames is documented and intentional
        # (subprocess backend contract).  Verify the inconsistency does NOT
        # hold for keyframe results — that is tested above.


# ---------------------------------------------------------------------------
# Develop-progress: MFluxImageGenerator.generate(progress_cb=...)
# ---------------------------------------------------------------------------


class _FakeCallbackRegistry:
    """Stand-in for mflux's CallbackRegistry — records registered handlers."""

    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def register(self, handler: Any) -> None:
        self.handlers.append(handler)


class _FakeStepModel:
    """Stand-in mflux model: generate_image() fires any registered in-loop handler once.

    Why: Real mflux invokes InLoopCallback.call_in_loop once per diffusion
         step from inside generate_image(); this stub reproduces that single
         call (t=2 of a 10-step run) so tests can assert progress_cb receives
         the expected fraction without loading mflux.
    What: .callbacks is a _FakeCallbackRegistry. generate_image() calls
          call_in_loop(t=2, ..., time_steps=SimpleNamespace(n=3, total=10)) on
          every registered handler, then returns a stub GeneratedImage-like
          object with a mockable .image.save().
    """

    def __init__(self) -> None:
        self.callbacks = _FakeCallbackRegistry()

    def generate_image(self, **kwargs: Any) -> Any:
        fake_config = SimpleNamespace(num_inference_steps=kwargs["num_inference_steps"])
        fake_time_steps = SimpleNamespace(n=3, total=10)
        for handler in self.callbacks.handlers:
            handler.call_in_loop(
                2, kwargs["seed"], kwargs["prompt"], None, fake_config, fake_time_steps
            )
        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        return fake_image


def _patch_mflux_modules(model_cls: MagicMock) -> dict[str, MagicMock]:
    """Return the sys.modules patch dict used by TestModelCache, parameterised by model_cls."""
    mock_model_config = MagicMock()
    mock_model_config.from_name.return_value = MagicMock()
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.txt2img": MagicMock(),
        "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=model_cls),
    }


class TestProgressCallback:
    """MFluxImageGenerator.generate(progress_cb=...) reports real per-step progress."""

    def test_progress_cb_registered_and_invoked_with_fraction(self, tmp_path: Path) -> None:
        """A provided progress_cb is registered on model.callbacks and invoked
        with (fraction, step, total_steps).

        Why: The RAW-develop pipeline's progress reporting depends on exactly
             this wiring — a stub time_steps with n=3/total=10 must yield
             fraction=0.3, step=n+1=4, total_steps=10.
        What: Calls generate(req, progress_cb=...) against a _FakeStepModel
              that fires the registered handler once with t=2,
              time_steps.n=3, time_steps.total=10; asserts exactly one
              handler was registered and the callback received
              (0.3, 4, 10).
        Test: len(fake_model.callbacks.handlers) == 1;
              seen == [(pytest.approx(0.3), 4, 10)].
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_model = _FakeStepModel()
        mock_flux1_cls = MagicMock(return_value=fake_model)

        req = _make_req(output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()
        seen: list[tuple[float, int | None, int | None]] = []

        def _record(fraction: float, step: int | None, total: int | None) -> None:
            seen.append((fraction, step, total))

        with patch.dict("sys.modules", _patch_mflux_modules(mock_flux1_cls)):
            gen.generate(req, progress_cb=_record)

        assert len(fake_model.callbacks.handlers) == 1, (
            f"expected exactly one registered handler, got {len(fake_model.callbacks.handlers)}"
        )
        assert len(seen) == 1
        fraction, step, total = seen[0]
        assert fraction == pytest.approx(0.3)
        assert step == 4
        assert total == 10

    def test_no_callback_registered_when_progress_cb_none(self, tmp_path: Path) -> None:
        """progress_cb=None (the default) registers nothing on model.callbacks.

        Why: Callers that never ask for progress reporting must see zero
             behavioural change — no extra handler, no extra work per step.
        What: Calls generate(req) with no progress_cb; asserts
              fake_model.callbacks.handlers is empty.
        Test: fake_model.callbacks.handlers == [].
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_model = _FakeStepModel()
        mock_flux1_cls = MagicMock(return_value=fake_model)

        req = _make_req(output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with patch.dict("sys.modules", _patch_mflux_modules(mock_flux1_cls)):
            gen.generate(req)

        assert fake_model.callbacks.handlers == []

    def test_progress_cb_falls_back_to_step_over_config_steps_when_total_falsy(
        self, tmp_path: Path
    ) -> None:
        """A time_steps with a falsy .total falls back to (t + 1) / num_inference_steps.

        Why: mflux's real tqdm always has a usable total, but the fallback
             path must still be correct for any stub/edge case where it isn't.
        What: Directly exercises _StepProgressCallback.call_in_loop with a
              time_steps stub whose total is None; asserts the fraction comes
              from (t + 1) / config.num_inference_steps, step falls back to
              t + 1 (time_steps.n is also None), and total_steps falls back
              to config.num_inference_steps.
        Test: t=3, num_inference_steps=10 -> (0.4, 4, 10).
        """
        from xgen.generators.image import _StepProgressCallback

        seen: list[tuple[float, int | None, int | None]] = []

        def _record(fraction: float, step: int | None, total: int | None) -> None:
            seen.append((fraction, step, total))

        handler = _StepProgressCallback(_record)
        fake_config = SimpleNamespace(num_inference_steps=10)
        fake_time_steps = SimpleNamespace(n=None, total=None)

        handler.call_in_loop(3, 0, "prompt", None, fake_config, fake_time_steps)

        assert len(seen) == 1
        fraction, step, total = seen[0]
        assert fraction == pytest.approx(0.4)
        assert step == 4
        assert total == 10

    def test_progress_cb_exception_is_caught_and_does_not_propagate(self) -> None:
        """A raising progress_cb must not abort generation.

        Why: Progress reporting is a best-effort side channel — a bug in the
             caller's callback (e.g. a closed HTTP connection handler) must
             never crash the diffusion loop.
        What: Registers a progress_cb that raises; calls call_in_loop directly;
              asserts no exception propagates.
        Test: No exception raised.
        """
        from xgen.generators.image import _StepProgressCallback

        def _raising_cb(fraction: float, step: int | None, total: int | None) -> None:
            raise RuntimeError("boom")

        handler = _StepProgressCallback(_raising_cb)
        fake_config = SimpleNamespace(num_inference_steps=10)
        fake_time_steps = SimpleNamespace(n=3, total=10)

        handler.call_in_loop(2, 0, "prompt", None, fake_config, fake_time_steps)
