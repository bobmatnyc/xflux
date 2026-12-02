"""Regression tests for output filename collision prevention.

These tests are OFFLINE — no model downloads, no real ffmpeg, no network.
All external calls are monkeypatched or mocked.

Defects covered:
  - Image filenames lacked the model name, so the same (prompt, seed) with
    different models produced identical paths (e.g. dev vs qwen both wrote
    ``a-red-fox-in-snow_42.png``).
  - No uniqueness component meant two successive runs with the same
    (prompt, model, seed) silently overwrote the previous output.
  - The JSON sidecar must share the same stem as its image.
  - Filenames must be filesystem-safe and of reasonable length.
  - The same collision risks applied to SimpleFrameVideoGenerator and
    WanVideoGenerator output filenames.

The uniqueness source (_now_tag_fn) is injected so all tests are
fully deterministic without depending on real wall-clock time.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.generators.image import _build_output_stem, _default_now_tag
from xgen.models import GenerationRequest, ImageResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs.

    Why: Reduces boilerplate across tests; provides a single call site for
         default field values so changes propagate automatically.
    What: Merges defaults with caller-supplied overrides and returns a
          validated GenerationRequest.
    Test: Assert the returned model is "dev" when model is not overridden.
    """
    defaults: dict[str, Any] = {
        "prompt": "a red fox in snow photorealistic",
        "output_dir": Path("/tmp/xgen-test-output"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _fake_image_result(path: Path) -> ImageResult:
    """Return a stub ImageResult pointing at *path*.

    Why: Avoids constructing real PIL images in tests that only need a result object.
    What: Returns an ImageResult with fixed placeholder values and the given path.
    Test: Assert result.path == path.
    """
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


def _mflux_sys_modules(mock_cls: MagicMock) -> dict[str, MagicMock]:
    """Return a sys.modules patch dict that stubs out the mflux dev-model path.

    Why: Centralises the mflux mock structure so each test doesn't repeat it.
    What: Maps every mflux submodule needed for model="dev" to a MagicMock,
          with Flux1 replaced by mock_cls so call_count can be inspected.
    Test: Used as context in patch.dict("sys.modules", ...) — not tested alone.
    """
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.txt2img": MagicMock(),
        "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
    }


def _make_flux_mocks() -> tuple[MagicMock, MagicMock]:
    """Create a Flux1 class mock and a matching generate_image mock.

    Why: Several tests need the same mock structure; centralising avoids drift.
    What: Returns (mock_cls, mock_instance) where mock_instance.generate_image
          returns a fake image with a .image attribute that has a .save method.
    Test: Verify mock_cls.call_count after calling generate() twice.
    """
    fake_image = MagicMock()
    fake_image.image = MagicMock(spec=["save"])
    mock_instance = MagicMock()
    mock_instance.generate_image.return_value = fake_image
    mock_cls = MagicMock(return_value=mock_instance)
    return mock_cls, fake_image


# ---------------------------------------------------------------------------
# Unit tests for _build_output_stem (pure function)
# ---------------------------------------------------------------------------


class TestBuildOutputStem:
    """Unit tests for the _build_output_stem naming helper.

    Why: _build_output_stem is the single source of truth for image filename
         construction; testing it in isolation proves the naming rules hold
         independent of the generator pipeline.
    What: Exercises model inclusion, seed inclusion, now_tag inclusion, prompt
          slugification, uniqueness, filesystem safety, and length bounds.
    Test: Each test method asserts one naming property.
    """

    def test_stem_contains_model_name(self) -> None:
        """Model name appears in the stem.

        Why: The original bug was the absence of the model name — this test
             directly pins the fix.
        What: Calls _build_output_stem with model="qwen"; asserts "qwen" in stem.
        Test: assert "qwen" in _build_output_stem("a fox", "qwen", 42, lambda: "T0").
        """
        stem = _build_output_stem("a fox", "qwen", 42, lambda: "T0")
        assert "qwen" in stem

    def test_stem_contains_model_name_with_hyphen(self) -> None:
        """Hyphenated model names (e.g. zimage-turbo) appear intact in the stem.

        Why: Hyphens are filesystem-safe on all major OSes; slugify preserves them.
        What: Uses model="zimage-turbo"; asserts "zimage-turbo" in stem.
        Test: assert "zimage-turbo" in stem.
        """
        stem = _build_output_stem("a fox", "zimage-turbo", 7, lambda: "T0")
        assert "zimage-turbo" in stem

    def test_stem_contains_seed(self) -> None:
        """The resolved seed appears verbatim in the stem.

        Why: Seeds are used to reproduce results; they must be visible in the
             filename so a user can re-run a specific seed.
        What: Calls with seed=42; asserts "42" in stem.
        Test: assert "42" in stem.
        """
        stem = _build_output_stem("a fox", "dev", 42, lambda: "T0")
        assert "42" in stem

    def test_stem_seed_zero_preserved(self) -> None:
        """seed=0 is included, not treated as absent/falsy.

        Why: 0 is falsy in Python; any f-string containing seed must not silently
             drop it or substitute a random value.
        What: Calls with seed=0; asserts "0" in stem.
        Test: assert "0" in stem.
        """
        stem = _build_output_stem("a fox", "dev", 0, lambda: "T0")
        assert "_0_" in stem  # underscore delimiters disambiguate from other digits

    def test_stem_contains_prompt_slug(self) -> None:
        """The prompt is slugified and included as the leading component.

        Why: Human-readable filenames help users identify outputs without
             opening them.
        What: Calls with a clear English prompt; asserts the slug appears.
        Test: assert "a-red-fox" in stem.
        """
        stem = _build_output_stem("a red fox in snow", "dev", 1, lambda: "T0")
        assert "a-red-fox" in stem

    def test_stem_contains_now_tag(self) -> None:
        """The value returned by now_tag_fn appears in the stem.

        Why: The now_tag is the uniqueness component; it must be embedded.
        What: Injects a known tag "MYTAG"; asserts it appears in the stem.
        Test: assert "MYTAG" in stem.
        """
        stem = _build_output_stem("fox", "dev", 1, lambda: "MYTAG")
        assert "MYTAG" in stem

    def test_two_different_now_tags_produce_different_stems(self) -> None:
        """Two calls with the same (prompt, model, seed) but different tags differ.

        Why: This is the core uniqueness guarantee — two runs must not produce
             the same path even when all generation parameters are identical.
        What: Uses an incrementing counter as the tag factory; asserts stem1 != stem2.
        Test: assert stem1 != stem2.
        """
        counter = itertools.count(1)
        stem1 = _build_output_stem("a fox", "dev", 42, lambda: f"T{next(counter)}")
        stem2 = _build_output_stem("a fox", "dev", 42, lambda: f"T{next(counter)}")
        assert stem1 != stem2

    def test_no_path_separators_in_stem(self) -> None:
        """The stem contains no forward or back slashes even if the prompt does.

        Why: Path separators in filenames cause silent directory traversal on
             all major filesystems and would corrupt the output path.
        What: Passes a prompt with "/"; asserts "/" and "\\" not in stem.
        Test: assert "/" not in stem; assert "\\" not in stem.
        """
        stem = _build_output_stem("a red/fox", "dev", 1, lambda: "T0")
        assert "/" not in stem
        assert "\\" not in stem

    def test_reasonable_length_with_long_prompt(self) -> None:
        """The stem stays within a sensible length even for very long prompts.

        Why: Filesystems have a maximum path component length (typically 255 bytes
             on macOS/Linux); excessively long names can cause silent failures.
        What: Passes a 200-word prompt; asserts stem length <= 90 characters.
        Test: assert len(stem) <= 90.
        """
        long_prompt = " ".join(["word"] * 200)
        stem = _build_output_stem(long_prompt, "zimage-turbo", 99999, lambda: "20260626T142335")
        assert len(stem) <= 90, f"Stem too long ({len(stem)} chars): {stem!r}"

    def test_empty_slug_fallback(self) -> None:
        """A prompt that slugifies to empty string uses 'img' as the placeholder.

        Why: A prompt made of only punctuation or separators slugifies to ""; the
             fallback prevents a leading underscore that creates an ugly filename.
        What: Passes a separator-only prompt "---" (slugifies to ""); asserts stem
              starts with "img".
        Test: assert stem.startswith("img").
        """
        # "---" contains only separators, so slugify returns "".
        stem = _build_output_stem("---", "dev", 1, lambda: "T0")
        assert stem.startswith("img"), f"Expected fallback 'img' prefix, got: {stem!r}"

    def test_default_now_tag_format(self) -> None:
        """_default_now_tag() returns a 15-char string with one 'T' and digits.

        Why: Verifies the production factory is well-formed before it is used
             in real filenames.
        What: Calls _default_now_tag(); checks length and character composition.
        Test: len(tag) == 15 and tag[8] == "T" and tag.replace("T", "").isdigit().
        """
        tag = _default_now_tag()
        assert len(tag) == 15, f"Expected 15-char tag, got {len(tag)!r}: {tag!r}"
        assert tag[8] == "T", f"Expected 'T' at position 8, got: {tag!r}"
        assert tag.replace("T", "").isdigit(), f"Expected digits plus one 'T', got: {tag!r}"


# ---------------------------------------------------------------------------
# Integration: MFluxImageGenerator uses model + uniqueness in filename
# ---------------------------------------------------------------------------


class TestImageGeneratorFilename:
    """MFluxImageGenerator.generate() embeds model name and uniqueness in the output path.

    Why: Proves the full pipeline — not just _build_output_stem — applies the
         naming fix correctly.
    What: Mocks mflux at the sys.modules level; calls generate() with known
          parameters; inspects ImageResult.path.
    Test: Each test asserts one naming property on ImageResult.path.stem.
    """

    def test_filename_contains_model_name_dev(self, tmp_path: Path) -> None:
        """Filename for model='dev' contains 'dev'.

        Why: Pins the model name inclusion for the most common model.
        What: Calls generate() with model="dev", _now_tag_fn=lambda:"T0";
              asserts "dev" in result.path.stem.
        Test: assert "dev" in result.path.stem.
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, _ = _make_flux_mocks()

        with patch.dict("sys.modules", _mflux_sys_modules(mock_cls)):
            gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
            req = _make_req(model="dev", seed=42, output_dir=tmp_path, metadata=False)
            result = gen.generate(req)

        assert "dev" in result.path.stem, (
            f"Model name 'dev' not found in filename stem: {result.path.stem!r}"
        )

    def test_filename_contains_seed(self, tmp_path: Path) -> None:
        """Filename contains the resolved integer seed.

        Why: Seed visibility in the filename allows reproduction of a specific result.
        What: Calls generate() with seed=99; asserts "99" in result.path.stem.
        Test: assert "99" in result.path.stem.
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, _ = _make_flux_mocks()

        with patch.dict("sys.modules", _mflux_sys_modules(mock_cls)):
            gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
            req = _make_req(model="dev", seed=99, output_dir=tmp_path, metadata=False)
            result = gen.generate(req)

        assert "99" in result.path.stem

    def test_two_runs_same_params_produce_different_filenames(self, tmp_path: Path) -> None:
        """Two generate() calls with identical parameters produce distinct paths.

        Why: This is the core anti-collision guarantee — no silent overwrites.
        What: Uses an incrementing tag factory; calls generate() twice with the
              same req; asserts the two result paths differ.
        Test: assert result1.path != result2.path.
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, _ = _make_flux_mocks()
        counter = itertools.count(1)

        with patch.dict("sys.modules", _mflux_sys_modules(mock_cls)):
            gen = MFluxImageGenerator(_now_tag_fn=lambda: f"T{next(counter)}")
            req = _make_req(model="dev", seed=42, output_dir=tmp_path, metadata=False)
            result1 = gen.generate(req)
            result2 = gen.generate(req)

        assert result1.path != result2.path, (
            f"Expected different paths for successive runs, "
            f"but both produced: {result1.path.name!r}"
        )

    def test_sidecar_json_stem_matches_image_stem(self, tmp_path: Path) -> None:
        """The JSON sidecar has the same stem as the PNG image.

        Why: Consumers rely on same-stem co-location to find metadata; if names
             diverge the sidecar becomes orphaned.
        What: Calls generate() with metadata=True; asserts the .json file with
              the same stem as the PNG exists on disk.
        Test: assert (tmp_path / f"{result.path.stem}.json").exists().
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, _ = _make_flux_mocks()

        with patch.dict("sys.modules", _mflux_sys_modules(mock_cls)):
            gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
            req = _make_req(model="dev", seed=42, output_dir=tmp_path, metadata=True)
            result = gen.generate(req)

        sidecar = tmp_path / f"{result.path.stem}.json"
        assert sidecar.exists(), (
            f"Expected JSON sidecar at {sidecar} but it was not created. "
            f"Image was at {result.path}."
        )

    def test_filename_is_filesystem_safe(self, tmp_path: Path) -> None:
        """Filename stem contains no path separators or null bytes.

        Why: Forward slashes create directory traversal; null bytes corrupt paths.
        What: Calls generate() and checks the stem character by character.
        Test: assert "/" not in stem and "\x00" not in stem.
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, _ = _make_flux_mocks()

        with patch.dict("sys.modules", _mflux_sys_modules(mock_cls)):
            gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
            req = _make_req(model="dev", seed=1, output_dir=tmp_path, metadata=False)
            result = gen.generate(req)

        stem = result.path.stem
        assert "/" not in stem, f"Path separator in stem: {stem!r}"
        assert "\x00" not in stem, f"Null byte in stem: {stem!r}"
        assert len(stem) <= 100, f"Stem too long ({len(stem)} chars): {stem!r}"


# ---------------------------------------------------------------------------
# Integration: SimpleFrameVideoGenerator video path includes model + uniqueness
# ---------------------------------------------------------------------------


class TestSimpleFrameVideoFilename:
    """SimpleFrameVideoGenerator video output path includes model name and timestamp.

    Why: Without model name, generating the same prompt with dev vs qwen models
         produces the same video filename and silently overwrites prior output.
    What: Injects a mock image generator and monkeypatches ffmpeg; calls
          generate() with known params; inspects VideoResult.path.
    Test: Each test asserts one property of the video filename.
    """

    def _make_mock_image_gen(self, tmp_path: Path) -> MagicMock:
        """Return a mock image generator whose generate() creates a stub PNG.

        Why: SimpleFrameVideoGenerator calls image_gen.generate() per frame;
             the mock satisfies the interface without real GPU work.
        What: MagicMock with generate side_effect that touches a file and returns
              a fake ImageResult pointing at it.
        Test: Used in every test in this class — verified indirectly.
        """
        frame_counter: list[int] = [0]

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            frame_counter[0] += 1
            p = tmp_path / "frames" / f"frame_{frame_counter[0]}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock = MagicMock(spec=["generate"])
        mock.generate.side_effect = fake_generate
        return mock

    def test_video_filename_contains_model_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Video path stem contains the model name from the request.

        Why: Without the model name, dev and qwen video runs collide on the
             same output file.
        What: Calls generate() with model="dev"; asserts "dev" in video path name.
        Test: assert "dev" in result.path.name.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        mock_image_gen = self._make_mock_image_gen(tmp_path)
        gen = SimpleFrameVideoGenerator(
            image_gen=mock_image_gen,
            num_frames=2,
            fps=12,
            _now_tag_fn=lambda: "V0",
        )
        req = _make_req(model="dev", seed=10, output_dir=tmp_path)
        result = gen.generate(req)

        assert "dev" in result.path.name, (
            f"Model name 'dev' not found in video filename: {result.path.name!r}"
        )

    def test_two_video_runs_produce_different_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two generate() calls with identical parameters produce distinct video paths.

        Why: The same anti-collision guarantee applies to video as to images.
        What: Uses an incrementing tag factory; calls generate() twice; asserts
              the resulting VideoResult paths differ.
        Test: assert result1.path != result2.path.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        counter = itertools.count(1)
        mock_image_gen = self._make_mock_image_gen(tmp_path)
        gen = SimpleFrameVideoGenerator(
            image_gen=mock_image_gen,
            num_frames=2,
            fps=12,
            _now_tag_fn=lambda: f"V{next(counter)}",
        )
        req = _make_req(model="dev", seed=5, output_dir=tmp_path)
        result1 = gen.generate(req)
        result2 = gen.generate(req)

        assert result1.path != result2.path, (
            f"Expected different video paths for successive runs, "
            f"but both produced: {result1.path.name!r}"
        )


# ---------------------------------------------------------------------------
# Integration: WanVideoGenerator filename includes uniqueness component
# ---------------------------------------------------------------------------


class TestWanVideoFilename:
    """WanVideoGenerator output filename includes a uniqueness timestamp.

    Why: The sha256 prompt hash is deterministic — same prompt always produces
         the same hash.  Without a timestamp, two runs with the same prompt
         overwrite each other.
    What: Injects _now_tag_fn to produce deterministic filenames; monkeypatches
          subprocess.Popen to create the expected output file.
    Test: Each test asserts one property of the Wan video filename.
    """

    def test_wan_filename_contains_prompt_hash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Output path still contains the sha256 hash component.

        Why: The hash provides human-readable prompt correlation; it must be
             preserved alongside the new timestamp component.
        What: Computes expected sha256[:12]; calls generate(); asserts hash
              appears in the stem.
        Test: assert expected_hash in result.path.stem.
        """
        import hashlib as _hashlib

        from xgen.generators.video import WanVideoGenerator

        prompt = "a red fox in snow"
        expected_hash = _hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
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
            _now_tag_fn=lambda: "WANTAG",
        )
        result = gen.generate(_make_req(prompt=prompt, output_dir=tmp_path))

        assert expected_hash in result.path.stem, (
            f"sha256 hash {expected_hash!r} not found in stem {result.path.stem!r}"
        )

    def test_two_wan_runs_same_prompt_produce_different_filenames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two WanVideoGenerator calls with the same prompt produce distinct paths.

        Why: The sha256 hash is deterministic; only the timestamp component
             differentiates successive runs.
        What: Uses an incrementing tag factory; calls generate() twice; asserts
              the resulting paths differ.
        Test: assert result1.path != result2.path.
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

        counter = itertools.count(1)
        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            _now_tag_fn=lambda: f"WT{next(counter)}",
        )
        req = _make_req(prompt="a red fox in snow", output_dir=tmp_path)
        result1 = gen.generate(req)
        result2 = gen.generate(req)

        assert result1.path != result2.path, (
            f"Expected different Wan video paths for successive runs, "
            f"but both produced: {result1.path.name!r}"
        )
